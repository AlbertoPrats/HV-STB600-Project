"""Lab-day image acquisition for the free-fall marble inspection project.

One live window. The program grabs every camera frame, compares it with an
empty-scene background inside a region of interest (ROI) and, when a marble
falls through, stores the whole passage (a few frames before, all frames
during, a few after) as one "drop" under the label you selected. Each drop
is one training/test sample with its ground-truth label = folder name.

Version vf: data go to vf/data/ (never into the original ../data/), the camera is reset to its
factory defaults at start (unless --load-pfs or --keep-camera-state), and every drop stores the
caliper-marble number set with m / n (0 = random, unmeasured marble).

Run (from the vf folder, with the course venv):
    ~/uni/STB600/STB600/bin/python capture.py --session tuning       # real Basler camera
    ../bin/python capture.py --sim                # simulated falling marbles (no camera)
    ../bin/python capture.py --emulate --info     # pylon camera emulator, print features
    ../bin/python capture.py --info               # print the real camera's features and exit

Keys in the live window (press h to show them on screen):
    1..9, 0   select label 1..10 from labels.txt      [ / ]  previous / next label
    m / n     caliper-marble number up / down (0 = random marble), stored in every drop
    SPACE     arm / disarm automatic drop recording
    u         undo: delete the last saved drop
    b         capture a new background (scene must be empty!)
    o         draw the detection ROI with the mouse (ENTER to accept, c to cancel)
    s         save a still frame (setup photos, a marble held still ...)
    r         record a few seconds of continuous raw video
    e / d     exposure longer (brighter) / shorter (darker)
    g / v     gain higher (brighter) / lower (darker)
    i / k     trigger threshold higher / lower    a / z  minimum blob area higher / lower
    w         camera auto white balance once (point it at the white background)
    c         cycle Bayer pattern used for display (only if colours look wrong)
    f         toggle 1:1 zoom on the ROI (for focusing)
    h         help overlay              q / ESC  quit (settings are saved)
"""

import argparse
import collections
import datetime
import os
import queue
import shutil
import sys
import threading
import time

import cv2
import numpy as np

from marble_io import BAYER_CODES, draw_text, montage, to_bgr, write_json, read_json

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------
class BaslerCamera:
    """Thin wrapper around a pypylon InstantCamera with all automatic modes off."""

    PREFERRED_FORMATS = ["BayerRG8", "BayerBG8", "BayerGR8", "BayerGB8", "Mono8"]

    def __init__(self, args):
        from pypylon import genicam, pylon
        self.pylon, self.genicam = pylon, genicam
        tl = pylon.TlFactory.GetInstance()
        devices = tl.EnumerateDevices()
        if not devices:
            sys.exit("No Basler camera found. Check: USB 3 port (blue), cable, udev rules / pylon installed, "
                     "and that pylon Viewer is CLOSED (only one program can open the camera).")
        dev = devices[0]
        if args.serial:
            dev = next((d for d in devices if d.GetSerialNumber() == args.serial), None)
            if dev is None:
                sys.exit(f"No camera with serial {args.serial}")
        self.cam = pylon.InstantCamera(tl.CreateDevice(dev))
        self.cam.Open()
        self.model = dev.GetModelName()
        self.serial = dev.GetSerialNumber() if hasattr(dev, "GetSerialNumber") else ""
        if args.load_pfs:  # reproduce a previously saved setup exactly
            pylon.FeaturePersistence.Load(args.load_pfs, self.cam.GetNodeMap(), True)
        elif not args.keep_camera_state:  # start from scratch: nothing left over from earlier tuning
            try:
                self.cam.UserSetSelector.Value = "Default"
                self.cam.UserSetLoad.Execute()
                print("  camera reset to factory defaults (UserSet Default)")
            except Exception as e:
                print(f"  WARNING: factory reset failed ({e}); settings may be left over from before")
        self._configure(args)
        # Buffers absorb short stalls of the Python loop, but they must fit in the kernel's
        # USB memory (usbfs_memory_mb): use ~400 MB worth, 10..200 buffers.
        frame_bytes = self.get("PayloadSize") or self.cam.Width.Value * self.cam.Height.Value
        self.cam.MaxNumBuffer.Value = int(min(200, max(10, 400e6 // frame_bytes)))
        try:
            usbfs = int(open("/sys/module/usbcore/parameters/usbfs_memory_mb").read())
            if usbfs < 500:
                print(f"\n  WARNING: usbfs_memory_mb = {usbfs} (too small, the stream will break up). Run:\n"
                      "  sudo sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'\n")
        except OSError:
            pass
        self.cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        self.last_id = None
        self.skipped = 0
        self.errors, self.bad_in_row = 0, 0

    # -- generic GenICam node access (USB and GigE cameras name things differently)
    def node(self, *names):
        nm = self.cam.GetNodeMap()
        for n in names:
            try:
                nd = nm.GetNode(n)
            except Exception:
                nd = None
            if nd is not None and self.genicam.IsAvailable(nd):
                return nd
        return None

    def set(self, names, value):
        nd = self.node(*names) if isinstance(names, (list, tuple)) else self.node(names)
        if nd is None or not self.genicam.IsWritable(nd):
            return None
        try:
            if hasattr(nd, "Min") and not isinstance(value, (str, bool)):
                value = min(max(value, nd.Min), nd.Max)
                if isinstance(nd.Value, int):  # only integer nodes have an increment
                    try:
                        inc = nd.Inc or 1
                    except Exception:
                        inc = 1
                    value = int(nd.Min + round((value - nd.Min) / inc) * inc)
            nd.Value = value
            return nd.Value
        except Exception as e:  # never crash the capture because of one setting
            print(f"  could not set {names} = {value}: {e}")
            return None

    def get(self, *names):
        nd = self.node(*names)
        try:
            return nd.Value if nd is not None else None
        except Exception:
            return None

    def _configure(self, args):
        c = self.cam
        # Every automatic function off: the settings must be frozen for the whole project.
        for auto in ["ExposureAuto", "GainAuto", "BalanceWhiteAuto"]:
            self.set(auto, "Off")
        # Pixel format: 8-bit Bayer keeps full colour info at 1 byte/pixel (max frame rate).
        fmt = args.pixel_format
        if not fmt:
            avail = list(c.PixelFormat.Symbolics)
            fmt = next((f for f in self.PREFERRED_FORMATS if f in avail), c.PixelFormat.Value)
        c.PixelFormat.Value = fmt
        self.pixel_format = fmt
        # Sensor area of interest: fewer rows = higher frame rate.
        if args.width or args.height:
            self.set("OffsetX", 0)
            self.set("OffsetY", 0)
            if args.width:
                self.set("Width", args.width)
            if args.height:
                self.set("Height", args.height)
            self.set("OffsetX", args.offset_x if args.offset_x is not None else (self.get("WidthMax") - self.get("Width")) // 2)
            self.set("OffsetY", args.offset_y if args.offset_y is not None else (self.get("HeightMax") - self.get("Height")) // 2)
        if not args.load_pfs or args.exposure:
            self.set(["ExposureTime", "ExposureTimeAbs"], float(args.exposure or 200))
        if not args.load_pfs or args.gain is not None:
            self.set(["Gain", "GainAbs"], float(args.gain or 0.0)) or self.set("GainRaw", int(args.gain or 0))
        self.set("DeviceLinkThroughputLimitMode", "Off")  # USB3: use the full bandwidth
        if args.fps:
            self.set("AcquisitionFrameRateEnable", True)
            self.set(["AcquisitionFrameRate", "AcquisitionFrameRateAbs"], float(args.fps))
        else:
            self.set("AcquisitionFrameRateEnable", False)  # free run = as fast as possible

    @property
    def exposure(self):
        return self.get("ExposureTime", "ExposureTimeAbs")

    def set_exposure(self, us):
        return self.set(["ExposureTime", "ExposureTimeAbs"], float(us))

    @property
    def gain(self):
        g = self.get("Gain", "GainAbs")
        return g if g is not None else self.get("GainRaw")

    def set_gain(self, g):
        r = self.set(["Gain", "GainAbs"], float(g))
        return r if r is not None else self.set("GainRaw", int(g))

    def white_balance_once(self):
        if self.set("BalanceWhiteAuto", "Once") is None:
            print("  camera has no auto white balance")

    def grab(self):
        r = self.cam.RetrieveResult(1000, self.pylon.TimeoutHandling_Return)
        if r is None or not r.IsValid():
            return None, None
        try:
            if not r.GrabSucceeded():
                self.errors += 1
                self.bad_in_row += 1
                if self.errors <= 5 or self.errors % 100 == 0:
                    print(f"  grab error #{self.errors}:", r.ErrorDescription)
                if self.bad_in_row >= 10:  # stream broken: restart it
                    print("  restarting the image stream")
                    self.cam.StopGrabbing()
                    self.cam.StartGrabbing(self.pylon.GrabStrategy_OneByOne)
                    self.bad_in_row, self.last_id = 0, None
                return None, None
            self.bad_in_row = 0
            img = r.Array.copy()  # copy: the buffer goes back to the camera on Release()
            fid = r.BlockID if r.BlockID else r.ImageNumber
            if self.last_id is not None and fid > self.last_id + 1:
                self.skipped += fid - self.last_id - 1  # frames lost on the way to the PC
            self.last_id = fid
            return img, {"frame_id": int(fid), "cam_ts": int(r.TimeStamp)}
        finally:
            r.Release()

    def settings(self):
        keys = ["DeviceModelName", "DeviceSerialNumber", "DeviceFirmwareVersion", "PixelFormat",
                "Width", "Height", "OffsetX", "OffsetY", "BinningHorizontal", "BinningVertical",
                "ExposureTime", "ExposureTimeAbs", "Gain", "GainAbs", "GainRaw", "BlackLevel", "Gamma",
                "AcquisitionFrameRateEnable", "AcquisitionFrameRate", "AcquisitionFrameRateAbs",
                "ResultingFrameRate", "ResultingFrameRateAbs", "SensorWidth", "SensorHeight",
                "SensorPixelWidth", "SensorPixelHeight", "DeviceLinkSpeed", "DeviceLinkThroughputLimitMode"]
        s = {k: self.get(k) for k in keys}
        for ch in ["Red", "Green", "Blue"]:
            if self.set("BalanceRatioSelector", ch) is not None:
                s[f"BalanceRatio{ch}"] = self.get("BalanceRatio", "BalanceRatioAbs")
        return {k: v for k, v in s.items() if v is not None}

    def save_pfs(self, path):
        """Dump all camera features to a .pfs file. ace 2 cameras refuse this while
        streaming, so pause the stream around it. Never crash the capture over it."""
        grabbing = self.cam.IsGrabbing()
        try:
            if grabbing:
                self.cam.StopGrabbing()
            self.pylon.FeaturePersistence.Save(path, self.cam.GetNodeMap())
        except Exception as e:
            print(f"  (camera.pfs not saved: {e}; session.json still has the settings)")
        finally:
            if grabbing:
                self.cam.StartGrabbing(self.pylon.GrabStrategy_OneByOne)
                self.last_id = None  # frame numbering restarts

    def close(self):
        self.cam.StopGrabbing()
        self.cam.Close()


class SimCamera:
    """Synthetic camera: coloured balls falling over a white tube background.

    Lets you rehearse the whole workflow (and test the trigger logic) without
    the real camera. It delivers BayerRG8 frames like a colour Basler camera.
    """

    def __init__(self, args):
        self.model, self.serial, self.pixel_format = "SimCamera", "0", "BayerRG8"
        self.w, self.h = args.width or 960, args.height or 720
        self.fps = args.fps or 200
        self._exp, self._gain = float(args.exposure or 200), float(args.gain or 0)
        self.skipped, self.n, self.t0 = 0, 0, time.time()
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        r2 = ((xx - self.w / 2) ** 2 + (yy - self.h / 2) ** 2) / (self.w / 2) ** 2
        self.bg = np.clip(230 - 60 * r2, 0, 255).astype(np.float32)  # vignetted white
        self.rng = np.random.default_rng(0)
        self.balls = []
        self.next_drop = 0.5

    exposure = property(lambda s: s._exp)
    gain = property(lambda s: s._gain)

    def set_exposure(self, us):
        self._exp = float(np.clip(us, 20, 100000))
        return self._exp

    def set_gain(self, g):
        self._gain = float(np.clip(g, 0, 24))
        return self._gain

    def white_balance_once(self):
        pass

    def grab(self):
        self.n += 1
        t = self.n / self.fps
        lag = t - (time.time() - self.t0)
        if lag > 0:
            time.sleep(lag)  # real-time pacing
        if t >= self.next_drop:  # new marble every 2-3 s, sometimes a bounce
            colour = self.rng.integers(30, 255, 3)
            self.balls.append(dict(x=self.rng.uniform(0.35, 0.65) * self.w, y=-60.0, v=900.0,
                                   r=self.rng.uniform(40, 60), c=colour, bounce=self.rng.random() < 0.3))
            self.next_drop = t + self.rng.uniform(2.0, 3.0)
        scale = (self._exp / 200) * 10 ** (self._gain / 20)
        if getattr(self, "_scale", None) != scale:  # cache the background for this brightness
            self._scale = scale
            bg = np.clip(self.bg * scale, 0, 255).astype(np.uint8)
            self._bg = np.repeat(bg[..., None], 3, axis=2)
            self._noise = [self.rng.integers(-3, 4, (self.h, self.w), dtype=np.int16) for _ in range(4)]
        img = self._bg.copy()
        dt = 1 / self.fps
        for b in list(self.balls):
            b["v"] += 9810 * 0.25 * dt  # px/s^2 (0.25 mm/px)
            b["y"] += b["v"] * dt
            if b["y"] > self.h + 80:
                if b["bounce"]:
                    b["bounce"], b["v"], b["y"] = False, -700.0, self.h + 60
                else:
                    self.balls.remove(b)
                    continue
            col = [min(255.0, float(v) * scale) for v in b["c"]]
            cv2.circle(img, (int(b["x"]), int(b["y"])), int(b["r"]), col, -1, cv2.LINE_AA)
            cv2.circle(img, (int(b["x"] - b["r"] / 3), int(b["y"] - b["r"] / 3)), int(b["r"] / 5), (255, 255, 255), -1)
        bayer = np.empty((self.h, self.w), np.uint8)  # build an RGGB mosaic from the BGR image
        bayer[0::2, 0::2] = img[0::2, 0::2, 2]
        bayer[0::2, 1::2] = img[0::2, 1::2, 1]
        bayer[1::2, 0::2] = img[1::2, 0::2, 1]
        bayer[1::2, 1::2] = img[1::2, 1::2, 0]
        bayer = np.clip(bayer + self._noise[self.n % 4], 0, 255).astype(np.uint8)  # sensor noise
        return bayer, {"frame_id": self.n, "cam_ts": int(t * 1e9)}

    def settings(self):
        return {"DeviceModelName": self.model, "PixelFormat": self.pixel_format, "Width": self.w,
                "Height": self.h, "ExposureTime": self._exp, "Gain": self._gain, "AcquisitionFrameRate": self.fps}

    def save_pfs(self, path):
        pass

    def close(self):
        pass


# --------------------------------------------------------------------------
# Drop detection: background subtraction inside the ROI
# --------------------------------------------------------------------------
class DropDetector:
    """Decides, frame by frame, whether something is moving through the ROI.

    The frame is shrunk by `scale` (area averaging, which also removes the
    Bayer pattern), compared with a background image and thresholded.
    The number of changed pixels inside the ROI is the "foreground area".
    """

    def __init__(self, shape, scale=4, thresh=25, min_area=15, roi=None, bayer=True):
        self.scale, self.thresh, self.min_area, self.bayer = scale, thresh, min_area, bayer
        self.small_shape = (shape[1] // scale, shape[0] // scale)  # (w, h) for cv2.resize
        self.roi = roi or [0, 0, shape[1], shape[0]]  # x, y, w, h in full-resolution pixels
        self.bg = None
        self.kernel = np.ones((3, 3), np.uint8)

    def small(self, raw):
        """Shrunken colour image. Colour matters: a pale marble on the white tube can have
        almost the same brightness as the background but a different hue."""
        if raw.ndim == 2 and self.bayer:  # split the mosaic into its R, G, B planes (half size)
            raw = np.dstack([raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 1::2]])
        return cv2.resize(raw, self.small_shape, interpolation=cv2.INTER_AREA)

    def set_background(self, raws):
        smalls = np.stack([self.small(r) for r in raws])
        self.bg = np.median(smalls, axis=0).astype(np.float32)

    def measure(self, raw):
        """Return (foreground area in small pixels, bbox in full-res pixels or None, small image)."""
        s = self.small(raw)
        if self.bg is None:
            self.bg = s.astype(np.float32)
        x, y, w, h = [v // self.scale for v in self.roi]
        diff = cv2.absdiff(s[y:y + h, x:x + w], self.bg[y:y + h, x:x + w].astype(np.uint8))
        if diff.ndim == 3:
            diff = diff.max(axis=2)  # changed in ANY colour channel
        mask = cv2.morphologyEx((diff > self.thresh).astype(np.uint8), cv2.MORPH_OPEN, self.kernel)
        area = int(cv2.countNonZero(mask))
        bbox = None
        if area >= self.min_area:
            bx, by, bw, bh = cv2.boundingRect(mask)
            k = self.scale
            bbox = [(bx + x) * k, (by + y) * k, bw * k, bh * k]
        return area, bbox, s

    def adapt(self, s, alpha=0.02):
        """Slowly follow lighting drift while the scene is empty."""
        cv2.accumulateWeighted(s.astype(np.float32), self.bg, alpha)


# --------------------------------------------------------------------------
# Background writer (PNG encoding must not slow down the grab loop)
# --------------------------------------------------------------------------
class Writer(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.last_preview = None
        self.preview_version = 0
        self.start()

    def run(self):
        while True:
            job = self.q.get()
            try:
                job()
            except Exception as e:
                print("  WRITE ERROR:", e)
            self.q.task_done()

    def submit(self, fn):
        self.q.put(fn)


PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1]  # fast, still lossless


def save_drop(writer, ddir, frames, meta, pixfmt):
    def job():
        os.makedirs(ddir, exist_ok=True)
        bgr = []
        for i, (raw, info) in enumerate(frames):
            cv2.imwrite(os.path.join(ddir, info["file"]), raw, PNG)
            bgr.append(to_bgr(raw, pixfmt))
        write_json(os.path.join(ddir, "meta.json"), meta)  # written last = drop is complete
        # contact sheet cropped around the union of all detected boxes
        boxes = [f["bbox"] for f in meta["frames"] if f["bbox"]]
        crops = bgr
        if boxes:
            x0 = max(0, min(b[0] for b in boxes) - 40)
            x1 = min(bgr[0].shape[1], max(b[0] + b[2] for b in boxes) + 40)
            crops = [im[:, x0:x1] for im in bgr]
        # show at most 16 frames: the ones where the object was detected, evenly sampled
        idx = [i for i, f in enumerate(meta["frames"]) if f["bbox"]] or list(range(len(crops)))
        idx = [idx[j] for j in np.linspace(0, len(idx) - 1, min(16, len(idx))).astype(int)]
        sheet = montage([crops[i] for i in idx], cols=min(8, len(idx)), width=160,
                        labels=[f"{i} a={meta['frames'][i]['area']}" for i in idx])
        cv2.imwrite(os.path.join(ddir, "preview.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        writer.last_preview = (os.path.basename(ddir), sheet)
        writer.preview_version += 1
    writer.submit(job)


# --------------------------------------------------------------------------
# Session bookkeeping
# --------------------------------------------------------------------------
def load_labels(path):
    labels = []
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                labels.append(line)
    return labels


def next_index(folder, prefix):
    """Next free running number for files/folders named <prefix>_NNNN."""
    if not os.path.isdir(folder):
        return 0
    nums = []
    for n in os.listdir(folder):
        stem = os.path.splitext(n)[0]
        if stem.startswith(prefix + "_") and stem[len(prefix) + 1:].isdigit():
            nums.append(int(stem[len(prefix) + 1:]))
    return max(nums) + 1 if nums else 0


def count_drops(session, label):
    d = os.path.join(session, "drops", label)
    if not os.path.isdir(d):
        return 0
    return sum(os.path.isfile(os.path.join(d, x, "meta.json")) for x in os.listdir(d))


put_text = draw_text  # see marble_io.draw_text


HELP = __doc__.split("Keys in the live window (press h to show them on screen):")[1].strip("\n").splitlines()


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=None, help="session folder name under data/ (default: today's date). "
                    "Re-using a name continues that session.")
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="data root (default vf/data)")
    ap.add_argument("--keep-camera-state", action="store_true",
                    help="do not reset the camera to factory defaults at start")
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.txt"))
    ap.add_argument("--sim", action="store_true", help="simulated camera, no hardware needed")
    ap.add_argument("--emulate", action="store_true", help="use the pylon camera emulator")
    ap.add_argument("--info", action="store_true", help="print camera info/settings and exit")
    ap.add_argument("--serial", default=None, help="camera serial number if several are connected")
    ap.add_argument("--load-pfs", default=None, help="load a saved camera.pfs first (reproduce a setup)")
    ap.add_argument("--pixel-format", default=None, help="e.g. BayerRG8 (default: first 8-bit Bayer, else Mono8)")
    ap.add_argument("--exposure", type=float, default=None, help="exposure time in microseconds (default 200)")
    ap.add_argument("--gain", type=float, default=None, help="gain in dB (default 0)")
    ap.add_argument("--fps", type=float, default=None, help="fixed frame rate (default: maximum)")
    ap.add_argument("--width", type=int, default=None, help="sensor AOI width (smaller = faster)")
    ap.add_argument("--height", type=int, default=None, help="sensor AOI height (smaller = faster)")
    ap.add_argument("--offset-x", type=int, default=None)
    ap.add_argument("--offset-y", type=int, default=None)
    ap.add_argument("--roi", type=int, nargs=4, default=None, metavar=("X", "Y", "W", "H"),
                    help="detection ROI in image pixels (instead of drawing it with o)")
    ap.add_argument("--pre", type=int, default=5, help="frames kept before the trigger")
    ap.add_argument("--post", type=int, default=5, help="quiet frames that end a passage")
    ap.add_argument("--merge", type=float, default=0.6, help="seconds: a re-trigger within this gap "
                    "(bounce, roll-back) is stored in the SAME drop")
    ap.add_argument("--max-frames", type=int, default=300, help="cap per drop (something stuck in view)")
    ap.add_argument("--record-seconds", type=float, default=4.0, help="length of continuous recording (key r)")
    ap.add_argument("--headless", type=float, default=0, help="no window, run N seconds armed (testing)")
    args = ap.parse_args()

    if args.emulate:
        os.environ["PYLON_CAMEMU"] = "1"
    cam = SimCamera(args) if args.sim else BaslerCamera(args)

    if args.info:
        print(f"Camera: {cam.model}  serial {cam.serial}  pixel format {cam.pixel_format}")
        for k, v in cam.settings().items():
            print(f"  {k:32s} {v}")
        if not args.sim:
            print("  available pixel formats:", list(cam.cam.PixelFormat.Symbolics))
        t0, n = time.time(), 0
        while time.time() - t0 < 2:
            n += cam.grab()[0] is not None
        print(f"  measured frame rate over 2 s: {n / 2:.1f} fps, lost frames: {cam.skipped}")
        cam.close()
        return

    original = os.path.realpath(os.path.join(HERE, "..", "data"))
    target = os.path.realpath(args.data)
    if target == original or target.startswith(original + os.sep):
        sys.exit(f"refusing to write into the original database {original}: use vf/data (the default)")
    labels = load_labels(args.labels)
    session = os.path.join(args.data, args.session or datetime.date.today().strftime("%Y%m%d"))
    os.makedirs(session, exist_ok=True)
    sess_file = os.path.join(session, "session.json")
    sess = read_json(sess_file) if os.path.isfile(sess_file) else {}

    first, info = None, None
    while first is None:
        first, info = cam.grab()
    pixfmt = cam.pixel_format
    demosaic_as = sess.get("demosaic_as", pixfmt) if pixfmt.startswith("Bayer") else pixfmt
    det = DropDetector(first.shape, thresh=sess.get("thresh", 25), min_area=sess.get("min_area", 15),
                       roi=args.roi or (sess.get("roi") if sess.get("frame_shape") == list(first.shape) else None),
                       bayer=pixfmt.startswith("Bayer"))
    writer = Writer()

    def save_session(pfs=False):
        sess.update(dict(camera_model=cam.model, camera_serial=cam.serial, pixel_format=pixfmt,
                         demosaic_as=demosaic_as, frame_shape=list(first.shape), roi=det.roi,
                         thresh=det.thresh, min_area=det.min_area, detector_scale=det.scale,
                         camera=cam.settings(), updated=datetime.datetime.now().isoformat(timespec="seconds"),
                         args={k: v for k, v in vars(args).items() if k not in ("data",)}))
        write_json(sess_file, sess)
        if pfs:  # pauses the stream, so only at start and at quit
            cam.save_pfs(os.path.join(session, "camera.pfs"))

    def grab_burst(n):
        out = []
        while len(out) < n:
            f, _ = cam.grab()
            if f is not None:
                out.append(f)
        return out

    bg_counter = [-1]

    def capture_background():
        frames = grab_burst(15)
        det.set_background(frames)
        bdir = os.path.join(session, "background")
        os.makedirs(bdir, exist_ok=True)
        med = np.median(np.stack(frames), axis=0).astype(np.uint8)
        # the file is written later by the writer thread, so count here (quick repeated b presses)
        idx = bg_counter[0] = max(bg_counter[0] + 1, next_index(bdir, "bg"))
        writer.submit(lambda: cv2.imwrite(os.path.join(bdir, f"bg_{idx:03d}.png"), med, PNG))
        print(f"  background captured (bg_{idx:03d}.png)")

    capture_background()
    save_session(pfs=True)

    li = 0
    marble = 0  # caliper-marble number of the drops (0 = random, unmeasured marble)
    counts = {lb: count_drops(session, lb) for lb in labels}
    armed = bool(args.headless)
    show_help, zoom = False, False
    pre = collections.deque(maxlen=args.pre)
    event, quiet, gap_until, segments = None, 0, None, 0
    recording = None
    last_saved = []  # stack of saved drop dirs (for undo)
    used_idx = {}  # label -> last drop number handed out in this run
    stats = collections.deque(maxlen=200)
    last_area, last_bbox, latest = 0, None, first
    t_last_show, t_start, preview_seen = 0.0, time.time(), 0
    status_msg, status_until = "", 0.0
    win = "capture  (h = help)"
    if not args.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1100, 800)

    def flash(msg, secs=2.5):
        nonlocal status_msg, status_until
        status_msg, status_until = msg, time.time() + secs
        print(" ", msg)

    def finish_event():
        nonlocal event
        label = labels[li]
        ldir = os.path.join(session, "drops", label)
        # the folder is created later by the writer thread, so also remember the numbers
        # handed out in this run (two quick drops must never get the same number)
        idx = max(next_index(ldir, label), used_idx.get(label, -1) + 1)
        used_idx[label] = idx
        ddir = os.path.join(ldir, f"{label}_{idx:04d}")
        frames_meta = []
        for i, (_, inf) in enumerate(event):
            inf["file"] = f"f{i:03d}.png"
            frames_meta.append(inf)
        meta = dict(label=label, drop_id=os.path.basename(ddir), session=os.path.basename(session),
                    time=datetime.datetime.now().isoformat(timespec="milliseconds"),
                    pixel_format=pixfmt, demosaic_as=demosaic_as, segments=segments,
                    n_frames=len(event), roi=det.roi, thresh=det.thresh, min_area=det.min_area,
                    exposure_us=cam.exposure, gain=cam.gain, camera_model=cam.model, marble_no=marble,
                    frames=frames_meta)
        save_drop(writer, ddir, event, meta, demosaic_as)
        counts[label] = counts.get(label, 0) + 1
        last_saved.append((label, ddir))
        flash(f"saved {meta['drop_id']} marble {marble}  ({len(event)} frames, {segments} segment{'s' if segments > 1 else ''})")
        event = None

    try:
        while True:
            raw, info = cam.grab()
            now = time.time()
            if raw is None:
                if event is not None and gap_until and now > gap_until:
                    finish_event()
                continue
            stats.append(now)
            latest = raw
            area, bbox, small = det.measure(raw)
            last_area, last_bbox = area, bbox if bbox else last_bbox
            info.update(host_t=round(now - t_start, 6), area=area, bbox=bbox)

            # ---- continuous recording (key r)
            if recording is not None:
                recording["frames"].append((raw, dict(info)))
                if now >= recording["until"] or len(recording["frames"]) >= 3000:
                    rdir, rec = recording["dir"], recording["frames"]
                    for i, (_, inf) in enumerate(rec):
                        inf["file"] = f"f{i:04d}.png"

                    def job(rdir=rdir, rec=rec):
                        os.makedirs(rdir, exist_ok=True)
                        for r_, inf_ in rec:
                            cv2.imwrite(os.path.join(rdir, inf_["file"]), r_, PNG)
                        write_json(os.path.join(rdir, "meta.json"), dict(
                            pixel_format=pixfmt, demosaic_as=demosaic_as, label=labels[li],
                            exposure_us=cam.exposure, gain=cam.gain, frames=[i_ for _, i_ in rec]))
                    writer.submit(job)
                    flash(f"recording saved: {os.path.basename(rdir)} ({len(rec)} frames)")
                    recording = None

            # ---- drop state machine
            triggered = area >= det.min_area
            if event is None:
                if armed and triggered:
                    event, quiet, gap_until, segments = list(pre) + [(raw, info)], 0, None, 1
                else:
                    pre.append((raw, info))
                    if not triggered:
                        det.adapt(small)
            elif gap_until is None:  # inside a passage
                event.append((raw, info))
                quiet = 0 if triggered else quiet + 1
                if quiet >= args.post or len(event) >= args.max_frames:
                    if len(event) >= args.max_frames:
                        flash("max frames reached: something stuck in view? press b when empty", 4)
                        finish_event()
                    else:
                        gap_until = now + args.merge
                        pre.clear()
            else:  # passage over, waiting a moment in case it comes back (bounce)
                if triggered:
                    event += list(pre) + [(raw, info)]
                    quiet, gap_until, segments = 0, None, segments + 1
                else:
                    pre.append((raw, info))
                    if now > gap_until:
                        finish_event()
                        pre.clear()

            # ---- headless test mode
            if args.headless:
                if now - t_start > args.headless:
                    break
                continue

            # ---- display (~25 Hz, the grab loop runs at full camera speed)
            if now - t_last_show < 0.04:
                continue
            t_last_show = now
            disp = to_bgr(latest, demosaic_as)
            x, y, w, h = det.roi
            # focus = variance of the Laplacian inside the ROI (higher = sharper, lab 2/4)
            g = cv2.cvtColor(disp[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
            sharp = cv2.Laplacian(g, cv2.CV_64F).var()
            sat = 100.0 * np.count_nonzero(g >= 250) / g.size  # over-exposed pixels
            if zoom:
                disp = disp[y:y + h, x:x + w].copy()
                x, y = 0, 0
            if not zoom:
                cv2.rectangle(disp, (x, y), (x + w, y + h), (255, 200, 0), 2)
            if last_bbox and not zoom:
                bx, by, bw, bh = last_bbox
                cv2.rectangle(disp, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
            scale = 1100 / disp.shape[1] if disp.shape[1] > 1100 and not zoom else 1.0
            if scale != 1.0:
                disp = cv2.resize(disp, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            fps = (len(stats) - 1) / (stats[-1] - stats[0]) if len(stats) > 1 else 0
            lines = [
                f"[{li + 1}] {labels[li]}   marble {marble if marble else '- (random)'}   "
                f"drops: {counts.get(labels[li], 0)}   "
                f"{'ARMED' if armed else 'disarmed (SPACE)'}{'   REC' if recording else ''}",
                f"exp {cam.exposure:.0f} us   gain {cam.gain:.1f}   {fps:.0f} fps   lost {cam.skipped}   "
                f"errors {getattr(cam, 'errors', 0)}   "
                f"queue {writer.q.qsize()}",
                f"fg area {last_area} (min {det.min_area})   thresh {det.thresh}   "
                f"focus {sharp:.0f}   brightness {g.mean():.0f} (aim 170-200)   saturated {sat:.1f}%",
            ]
            put_text(disp, lines, color=(0, 0, 255) if armed else (0, 255, 0))
            if status_msg and now < status_until:
                put_text(disp, [status_msg], org=(10, disp.shape[0] - 16), color=(0, 255, 255))
            if show_help:
                put_text(disp, [ln.strip() for ln in HELP], org=(10, 110), scale=0.5, color=(255, 255, 255))
            cv2.imshow(win, disp)
            if writer.preview_version != preview_seen and writer.last_preview:
                preview_seen = writer.preview_version
                cv2.imshow("last drop", writer.last_preview[1])

            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            ch = chr(key)
            if key in (27, ord("q")):
                break
            elif ch in "1234567890":
                i = (int(ch) - 1) % 10
                if i < len(labels):
                    li = i
            elif ch == "]":
                li = (li + 1) % len(labels)
            elif ch == "[":
                li = (li - 1) % len(labels)
            elif ch in "mn":
                marble = (marble + (1 if ch == "m" else -1)) % 10
                flash(f"marble number {marble if marble else '0 = random, unmeasured'}")
            elif ch == " ":
                armed = not armed
                det.adapt(small, 1.0)
            elif ch == "u":
                if last_saved:
                    lb, d = last_saved.pop()
                    writer.submit(lambda d=d: shutil.rmtree(d, ignore_errors=True))
                    counts[lb] -= 1
                    flash(f"deleted {os.path.basename(d)}")
                else:
                    flash("nothing to undo")
            elif ch == "b":
                capture_background()
                flash("new background")
            elif ch == "o":
                big = to_bgr(latest, demosaic_as)
                s = min(1.0, 1000 / big.shape[1], 750 / big.shape[0])  # must fit on a laptop screen
                r = cv2.selectROI("draw ROI, ENTER = ok, c = cancel",
                                  cv2.resize(big, None, fx=s, fy=s), showCrosshair=False)
                cv2.destroyWindow("draw ROI, ENTER = ok, c = cancel")
                if r[2] > 8 and r[3] > 8:
                    k = det.scale
                    det.roi = [int(v / s) // k * k for v in r]
                    save_session()
                    flash(f"ROI = {det.roi}")
            elif ch == "s":
                sdir = os.path.join(session, "stills")
                os.makedirs(sdir, exist_ok=True)
                idx = next_index(sdir, labels[li])
                p = os.path.join(sdir, f"{labels[li]}_{idx:03d}.png")
                im = latest.copy()
                writer.submit(lambda p=p, im=im: cv2.imwrite(p, im, PNG))
                flash(f"still saved: {os.path.basename(p)}")
            elif ch == "r" and recording is None:
                cdir = os.path.join(session, "continuous")
                idx = next_index(cdir, "rec") if os.path.isdir(cdir) else 0
                recording = dict(dir=os.path.join(cdir, f"rec_{idx:03d}"), frames=[],
                                 until=now + args.record_seconds)
                os.makedirs(recording["dir"], exist_ok=True)  # reserve the number
                flash(f"recording {args.record_seconds:.0f} s ...")
            # No Shift combinations: the window does not report Shift, so "E" arrived as "e".
            # Key = more, the key below it on the keyboard = less.
            elif ch in "ed":
                cam.set_exposure(cam.exposure * (1.25 if ch == "e" else 0.8))
                flash(f"exposure {cam.exposure:.0f} us")
            elif ch in "gv":
                cam.set_gain(cam.gain + (1 if ch == "g" else -1))
                flash(f"gain {cam.gain:.1f} dB")
            elif ch in "ik":
                det.thresh = max(3, det.thresh + (2 if ch == "i" else -2))
                flash(f"trigger threshold {det.thresh}")
            elif ch in "az":
                det.min_area = max(2, int(det.min_area * 1.25) + 1 if ch == "a" else int(det.min_area * 0.8))
                flash(f"minimum blob area {det.min_area}")
            elif ch == "w":
                cam.white_balance_once()
                flash("auto white balance once")
            elif ch == "c" and pixfmt.startswith("Bayer"):
                pats = [p + "8" for p in BAYER_CODES]
                demosaic_as = pats[(pats.index(demosaic_as) + 1) % 4] if demosaic_as in pats else pats[0]
                flash(f"displaying as {demosaic_as}")
            elif ch == "f":
                zoom = not zoom
            elif ch == "h":
                show_help = not show_help
            if ch in "edgvikazwc":
                save_session()
    finally:
        if event is not None:
            finish_event()
        print("saving session settings, finishing writes ...")
        save_session(pfs=True)
        writer.q.join()
        cam.close()
        cv2.destroyAllWindows()
        print("drops per label:", {k: v for k, v in counts.items() if v})
        print("session folder:", session)


if __name__ == "__main__":
    main()
