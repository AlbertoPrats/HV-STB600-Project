"""Manual camera configuration for the marble-drop rig (Basler a2A2448-75ucPRO).

Run this first. It shows the live image, lets you tune the camera and the drop
detector by hand, and writes everything to camera_settings.json, which
capture.py then loads without offering any controls.

The camera is mounted sideways, so the marble falls along the image rows.
The sensor's frame rate depends only on the ROI *height* (number of rows read
out), so draw a wide, short strip that covers the pipe:
    2448x2048 -> 75 fps, x600 -> 223 fps, x300 -> 372 fps, x200 -> 486 fps.
The width does not change the frame rate, but it costs USB bandwidth
and processing time, so keep it no wider than the pipe span. Measured on the
lab laptop (2026-12-16): up to ~180 MB/s every frame arrives (1600x300 at
372 fps), at ~270 MB/s (2448x300) 20-30 % of the frames are lost. The status
line shows the USB load and warns above 200 MB/s.

Workflow
    1. Full-frame view (sensor orientation): drag the mouse to draw the ROI,
       then press A to apply it. F goes back to full frame.
    2. In the ROI view tune exposure (short = no motion blur) and gain with the
       keys below; X highlights saturated pixels. Hold a white card in view and
       press W for a one-shot white balance.
    3. Drop a few marbles and tune the detector keys until "activity" goes
       red for every marble and stays grey when the pipe is empty.
    4. Press S to save. Q quits.
    The "controls" window lists every key with the current value.

Keys (upper key = up, the key below it = down; Shift = 10x step)
    E / D  exposure (5 us)        G / V  gain (0.5 dB)
    U / J  diff thresh (1)        I / K  min pixels (2)
    O / L  pre frames (1)         Y / H  post frames (1)
    mouse drag  draw ROI (full-frame view)      A  apply ROI       F  full frame
    W  white balance once    M  Bayer <-> Mono8    R  rotate view/saved frames
    X  saturation overlay    B  reset background   S  save         Q/Esc quit
    P  snapshot: current view + raw frame -> ../data/config_snapshots/
"""

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import cv2
import numpy as np
from pypylon import pylon

HERE = Path(__file__).resolve().parent
DEFAULT_SETTINGS = HERE / "camera_settings.json"

# Basler BayerRG8 corresponds to OpenCV's BG code (checked against the
# camera's own BGR8 output on 2026-12-16).
BAYER_TO_BGR = cv2.COLOR_BayerBG2BGR
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE,
             180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

DEFAULTS = {
    "camera": {
        "pixel_format": "BayerRG8",   # 1 byte/px and keeps colour (Mono8 also allowed)
        "width": 2448, "height": 2048, "offset_x": 12, "offset_y": 8,
        "exposure_us": 100.0,
        "gain_db": 6.0,
        "gamma": 1.0,                 # linear response: better for measuring
        "black_level": 0.0,
        "balance_ratio": None,        # {"Red": r, "Green": g, "Blue": b}; None = leave as is
        "reverse_x": False, "reverse_y": False,
    },
    "view": {"rotate": 0},            # clockwise degrees, applied to display and saved frames
    "detection": {
        "subsample": 4,               # detector works on an image shrunk by this factor
        "diff_thresh": 25,            # grey-level change that counts as "different"
        "min_pixels": 20,             # changed (subsampled) pixels needed for "object present"
        "bg_alpha": 0.05,             # background update rate while the pipe is empty
        "pre_frames": 4,              # frames kept before the first active frame
        "post_frames": 4,             # inactive frames kept after the object has left
        "min_frames": 2,              # shorter events are noise and are discarded
        "max_frames": 300,            # longer events = scene change, discarded + background reset
    },
    "capture": {
        # keys 1..9, 0 in order; t1..t8 = item_label in ../data/reference_measurements.csv
        # (no oversized / foreign objects available, add "large", "foreign" if needed)
        "labels": ["t1_clear_catseye", "t2_blue_solid", "t3_blue_speckled",
                   "t4_red_speckled", "t5_teal_solid", "t6_clear_orange",
                   "t7_white_swirl", "t8_orange_swirl"],
        "out_dir": "../data/raw",     # relative to this folder
        "save_mode": "bayer",         # "bayer": raw 1-channel PNG, unrotated, 3x smaller
                                      #   (debayer later with to_bgr(), then rotate());
                                      # "bgr": debayered + rotated PNG
        "png_compression": 1,         # 0-9, low = fast
    },
}


# --------------------------------------------------------------------------- settings
def load_settings(path=DEFAULT_SETTINGS):
    """Defaults overlaid with whatever is in the JSON file (if it exists)."""
    s = json.loads(json.dumps(DEFAULTS))
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        for sec, vals in saved.items():
            if isinstance(vals, dict) and sec in s:
                s[sec].update(vals)
            else:
                s[sec] = vals
    return s


def save_settings(s, path=DEFAULT_SETTINGS):
    Path(path).write_text(json.dumps(s, indent=2))


# --------------------------------------------------------------------------- camera
def open_camera():
    tl = pylon.TlFactory.GetInstance()
    devices = tl.EnumerateDevices()
    if not devices:
        raise SystemExit("No Basler camera found (USB 3 port? pylon Viewer closed?)")
    cam = pylon.InstantCamera(tl.CreateDevice(devices[0]))
    cam.Open()
    return cam


def snap(value, node):
    """Clamp value into the node's range and round it down to its increment."""
    inc = node.Inc
    v = int(min(max(value, node.Min), node.Max))
    return v - (v - node.Min) % inc


USB_WARN_MBS = 200       # above this the lab laptop starts losing frames
FULL_VIEW_LIMIT = 150e6  # bytes/s while previewing the full sensor


def set_roi(cam, width, height, offset_x, offset_y):
    """Camera must not be grabbing. Offsets first go to 0 so any size fits.
    The full sensor (only used to draw the ROI) is throttled so the preview
    stays usable; any real ROI runs at full speed."""
    full = width >= cam.Width.Max and height >= cam.Height.Max
    cam.DeviceLinkThroughputLimitMode.Value = "On" if full else "Off"
    if full:
        cam.DeviceLinkThroughputLimit.Value = int(FULL_VIEW_LIMIT)
    cam.OffsetX.Value = 0
    cam.OffsetY.Value = 0
    cam.Width.Value = snap(width, cam.Width)
    cam.Height.Value = snap(height, cam.Height)
    cam.OffsetX.Value = snap(offset_x, cam.OffsetX)
    cam.OffsetY.Value = snap(offset_y, cam.OffsetY)


def apply_settings(cam, s):
    """Write the 'camera' section to the camera. Camera must not be grabbing."""
    c = s["camera"]
    cam.PixelFormat.Value = c["pixel_format"]
    set_roi(cam, c["width"], c["height"], c["offset_x"], c["offset_y"])
    cam.ExposureAuto.Value = "Off"
    cam.ExposureTime.Value = float(c["exposure_us"])
    cam.GainAuto.Value = "Off"
    cam.Gain.Value = float(c["gain_db"])
    cam.Gamma.Value = float(c["gamma"])
    cam.BlackLevel.Value = float(c["black_level"])
    cam.ReverseX.Value = bool(c["reverse_x"])
    cam.ReverseY.Value = bool(c["reverse_y"])
    cam.AcquisitionFrameRateEnable.Value = False      # run as fast as the ROI allows
    cam.DeviceLinkThroughputLimitMode.Value = "Off"
    if c.get("balance_ratio") and c["pixel_format"].startswith("Bayer"):
        cam.BalanceWhiteAuto.Value = "Off"
        for ch, ratio in c["balance_ratio"].items():
            cam.BalanceRatioSelector.Value = ch
            cam.BalanceRatio.Value = float(ratio)


def read_camera_state(cam, s):
    """Copy the camera's current values back into the settings dict."""
    c = s["camera"]
    c.update(pixel_format=cam.PixelFormat.Value,
             width=cam.Width.Value, height=cam.Height.Value,
             offset_x=cam.OffsetX.Value, offset_y=cam.OffsetY.Value,
             exposure_us=round(cam.ExposureTime.Value, 1),
             gain_db=round(cam.Gain.Value, 2),
             gamma=cam.Gamma.Value, black_level=cam.BlackLevel.Value,
             reverse_x=cam.ReverseX.Value, reverse_y=cam.ReverseY.Value)
    if c["pixel_format"].startswith("Bayer"):
        ratios = {}
        for ch in ("Red", "Green", "Blue"):
            cam.BalanceRatioSelector.Value = ch
            ratios[ch] = round(cam.BalanceRatio.Value, 4)
        c["balance_ratio"] = ratios
    s["info"] = {
        "model": cam.DeviceModelName.Value,
        "serial": cam.DeviceSerialNumber.Value,
        "resulting_fps": round(cam.ResultingFrameRate.Value, 1),
        "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    return s


# --------------------------------------------------------------------------- image helpers
def to_bgr(raw, pixel_format):
    if pixel_format.startswith("Bayer"):
        return cv2.cvtColor(raw, BAYER_TO_BGR)
    return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)


def rotate(img, deg):
    code = ROTATIONS[deg]
    return img if code is None else cv2.rotate(img, code)


class DropDetector:
    """Background subtraction on a shrunk copy of the raw frame.

    Shrinking a Bayer image with INTER_AREA averages R, G and B in each block,
    giving a cheap brightness image (~0.1 ms per frame at 2448x300), so the
    test works for dark and bright marbles alike.
    """

    def __init__(self, det):
        self.det = det
        self.bg = None

    def reset(self):
        self.bg = None

    def __call__(self, raw):
        f = self.det["subsample"]
        h, w = raw.shape[:2]
        small = cv2.resize(raw, (w // f, h // f), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        if self.bg is None or self.bg.shape != small.shape:
            self.bg = small.copy()
            return 0, False
        diff = cv2.absdiff(small, self.bg)
        count = int(np.count_nonzero(diff > self.det["diff_thresh"]))
        active = count >= self.det["min_pixels"]
        if not active:   # only learn the background while the pipe is empty
            cv2.accumulateWeighted(small, self.bg, self.det["bg_alpha"])
        return count, active


def estimate_fps(height):
    """Rough fps for an ROI height, from measurements on this camera."""
    return 1.0 / (0.868e-3 + 6.06e-6 * height)


def put_lines(img, lines, org=(10, 25), scale=0.6, color=(0, 255, 255)):
    """Text lines, each drawn once on a dark box so it reads on any image."""
    x, y = org
    for ln in lines:
        (tw, th), base = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + base + 2), (25, 25, 25), -1)
        cv2.putText(img, ln, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += int(28 * scale / 0.6)


# --------------------------------------------------------------------------- GUI
VIEW = "cam_config"
CTRL = "controls"
MAX_DISPLAY_W, MAX_DISPLAY_H = 1280, 800

# (increase key, decrease key, label, section, key, step, min, max, format)
# The decrease key is the one below the increase key on the keyboard.
# Shift (capital letter) = 10x step.
KEYS = [
    ("e", "d", "exposure", "camera", "exposure_us", 5, 10, 10000, "{:.0f} us"),
    ("g", "v", "gain", "camera", "gain_db", 0.5, 0, 24, "{:.1f} dB"),
    ("u", "j", "diff thresh", "detection", "diff_thresh", 1, 1, 255, "{:.0f}"),
    ("i", "k", "min pixels", "detection", "min_pixels", 2, 1, 5000, "{:.0f}"),
    ("o", "l", "pre frames", "detection", "pre_frames", 1, 0, 200, "{:.0f}"),
    ("y", "h", "post frames", "detection", "post_frames", 1, 1, 200, "{:.0f}"),
]
STEP_KEYS = {}
for _up, _down, *_rest in KEYS:
    STEP_KEYS[_up], STEP_KEYS[_down] = (tuple(_rest), 1), (tuple(_rest), -1)

OTHER_KEYS = [
    "mouse drag: draw ROI (full view)",
    "A apply ROI     F full frame",
    "W white balance once (white card in view)",
    "M Bayer <-> Mono8     R rotate",
    "X saturation overlay  B reset background",
    "P snapshot   S save   Q / Esc quit",
]


class Config:
    def __init__(self, settings_path):
        self.path = Path(settings_path)
        self.s = load_settings(self.path)
        self.cam = open_camera()
        self.cam.MaxNumBuffer.Value = 10
        apply_settings(self.cam, self.s)
        # Full sensor at start only if no ROI has been saved yet
        self.full_mode = not self.path.exists()
        self.roi_saved = (self.s["camera"]["width"], self.s["camera"]["height"],
                          self.s["camera"]["offset_x"], self.s["camera"]["offset_y"])
        if self.full_mode:
            set_roi(self.cam, 10**6, 10**6, 0, 0)
        self.drag = None          # (x0, y0, x1, y1) in sensor pixels
        self.scale = 1.0
        self.sat_overlay = False
        self.detector = DropDetector(self.s["detection"])
        self.dirty = False
        self.msg = ""
        self._fps_t, self._fps_n, self.fps = time.time(), 0, 0.0

    def say(self, text):
        self.msg = text
        print(text, flush=True)

    # ---- camera helpers
    def restart(self, fn):
        """Run fn with grabbing stopped (needed for ROI / pixel format)."""
        self.cam.StopGrabbing()
        fn()
        self.detector.reset()
        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    def apply_drag_roi(self):
        if not self.drag:
            self.say("Draw a rectangle first.")
            return
        x0, y0, x1, y1 = self.drag
        x, y = min(x0, x1), min(y0, y1)
        w, h = abs(x1 - x0), abs(y1 - y0)
        if w < 16 or h < 8:
            self.say("ROI too small.")
            return
        self.restart(lambda: set_roi(self.cam, w, h, x, y))
        self.full_mode = False
        self.dirty = True
        self.say(f"ROI applied: {self.cam.Width.Value}x{self.cam.Height.Value}")

    def full_frame(self):
        c = self.cam
        self.roi_saved = (c.Width.Value, c.Height.Value, c.OffsetX.Value, c.OffsetY.Value)
        self.restart(lambda: set_roi(self.cam, 10**6, 10**6, 0, 0))
        self.full_mode = True

    def step(self, ch):
        """Handle a parameter key; returns False if ch is not one."""
        big = ch.isupper()
        hit = STEP_KEYS.get(ch.lower())
        if hit is None:
            return False
        (label, sec, key, step, lo, hi, fmt), sign = hit
        new = min(max(self.s[sec][key] + sign * step * (10 if big else 1), lo), hi)
        if key == "exposure_us":
            self.cam.ExposureTime.Value = float(new)
            new = round(self.cam.ExposureTime.Value, 1)
        elif key == "gain_db":
            self.cam.Gain.Value = float(new)
            new = round(self.cam.Gain.Value, 2)
        if sec == "camera":
            # the whole image changes brightness: relearn the empty-pipe background,
            # otherwise every frame looks "active" and the background never updates
            self.detector.reset()
        self.s[sec][key] = new
        self.dirty = True
        self.msg = f"{label} -> {fmt.format(new)}"
        return True

    # ---- GUI
    def build_gui(self):
        cv2.namedWindow(VIEW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(VIEW, self.on_mouse)
        cv2.namedWindow(CTRL, cv2.WINDOW_AUTOSIZE)

    def controls_image(self):
        """Key map with the current values (replaces the old slider window)."""
        img = np.full((40 + 30 * len(KEYS) + 24 * len(OTHER_KEYS) + 40, 520, 3), 25, np.uint8)
        put_lines(img, ["key up / down   (Shift = 10x step)"], org=(12, 28), scale=0.55,
                  color=(160, 160, 160))
        y = 64
        for up, down, label, sec, key, _, _, _, fmt in KEYS:
            cv2.putText(img, f"{up.upper()} / {down.upper()}", (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, label, (110, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(img, fmt.format(self.s[sec][key]), (330, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (235, 235, 235), 1, cv2.LINE_AA)
            y += 30
        put_lines(img, OTHER_KEYS, org=(12, y + 12), scale=0.5, color=(200, 200, 200))
        return img

    def on_mouse(self, event, x, y, flags, _):
        if not self.full_mode:
            return
        sx, sy = int(x / self.scale), int(y / self.scale)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = [sx, sy, sx, sy]
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON and self.drag:
            self.drag[2:] = [sx, sy]

    def render(self, raw, count, active):
        pf = self.cam.PixelFormat.Value
        img = to_bgr(raw, pf)
        if self.sat_overlay:
            img[raw >= 250] = (0, 0, 255)
        c = self.cam
        bw = c.Width.Value * c.Height.Value * c.ResultingFrameRate.Value / 1e6
        status = [f"{c.Width.Value}x{c.Height.Value} @ ({c.OffsetX.Value},{c.OffsetY.Value})  {pf}",
                  f"camera fps {c.ResultingFrameRate.Value:.0f}  (view {self.fps:.0f})  "
                  f"USB {bw:.0f} MB/s{'  TOO HIGH: narrow the ROI' if bw > USB_WARN_MBS else ''}",
                  f"exp {c.ExposureTime.Value:.0f} us  gain {c.Gain.Value:.1f} dB"
                  f"{'   * unsaved' if self.dirty else ''}"]
        if self.full_mode:
            # sensor orientation, so the drawn rectangle maps 1:1 to the ROI
            self.scale = min(1.0, MAX_DISPLAY_W / img.shape[1], MAX_DISPLAY_H / img.shape[0])
            img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            if self.drag:
                x0, y0, x1, y1 = (int(v * self.scale) for v in self.drag)
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
                h = abs(self.drag[3] - self.drag[1])
                status.append(f"drawn ROI {abs(self.drag[2] - self.drag[0])}x{h} "
                              f"-> ~{estimate_fps(h):.0f} fps   (A to apply)")
            else:
                status.append("FULL FRAME: drag a wide, short strip over the pipe, then A")
            if self.msg:
                status.append(self.msg)
            put_lines(img, status)
        else:
            img = rotate(img, self.s["view"]["rotate"])
            sc = min(1.0, MAX_DISPLAY_W / img.shape[1], MAX_DISPLAY_H / img.shape[0])
            img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            # status goes in a bar below the (possibly very short) image
            bar = np.zeros((175, max(img.shape[1], 700), 3), np.uint8)
            status.append(f"rotate {self.s['view']['rotate']} deg   {self.msg}")
            put_lines(bar, status, scale=0.55)
            col = (0, 0, 255) if active else (160, 160, 160)
            d = self.s["detection"]
            cv2.putText(bar, f"activity {count} / {d['min_pixels']}  {'OBJECT' if active else ''}",
                        (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
            canvas = np.zeros((img.shape[0] + bar.shape[0], bar.shape[1], 3), np.uint8)
            canvas[:img.shape[0], :img.shape[1]] = img
            canvas[img.shape[0]:] = bar
            img = canvas
        return img

    # ---- main loop
    def save(self):
        if self.full_mode:
            w, h, x, y = self.roi_saved
        read_camera_state(self.cam, self.s)
        if self.full_mode:   # keep the last applied ROI, not the full sensor
            self.s["camera"].update(width=w, height=h, offset_x=x, offset_y=y)
        save_settings(self.s, self.path)
        # full node dump too, for the report ("record the camera settings");
        # the camera refuses it while grabbing
        self.cam.StopGrabbing()
        try:
            pylon.FeaturePersistence.Save(str(self.path.with_suffix(".pfs")), self.cam.GetNodeMap())
        except Exception as e:
            print(f"(.pfs dump failed, JSON is fine: {e})")
        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        self.dirty = False
        self.say(f"Saved {self.path.name} (+ .pfs)  fps={self.s['info']['resulting_fps']}")

    def run(self):
        self.build_gui()
        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        quit_armed = False
        try:
            while True:
                res = self.cam.RetrieveResult(2000, pylon.TimeoutHandling_Return)
                if res is None or not res.IsValid():
                    continue
                if not res.GrabSucceeded():
                    res.Release()
                    continue
                raw = res.GetArray()
                res.Release()

                self._fps_n += 1
                if time.time() - self._fps_t > 1:
                    self.fps = self._fps_n / (time.time() - self._fps_t)
                    self._fps_t, self._fps_n = time.time(), 0

                count, active = (0, False) if self.full_mode else self.detector(raw)
                view = self.render(raw, count, active)
                cv2.imshow(VIEW, view)
                cv2.imshow(CTRL, self.controls_image())

                k = cv2.waitKey(1) & 0xFF
                if k == 255:
                    continue
                ch = chr(k)
                if ch in ("q", "Q", "\x1b"):
                    if self.dirty and not quit_armed:
                        self.say("Unsaved changes: S to save, Q again to quit without saving.")
                        quit_armed = True
                        continue
                    break
                quit_armed = False
                if self.step(ch):
                    continue
                ch = ch.lower()
                if ch == "a" and self.full_mode:
                    self.apply_drag_roi()
                elif ch == "f" and not self.full_mode:
                    self.full_frame()
                elif ch == "w":
                    if self.cam.PixelFormat.Value.startswith("Bayer"):
                        self.cam.BalanceWhiteAuto.Value = "Once"
                        self.dirty = True
                        self.say("White balance once: keep a white/grey card in view.")
                elif ch == "m":
                    new = "Mono8" if self.cam.PixelFormat.Value.startswith("Bayer") else "BayerRG8"
                    self.restart(lambda: setattr(self.cam.PixelFormat, "Value", new))
                    self.dirty = True
                elif ch == "r":
                    self.s["view"]["rotate"] = (self.s["view"]["rotate"] + 90) % 360
                    self.dirty = True
                elif ch == "x":
                    self.sat_overlay = not self.sat_overlay
                elif ch == "b":
                    self.detector.reset()
                    self.say("Detector background reset.")
                elif ch == "s":
                    self.save()
                elif ch == "p":
                    snap_dir = (HERE / "../data/config_snapshots").resolve()
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(str(snap_dir / f"{stamp}_view.png"), view)
                    cv2.imwrite(str(snap_dir / f"{stamp}_raw.png"), raw)
                    self.say(f"Snapshot {stamp} saved (activity {count}).")
        finally:
            self.cam.StopGrabbing()
            self.cam.Close()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", default=str(DEFAULT_SETTINGS), help="settings JSON to read/write")
    Config(ap.parse_args().settings).run()


if __name__ == "__main__":
    main()
