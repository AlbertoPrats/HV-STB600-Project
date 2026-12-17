"""Automatic marble-drop capture for the dataset.

Loads camera_settings.json (made with cam_config.py), applies it once and then
offers no camera controls, so all the time goes into grabbing. Every frame is
checked by the same DropDetector as in cam_config.py; when a marble enters the
ROI, the frames from slightly before to slightly after are saved as one event.

Keys (in the preview window)
    Space       arm / disarm (only armed events are saved)
    1..9, 0     choose the label of the next drops (list in the settings file)
    U           undo: delete the last saved event of this session (can repeat)
    Q / Esc     quit (waits until every event is written)

Every time you arm, the mean of the next 10 empty-pipe frames is saved as a
background image, and the events that follow point to it (for background
subtraction / segmentation later). Disarm + re-arm to refresh it, e.g. after
touching the light or the pipe.

Output (default ../data/raw/, ignored by git)
    <label>/<YYYYmmdd_HHMMSS_fff>_e<NNNNN>/f<NNN>.png   frames of one drop
    <label>/<...>/meta.json                             timestamps, block ids,
                                                        activity, trigger index
    backgrounds/<YYYYmmdd_HHMMSS_fff>.png               empty pipe, saved on arming
    events.csv                                          one row per saved event
    settings_<session>.json                             settings used this session

Threads: the grabber thread grabs, detects and assembles events; the writer
thread debayers and writes PNGs; the main thread only refreshes the preview
about 25 times a second, so the display never slows the acquisition.
"""

import argparse
import collections
import csv
import datetime as dt
import json
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from pypylon import pylon

from cam_config import (DEFAULT_SETTINGS, HERE, DropDetector, apply_settings,
                        load_settings, open_camera, put_lines, rotate, to_bgr)

LABEL_KEYS = "1234567890"
BG_FRAMES = 10            # empty-pipe frames averaged into one background image
PREVIEW_HZ = 25
PREVIEW_W = 1200


class Grabber(threading.Thread):
    """Grabs every frame, runs the detector and cuts out drop events."""

    def __init__(self, cam, settings, events_q, keep_long_events=False):
        super().__init__(daemon=True)
        self.cam = cam
        # capture.py discards over-long events (hand in view...); the demo keeps
        # them (truncated), because a drop must never be lost there
        self.keep_long_events = keep_long_events
        self.det = settings["detection"]
        self.detector = DropDetector(self.det)
        self.events_q = events_q
        self.ring = collections.deque(maxlen=self.det["pre_frames"] + 1)
        self.stop_flag = threading.Event()
        # state shared with the UI (plain attribute writes, read-only for the UI)
        self.armed = False
        self.label = settings["capture"]["labels"][0]
        self.latest = None            # (raw, activity, active)
        self.n_frames = 0
        self.dropped = 0              # frames lost between camera and PC (block id gaps)
        self.n_events = 0
        self.n_discarded = 0
        self.fps = 0.0
        self.bg_request = False       # set by the UI on arming

    def run(self):
        cam = self.cam
        cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        last_block = None
        event = None                  # dict while a drop is being recorded
        bg_sum, bg_n = None, 0        # empty-pipe frames being averaged
        t0, n0 = time.time(), 0
        while not self.stop_flag.is_set():
            res = cam.RetrieveResult(1000, pylon.TimeoutHandling_Return)
            if res is None or not res.IsValid():
                continue
            if not res.GrabSucceeded():   # lost frame: shows up as a block id gap
                res.Release()
                continue
            raw = res.GetArray()      # copy, so the buffer goes straight back
            block, ts = res.BlockID, res.TimeStamp
            res.Release()

            if block >= 2**63:            # "no block id" marker: skip the gap check
                block = None
            elif last_block is not None and 1 < block - last_block < 10**6:
                self.dropped += block - last_block - 1
                if event is not None:
                    event["dropped"] += block - last_block - 1
            last_block = block if block is not None else last_block
            self.n_frames += 1
            if time.time() - t0 >= 1.0:
                self.fps = (self.n_frames - n0) / (time.time() - t0)
                t0, n0 = time.time(), self.n_frames

            count, active = self.detector(raw)
            self.latest = (raw, count, active)
            item = (raw, -1 if block is None else block, ts, count, active)

            if self.bg_request and event is None and not active:
                bg_sum = raw.astype(np.float32) if bg_n == 0 else bg_sum + raw
                bg_n += 1
                if bg_n == BG_FRAMES:
                    self.events_q.put({"kind": "background",
                                       "img": np.round(bg_sum / bg_n).astype(np.uint8),
                                       "n": bg_n, "wall_time": dt.datetime.now()})
                    self.bg_request, bg_sum, bg_n = False, None, 0

            if event is None:
                self.ring.append(item)
                if active and self.armed:
                    event = {"frames": list(self.ring), "trigger": len(self.ring) - 1,
                             "label": self.label, "n_active": 1, "quiet": 0, "dropped": 0,
                             "wall_time": dt.datetime.now()}
                    self.ring.clear()
                continue

            event["frames"].append(item)
            if active:
                event["n_active"] += 1
                event["quiet"] = 0
            else:
                event["quiet"] += 1

            if len(event["frames"]) >= self.det["max_frames"]:
                # something is sitting in the view (hand, cable...): not a drop
                self.detector.reset()
                if self.keep_long_events:
                    print(f"! event longer than {self.det['max_frames']} frames: "
                          "sent truncated, background reset")
                    self.n_events += 1
                    event["index"] = self.n_events
                    event["t_done"] = time.perf_counter()
                    event["truncated"] = True
                    self.events_q.put(event)
                else:
                    print(f"! event longer than {self.det['max_frames']} frames: "
                          "discarded, background reset")
                    self.n_discarded += 1
                event = None
            elif event["quiet"] >= self.det["post_frames"]:
                if event["n_active"] >= self.det["min_frames"]:
                    self.n_events += 1
                    event["index"] = self.n_events
                    event["t_done"] = time.perf_counter()   # for latency (demo.py)
                    self.events_q.put(event)
                else:
                    self.n_discarded += 1
                event = None
        cam.StopGrabbing()


CSV_HEADER = ["session", "event", "wall_time", "label", "n_frames", "trigger_idx",
              "n_active", "peak_activity", "dropped_frames", "dir", "background"]


class Writer(threading.Thread):
    """Writes finished events to disk and keeps a thumbnail strip of the last one."""

    def __init__(self, settings, out_dir, session):
        super().__init__(daemon=True)
        self.s = settings
        self.pf = settings["camera"]["pixel_format"]
        self.rot = settings["view"]["rotate"]
        cap = settings["capture"]
        self.mode = cap["save_mode"]
        self.png = [cv2.IMWRITE_PNG_COMPRESSION, int(cap["png_compression"])]
        self.out_dir = out_dir
        self.session = session
        self.q = queue.Queue()
        self.last_strip = None
        self.last_msg = ""
        self.background = ""          # path (relative to out_dir) of the current background
        self.written = []             # (dir, event index) saved this session, for undo
        self.n_undone = 0
        self.csv_path = out_dir / "events.csv"
        new = not self.csv_path.exists()
        self.open_csv()
        if new:
            self.csv.writerow(CSV_HEADER)
            self.csv_f.flush()

    def open_csv(self):
        self.csv_f = open(self.csv_path, "a", newline="")
        self.csv = csv.writer(self.csv_f)

    def run(self):
        while True:
            msg = self.q.get()
            if msg is None:
                break
            kind = msg.get("kind", "event")
            try:
                if kind == "undo":
                    self.undo()
                elif kind == "background":
                    self.write_background(msg)
                else:
                    self.write(msg)
            except Exception as e:     # keep the session alive, report the failure
                print(f"! {kind} failed: {e}")
            self.q.task_done()
        self.csv_f.close()

    def to_disk(self, raw):
        """What a frame looks like on disk for the chosen save mode."""
        return raw if self.mode == "bayer" else rotate(to_bgr(raw, self.pf), self.rot)

    def write_background(self, msg):
        stamp = msg["wall_time"].strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = self.out_dir / "backgrounds" / f"{stamp}.png"
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), self.to_disk(msg["img"]), self.png)
        self.background = str(path.relative_to(self.out_dir))
        print(f"background saved: {self.background} (mean of {msg['n']} frames)")

    def undo(self):
        """Delete the newest event written this session (folder + events.csv row)."""
        if not self.written:
            self.last_msg = "undo: nothing left to undo in this session"
            print(self.last_msg)
            return
        d, index = self.written.pop()
        shutil.rmtree(d, ignore_errors=True)
        self.csv_f.close()
        with open(self.csv_path, newline="") as f:
            rows = list(csv.reader(f))
        keep = [r for r in rows if not (r[:2] == [self.session, str(index)])]
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerows(keep)
        self.open_csv()
        self.n_undone += 1
        self.last_strip = None
        self.last_msg = f"UNDONE event {index} ({d.parent.name})"
        print(self.last_msg)

    def write(self, ev):
        stamp = ev["wall_time"].strftime("%Y%m%d_%H%M%S_%f")[:-3]
        d = self.out_dir / ev["label"] / f"{stamp}_e{ev['index']:05d}"
        d.mkdir(parents=True, exist_ok=True)
        frames = ev["frames"]
        imgs = []
        for i, (raw, *_rest) in enumerate(frames):
            img = self.to_disk(raw)
            cv2.imwrite(str(d / f"f{i:03d}.png"), img, self.png)
            imgs.append(img)
        acts = [f[3] for f in frames]
        meta = {
            "session": self.session, "event": ev["index"], "label": ev["label"],
            "wall_time": ev["wall_time"].isoformat(timespec="milliseconds"),
            "trigger_idx": ev["trigger"], "peak_idx": int(np.argmax(acts)),
            "n_active": ev["n_active"], "dropped_frames": ev["dropped"],
            "save_mode": self.mode,
            "rotate": 0 if self.mode == "bayer" else self.rot,
            "block_ids": [int(f[1]) for f in frames],
            "timestamps_ns": [int(f[2]) for f in frames],
            "activity": acts,
            "active": [bool(f[4]) for f in frames],
            "background": self.background,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        self.csv.writerow([self.session, ev["index"], meta["wall_time"], ev["label"],
                           len(frames), ev["trigger"], ev["n_active"], max(acts),
                           ev["dropped"], str(d.relative_to(self.out_dir)), self.background])
        self.csv_f.flush()
        self.written.append((d, ev["index"]))
        act_idx = [i for i, f in enumerate(frames) if f[4]] or [meta["peak_idx"]]
        self.last_strip = self.make_strip(imgs, (act_idx[0] + act_idx[-1]) // 2)
        self.last_msg = (f"event {ev['index']} [{ev['label']}]: {len(frames)} frames"
                         f"{', %d DROPPED' % ev['dropped'] if ev['dropped'] else ''}")
        print(self.last_msg)

    def make_strip(self, imgs, centre, n=7):
        """n frames around the middle of the drop, side by side, for a quick check."""
        lo = max(0, min(centre - n // 2, len(imgs) - n))
        sel = imgs[lo:lo + n]
        if self.mode == "bayer":
            sel = [rotate(to_bgr(im, self.pf), self.rot) for im in sel]
        th = 140
        tiles = [cv2.resize(im, (max(1, int(im.shape[1] * th / im.shape[0])), th),
                            interpolation=cv2.INTER_AREA) for im in sel]
        strip = np.hstack(tiles)
        if strip.shape[1] > PREVIEW_W:
            strip = cv2.resize(strip, (PREVIEW_W, int(strip.shape[0] * PREVIEW_W / strip.shape[1])),
                               interpolation=cv2.INTER_AREA)
        return strip


def preview(g, w, labels):
    """Live frame + status bar + last event strip, all PREVIEW_W wide."""
    parts = []
    if g.latest is not None:
        raw, count, active = g.latest
        img = rotate(to_bgr(raw, w.pf), w.rot)
        h = max(1, int(img.shape[0] * PREVIEW_W / img.shape[1]))
        if h > 600:   # tall images (rotated strip): limit height instead
            img = cv2.resize(img, (int(img.shape[1] * 600 / img.shape[0]), 600),
                             interpolation=cv2.INTER_AREA)
        else:
            img = cv2.resize(img, (PREVIEW_W, h), interpolation=cv2.INTER_AREA)
        if active:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 3)
        parts.append(img)
    else:
        count = 0

    bar = np.zeros((190, PREVIEW_W, 3), np.uint8)
    armed_txt, armed_col = ("ARMED", (0, 0, 255)) if g.armed else ("disarmed", (160, 160, 160))
    cv2.putText(bar, armed_txt, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, armed_col, 2, cv2.LINE_AA)
    cv2.putText(bar, f"label: {g.label}", (200, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 255), 2, cv2.LINE_AA)
    keys = [f"{k}:{lab}" for k, lab in zip(LABEL_KEYS, labels)]
    put_lines(bar, [
        f"fps {g.fps:.0f}   saved {g.n_events - w.n_undone}   undone {w.n_undone}   "
        f"discarded {g.n_discarded}   "
        f"dropped frames {g.dropped}   activity {count}   write queue {w.q.qsize()}",
        "   ".join(keys[:5]),
        "   ".join(keys[5:]) + "      SPACE arm   U undo   Q quit",
        f"background: {w.background or 'none yet (arm to take one)'}",
        w.last_msg,
    ], org=(10, 62), scale=0.5, color=(255, 255, 255))
    parts.append(bar)
    if w.last_strip is not None:
        parts.append(w.last_strip)

    width = max(p.shape[1] for p in parts)
    canvas = np.zeros((sum(p.shape[0] for p in parts), width, 3), np.uint8)
    y = 0
    for p in parts:
        canvas[y:y + p.shape[0], :p.shape[1]] = p
        y += p.shape[0]
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    ap.add_argument("--out", help="output folder (default: capture.out_dir in the settings)")
    args = ap.parse_args()

    if not Path(args.settings).exists():
        raise SystemExit(f"{args.settings} not found: run cam_config.py and press S first.")
    s = load_settings(args.settings)
    labels = s["capture"]["labels"][:len(LABEL_KEYS)]
    out_dir = Path(args.out) if args.out else (HERE / s["capture"]["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    session = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"settings_{session}.json").write_text(json.dumps(s, indent=2))

    cam = open_camera()
    apply_settings(cam, s)
    # ~1 s of buffers so a stall in Python never loses frames at the camera
    fps = cam.ResultingFrameRate.Value
    cam.MaxNumBuffer.Value = int(min(max(fps, 50), 1000))
    print(f"{cam.DeviceModelName.Value}: {cam.Width.Value}x{cam.Height.Value} "
          f"{cam.PixelFormat.Value}, {fps:.0f} fps, exp {cam.ExposureTime.Value:.0f} us, "
          f"gain {cam.Gain.Value:.1f} dB -> {out_dir}")

    writer = Writer(s, out_dir, session)
    grabber = Grabber(cam, s, writer.q)
    writer.start()
    grabber.start()

    win = "capture"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    try:
        while grabber.is_alive():
            t = time.time()
            cv2.imshow(win, preview(grabber, writer, labels))
            k = cv2.waitKey(max(1, int(1000 / PREVIEW_HZ - (time.time() - t) * 1000))) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                grabber.armed = not grabber.armed
                if grabber.armed:
                    grabber.bg_request = True
                print("ARMED" if grabber.armed else "disarmed")
            elif k == ord("u"):
                writer.q.put({"kind": "undo"})   # queued, so it follows any pending write
            elif k != 255 and chr(k) in LABEL_KEYS[:len(labels)]:
                grabber.label = labels[LABEL_KEYS.index(chr(k))]
                print(f"label -> {grabber.label}")
    finally:
        grabber.stop_flag.set()
        grabber.join(timeout=3)
        cam.Close()
        if writer.q.qsize():
            print(f"writing {writer.q.qsize()} pending event(s)...")
        writer.q.put(None)
        writer.join()
        cv2.destroyAllWindows()
        print(f"done: {grabber.n_events - writer.n_undone} events saved "
              f"({writer.n_undone} undone), {grabber.n_discarded} discarded, "
              f"{grabber.dropped} frames dropped. Log: {writer.csv_path}")


if __name__ == "__main__":
    main()
