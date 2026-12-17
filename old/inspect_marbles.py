"""Real-time free-fall marble inspection: one result per passing object + inspection log.

    PY=~/uni/STB600/STB600/bin/python
    $PY inspect_marbles.py --run stage1                  # live Basler camera, frozen v1 settings
    $PY inspect_marbles.py --replay data/test --run replay_test     # offline: saved drops, no camera
    $PY inspect_marbles.py --replay data/test --shuffle --realtime --show   # replay like a live demo

How it works (one loop, three threads):
  grab loop    every camera frame goes through the same DropDetector as capture.py
               (shrunk colour image vs background inside the ROI). A passage starts at the
               first changed frame (5 frames before it are kept: they are the empty background
               for the measurement) and ends after 5 quiet frames + a 0.6 s wait; an object that
               re-appears within those 0.6 s (bounce) belongs to the SAME passage. So every
               passage gives exactly one trial: no duplicates, and nothing is missed while the
               loop keeps up with the camera (lost frames are counted and shown).
  analysis     worker thread: marble_vision.analyse_drop (segmentation, width, features) and the
               frozen model (train.py: type, diameter in mm, size check, foreign check),
               then one row is appended to the inspection log (CSV, flushed at once).
  writer       saves the raw frames + a crop of every trial (so every result can be reviewed).

Ground truth for the evaluation is NEVER given to the analysis: in live mode the operator
selects it with the keys (it is only written into the log), in replay mode it comes from the
folder name of the replayed drop.

Keys (live window):  1..8 ground truth = type 1..8   9 = oversize   0 = foreign   - = not given
                     b new background (scene empty!)   p pause/resume detection
                     q twice = quit   (the program must not be restarted during the demonstration)
"""
import argparse
import collections
import csv
import datetime
import glob
import json
import os
import queue
import random
import sys
import threading
import time

import cv2
import joblib
import numpy as np

import marble_vision as mv
from capture import BaslerCamera, DropDetector, Writer
from marble_io import draw_text, to_bgr, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "model", "marble_model_v1.joblib")
ROI = [192, 124, 408, 1248]          # detection ROI of the frozen v1 setup (x, y, w, h)
FPS = 104.35                         # camera frame rate of the v1 setup (replay timing)
PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1]
LOG_FIELDS = ["trial_id", "timestamp", "ground_truth", "pred_type", "diameter_mm", "size_min_mm", "size_max_mm",
              "size_result", "foreign_result", "decision", "processing_ms", "best_match", "p_type",
              "width_px", "n_frames", "n_used_frames", "segments", "note", "model_version", "settings_version",
              "images", "source"]
TRUTH_KEYS = {"9": "oversize", "0": "foreign", "-": ""}


# --------------------------------------------------------------------------
# Detection of a passing object (moving!)
# --------------------------------------------------------------------------
class MotionDetector(DropDetector):
    """capture.py's DropDetector plus a motion test.

    A pixel counts as "object" only if it differs from the background AND from the previous
    frame. A falling marble moves about 400 px from one frame to the next, so it always
    passes; a static change of the scene (light switched, shadow, object left lying in view)
    does not move, so it does not trigger a passage, and the background slowly adapts to it.
    Without this test such a change would trigger forever and merge the following drops."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prev = None

    def measure(self, raw):
        s = self.small(raw)
        if self.bg is None:
            self.bg = s.astype(np.float32)
        prev, self.prev = self.prev, s
        x, y, w, h = [v // self.scale for v in self.roi]
        roi = s[y:y + h, x:x + w]
        fg = cv2.absdiff(roi, self.bg[y:y + h, x:x + w].astype(np.uint8)).max(axis=2) > self.thresh
        if prev is not None:
            fg &= cv2.absdiff(roi, prev[y:y + h, x:x + w]).max(axis=2) > self.thresh
        mask = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, self.kernel)
        area = int(cv2.countNonZero(mask))
        bbox = None
        if area >= self.min_area:
            bx, by, bw, bh = cv2.boundingRect(mask)
            k = self.scale
            bbox = [(bx + x) * k, (by + y) * k, bw * k, bh * k]
        return area, bbox, s


# --------------------------------------------------------------------------
# Offline replay: saved drops played back as a camera stream
# --------------------------------------------------------------------------
class ReplayCamera:
    """Plays saved drop folders back frame by frame, like the camera would deliver them.

    Between two drops it sends `gap` empty frames (the drop's own first frame, which is
    empty), longer than the 0.6 s merge window, so each drop is one passage. The ground
    truth of every drop is kept in a separate table (truth_for), never in the frames."""

    def __init__(self, sources, shuffle=False, seed=0, limit=0, realtime=False, gap=90):
        drops = []
        for s in sources:
            s = s.rstrip("/")
            if os.path.isfile(os.path.join(s, "meta.json")):
                drops.append(s)
            else:
                drops += sorted(os.path.dirname(p) for p in glob.glob(os.path.join(s, "drops", "*", "*", "meta.json")))
        if shuffle:
            random.Random(seed).shuffle(drops)
        self.drops = drops[:limit] if limit else drops
        self.model, self.serial, self.pixel_format = "ReplayCamera", "", "BayerRG8"
        self.skipped, self.errors, self.exposure, self.gain = 0, 0, 764.0, 17.0
        self.realtime, self.gap = realtime, gap
        self.n, self.t0 = 0, time.time()
        self.starts = []          # (first frame number, label, drop folder) of every replayed drop
        self.done = False
        self._it = self._frames()

    def _frames(self):
        lead_in = True
        for d in self.drops:
            with open(os.path.join(d, "meta.json")) as fh:
                meta = json.load(fh)
            raws = [cv2.imread(os.path.join(d, f["file"]), cv2.IMREAD_UNCHANGED) for f in meta["frames"]]
            if lead_in:  # empty scene at the start: the program takes its background from it
                lead_in = False
                for _ in range(30):
                    yield raws[0]
            self.starts.append((self.n, meta["label"], os.path.relpath(d, HERE)))
            for r in raws:
                yield r
            for _ in range(self.gap):
                yield raws[0]
        self.done = True

    def truth_for(self, frame_no):
        """Ground truth (label, source folder) of the drop that was playing at frame_no."""
        lab, src = "", ""
        for n0, lb, s in self.starts:
            if n0 <= frame_no:
                lab, src = lb, s
        return lab, src

    def grab(self):
        try:
            raw = next(self._it)
        except StopIteration:
            return None, None
        self.n += 1
        if self.realtime:
            lag = self.n / FPS - (time.time() - self.t0)
            if lag > 0:
                time.sleep(lag)
        return raw, {"frame_id": self.n - 1, "t": (self.n - 1) / FPS}

    def settings(self):
        return {"source": "replay", "drops": len(self.drops)}

    def close(self):
        pass


class LiveCamera(BaslerCamera):
    """The Basler camera with the frozen v1 settings (camera_v1_final.pfs, nothing overridden)."""

    def __init__(self, pfs, serial=None, emulate=False):
        if emulate:  # pylon's software camera emulator: only to test this code path without hardware
            os.environ["PYLON_CAMEMU"] = "1"
            pfs = None
        a = argparse.Namespace(serial=serial, load_pfs=pfs, pixel_format=None if emulate else "BayerRG8", width=None, height=None,
                               offset_x=None, offset_y=None, exposure=None, gain=None, fps=None)
        super().__init__(a)
        s = self.settings()
        print(f"camera {self.model}: {s.get('Width')}x{s.get('Height')}, exposure {self.exposure:.0f} us, "
              f"gain {self.gain:.1f} dB, {s.get('ResultingFrameRate', 0):.1f} fps")
        if abs(self.exposure - 764) > 5 or abs(self.gain - 17) > 0.2 or s.get("Width") != 800 or s.get("Height") != 1440:
            print("  WARNING: the camera is NOT at the frozen v1 settings: the calibration is not valid!")

    def grab(self):
        raw, info = super().grab()
        if info is not None:
            info["t"] = time.time()
        return raw, info


# --------------------------------------------------------------------------
# Analysis + log
# --------------------------------------------------------------------------
class Inspector(threading.Thread):
    """Worker thread: analyses finished passages in order and writes the inspection log."""

    def __init__(self, model, run_dir, save_images, settings_version):
        super().__init__(daemon=True)
        self.model, self.run_dir, self.save_images = model, run_dir, save_images
        self.settings_version = settings_version
        self.q = queue.Queue()
        self.writer = Writer()
        self.fallback_bg = None
        self.results = collections.deque(maxlen=12)  # (trial_id, result, crop) for the display
        self.counts = collections.Counter()
        self.n = 0
        path = os.path.join(run_dir, "inspection_log.csv")
        new = not os.path.exists(path)
        self.n = 0 if new else sum(1 for _ in open(path)) - 1  # continue numbering in an existing run
        self.log_fh = open(path, "a", newline="")
        self.log = csv.DictWriter(self.log_fh, LOG_FIELDS)
        if new:
            self.log.writeheader()
        self.start()

    def submit(self, frames, infos, segments, truth, source, t_end):
        self.q.put((frames, infos, segments, truth, source, t_end))

    def run(self):
        while True:
            job = self.q.get()
            try:
                self.inspect(*job)
            except Exception as e:  # one bad passage must never stop the inspection
                import traceback
                traceback.print_exc()
                print("  ANALYSIS ERROR:", e)
            self.q.task_done()

    def inspect(self, frames, infos, segments, truth, source, t_end):
        t0 = time.perf_counter()
        self.n += 1
        tid = f"{os.path.basename(self.run_dir)}-{self.n:04d}"
        stamp = datetime.datetime.now().isoformat(timespec="milliseconds")
        # --- analysis: ONLY the images (ground truth is not passed in)
        res = mv.analyse_drop(frames, [i["bbox"] for i in infos], [i["area"] == 0 for i in infos],
                              "BayerRG8", fallback_bg=self.fallback_bg)
        r = self.model.predict(res["feats"], res["width_px"], res["height_px"])
        ms = (time.perf_counter() - t0) * 1000
        lb = r["best_match"]
        cal = self.model.dref.get(lb)
        note = "; ".join(x for x in [res["note"], "long passage (stuck object?)" if len(frames) >= 300 else "",
                                     f"{segments} segments merged" if segments > 1 else ""] if x)
        tdir = os.path.join(self.run_dir, "trials", tid)
        row = dict(trial_id=tid, timestamp=stamp, ground_truth=truth, pred_type=r["pred_type"],
                   diameter_mm=f"{r['diameter_mm']:.3f}", size_min_mm=f"{0.9 * cal:.3f}" if cal else "",
                   size_max_mm=f"{1.1 * cal:.3f}" if cal else "", size_result=r["size_result"],
                   foreign_result=r["foreign_result"], decision=r["decision"], processing_ms=f"{ms:.1f}",
                   best_match=lb, p_type=f"{r['p_type']:.3f}", width_px=f"{res['width_px']:.1f}",
                   n_frames=len(frames), n_used_frames=len(res["used"]), segments=segments, note=note,
                   model_version=self.model.version, settings_version=self.settings_version,
                   images=os.path.relpath(tdir, HERE) if self.save_images else (source or ""),
                   source=source or "live")
        self.log.writerow(row)
        self.log_fh.flush()
        os.fsync(self.log_fh.fileno())  # the record is on disk even if the PC crashes
        # --- images: crop always, raw frames in live mode (replay: the source folder is referenced)
        crop = res.get("crop")
        os.makedirs(tdir, exist_ok=True)

        def save(tdir=tdir, frames=frames, infos=infos, crop=crop, row=row):
            if crop is not None:
                cv2.imwrite(os.path.join(tdir, "crop.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if self.save_images:
                for k, f in enumerate(frames):
                    cv2.imwrite(os.path.join(tdir, f"f{k:03d}.png"), f, PNG)
            write_json(os.path.join(tdir, "trial.json"), dict(
                result=row, frames=[{k: v for k, v in i.items()} for i in infos],
                analysis={k: v for k, v in res.items() if k in ("frames", "used", "width_px", "height_px", "note")},
                scores={k: r[k] for k in ("z90", "knn", "unsure", "hw")}))
        self.writer.submit(save)
        self.counts[r["decision"]] += 1
        self.results.appendleft((tid, row, crop))
        gt = f"  [truth {truth}]" if truth else ""
        print(f"{tid}  {r['pred_type']:18s} {r['diameter_mm']:6.2f} mm  {r['size_result']:12s} "
              f"{r['decision']:15s} {ms:5.0f} ms{gt}" + (f"   ({note})" if note else ""), flush=True)

    def close(self):
        self.q.join()
        self.writer.q.join()
        self.log_fh.close()


# --------------------------------------------------------------------------
# Display
# --------------------------------------------------------------------------
COLOURS = {"accept": (0, 200, 0), "reject_size": (0, 140, 255), "reject_foreign": (0, 0, 255)}


def render(raw, det, insp, status, truth):
    img = to_bgr(raw, "BayerRG8")
    x, y, w, h = det.roi
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 200, 0), 2)
    img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)      # 400 x 720
    panel = np.full((img.shape[0], 520, 3), 30, np.uint8)
    draw_text(panel, status + [f"ground truth for the next drop: {truth or '-'}  (keys 1-8, 9, 0, -)"],
              org=(8, 22), scale=0.5, color=(255, 255, 255))
    yy = 90
    for k, (tid, row, crop) in enumerate(list(insp.results)[:5]):
        c = COLOURS.get(row["decision"], (200, 200, 200))
        if crop is not None:
            sz = 120 if k == 0 else 90
            panel[yy:yy + sz, 8:8 + sz] = cv2.resize(crop, (sz, sz))
        else:
            sz = 90 if k else 120
        draw_text(panel, [tid, f"{row['pred_type']}", f"{row['diameter_mm']} mm  {row['size_result']}",
                          f"{row['decision'].upper()}   {row['processing_ms']} ms"],
                  org=(140, yy + 18), scale=0.55 if k == 0 else 0.45, color=c)
        yy += sz + 12
        if yy > panel.shape[0] - 100:
            break
    return np.hstack([img, panel])


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="run name = folder under runs/ (default: date_time)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pfs", default=os.path.join(HERE, "camera_v1_final.pfs"), help="frozen camera settings")
    ap.add_argument("--serial", default=None)
    ap.add_argument("--emulate", action="store_true", help="test with the pylon camera emulator (no real camera)")
    ap.add_argument("--seconds", type=float, default=0, help="stop by itself after N seconds (testing)")
    ap.add_argument("--no-window", action="store_true", help="no display window (testing)")
    ap.add_argument("--replay", nargs="+", default=None, help="session folder(s) or drop folders to play back")
    ap.add_argument("--shuffle", action="store_true", help="replay in random order (types mixed, like a demo)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="replay only the first N drops")
    ap.add_argument("--realtime", action="store_true", help="replay at the camera frame rate")
    ap.add_argument("--show", action="store_true", help="show the window in replay mode")
    ap.add_argument("--no-images", action="store_true", help="live: do not save the raw frames of each trial")
    ap.add_argument("--truth", default="", help="ground truth label to start with (live)")
    ap.add_argument("--pre", type=int, default=5, help="frames kept before the trigger")
    ap.add_argument("--post", type=int, default=5, help="quiet frames that end a passage")
    ap.add_argument("--merge", type=float, default=0.6, help="seconds: a re-trigger within this gap = same passage")
    ap.add_argument("--max-frames", type=int, default=300)
    args = ap.parse_args()

    model = joblib.load(args.model)
    replay = args.replay is not None
    run = args.run or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(HERE, "runs", run)
    os.makedirs(run_dir, exist_ok=True)
    cam = (ReplayCamera(args.replay, args.shuffle, args.seed, args.limit, args.realtime) if replay
           else LiveCamera(args.pfs, args.serial, args.emulate))
    settings_version = (f"{os.path.basename(args.pfs)}; ROI {' '.join(map(str, ROI))}; thresh 25; "
                        f"pre {args.pre} post {args.post} merge {args.merge}s")
    write_json(os.path.join(run_dir, f"run_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"), dict(
        started=datetime.datetime.now().isoformat(timespec="seconds"), mode="replay" if replay else "live",
        model_version=model.version, settings_version=settings_version, camera=cam.settings(),
        args={k: v for k, v in vars(args).items()},
        replay_drops=[os.path.relpath(d, HERE) for d in cam.drops] if replay else None))
    show = ((not replay) or args.show) and not args.no_window
    print(f"run folder: {os.path.relpath(run_dir, HERE)}   model {model.version}   "
          f"{'replay of %d drops' % len(cam.drops) if replay else 'LIVE'}")

    # --- background: the scene must be empty when the program starts
    first = []
    while len(first) < 15:
        raw, info = cam.grab()
        if raw is not None:
            first.append(raw)
    det = MotionDetector(first[0].shape, thresh=25, min_area=15, roi=ROI, bayer=True)
    det.set_background(first)
    insp = Inspector(model, run_dir, save_images=not replay and not args.no_images,
                     settings_version=settings_version)
    insp.fallback_bg = np.median(np.stack(first), axis=0).astype(np.uint8)

    truth = args.truth
    pre = collections.deque(maxlen=args.pre)
    event, quiet, gap_until, segments, ev_start = None, 0, None, 0, 0
    paused, quit_armed = False, 0.0
    t_show, fps_t, t_start = 0.0, collections.deque(maxlen=200), time.time()
    win = "marble inspection"
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 920, 720)

    def finish():
        nonlocal event
        frames = [f for f, _ in event]
        infos = [i for _, i in event]
        if replay:
            gt, src = cam.truth_for(ev_start)
        else:
            gt, src = truth, ""
        insp.submit(frames, infos, segments, gt, src, time.time())
        event = None

    try:
        while True:
            raw, info = cam.grab()
            if args.seconds and time.time() - t_start > args.seconds:
                break
            if raw is None:
                if replay and cam.done:
                    break
                if event is not None and gap_until and time.time() > gap_until:
                    finish()
                continue
            now = info["t"]
            fps_t.append(time.time())
            area, bbox, small = det.measure(raw)
            info.update(area=area, bbox=bbox)
            triggered = area >= det.min_area and not paused
            # ---- passage state machine (the same logic as capture.py)
            if event is None:
                if triggered:
                    event, quiet, gap_until, segments, ev_start = list(pre) + [(raw, info)], 0, None, 1, info["frame_id"]
                else:
                    pre.append((raw, info))
                    det.adapt(small)
            elif gap_until is None:               # inside a passage
                event.append((raw, info))
                quiet = 0 if triggered else quiet + 1
                if len(event) >= args.max_frames:
                    print("  passage longer than max frames: something stuck in view? (press b when empty)")
                    finish()
                elif quiet >= args.post:
                    gap_until = now + args.merge
                    pre.clear()
            else:                                  # passage over: wait in case it comes back (bounce)
                if triggered:
                    event += list(pre) + [(raw, info)]
                    quiet, gap_until, segments = 0, None, segments + 1
                else:
                    pre.append((raw, info))
                    if now > gap_until:
                        finish()
                        pre.clear()

            # ---- display (~20 Hz) and keys
            if not show or time.time() - t_show < 0.05:
                continue
            t_show = time.time()
            fps = (len(fps_t) - 1) / (fps_t[-1] - fps_t[0]) if len(fps_t) > 1 else 0
            c = insp.counts
            status = [f"{model.version}   {'REPLAY' if replay else 'LIVE'}   {fps:.0f} fps   lost {cam.skipped}"
                      f"   {'PAUSED (p)' if paused else ''}",
                      f"trials {insp.n}   accept {c['accept']}   size {c['reject_size']}   "
                      f"foreign {c['reject_foreign']}   queue {insp.q.qsize()}"]
            cv2.imshow(win, render(raw, det, insp, status, truth))
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            ch = chr(key)
            if ch == "q" or key == 27:
                if time.time() - quit_armed < 2:
                    break
                quit_armed = time.time()
                print("  press q again within 2 s to quit")
            elif ch in "12345678" and int(ch) <= len(model.labels):
                truth = model.labels[int(ch) - 1]
            elif ch in TRUTH_KEYS:
                truth = TRUTH_KEYS[ch]
            elif ch == "b" and event is None:
                bgs = [r for r, _ in pre] or [raw]
                det.set_background(bgs)
                insp.fallback_bg = np.median(np.stack(bgs), axis=0).astype(np.uint8)
                print("  new background")
            elif ch == "p":
                paused = not paused
    except KeyboardInterrupt:
        pass
    finally:
        if event is not None:
            finish()
        print("finishing the analysis and the log ...")
        insp.close()
        cam.close()
        cv2.destroyAllWindows()
        print(f"{insp.n} trials, decisions {dict(insp.counts)}, lost frames {cam.skipped}")
        print(f"log: {os.path.relpath(os.path.join(run_dir, 'inspection_log.csv'), HERE)}")
        if replay:
            print(f"replayed drops: {len(cam.drops)}  ->  trials: {insp.n}"
                  f"  ({'OK: one result per drop' if insp.n == len(cam.drops) else 'MISMATCH'})")


if __name__ == "__main__":
    main()
