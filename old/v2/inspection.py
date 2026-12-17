"""v2 real-time marble inspection: one result per object that falls through the pipe.

    PY=~/uni/STB600/STB600/bin/python
    $PY inspection.py --run stage1                       # live Basler camera (frozen lab settings)
    $PY inspection.py --replay ../data/test --run t1     # offline: play saved drops back (read-only)
    $PY inspection.py --replay ../data/test work/synthetic --shuffle --run rehearsal

1. Every frame is shrunk 8x and compared with the empty background inside the ROI. A pixel
   counts as "object" if it differs from the background AND from the previous frame (the
   marble moves ~400 px per frame; a light change or a shadow does not move, so it cannot
   start a passage).
2. Passage = 5 frames before the first object frame ... until 5 frames without object and
   then 0.6 s more without object (a bounce inside 0.6 s is the same passage). So every
   object gives exactly one passage = one trial.
3. A worker thread analyses the passage (vision.py + model.py) and appends one line to
   runs/<run>/log.csv (flushed at once); the images of every trial are saved. A passage in
   which no object is found at all (light flicker) is not a trial: it goes to ignored.txt.

The ground truth is only for the evaluation: in live mode the operator types it (keys),
in replay mode it is the folder name. It is written to the log, never given to the analysis.

Keys: 1-8 ground truth = type 1-8, 9 = oversize, 0 = foreign, - = none
      b = new background (scene empty)    q twice = quit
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
import threading
import time

import cv2
import numpy as np

import model as M
import vision

HERE = os.path.dirname(os.path.abspath(__file__))
PFS = os.path.join(os.path.dirname(HERE), "camera_v1_final.pfs")   # frozen lab-day camera settings
ROI = (192, 124, 408, 1248)        # x, y, w, h: where marbles fall (lab day)
SHRINK = 8                         # trigger works on a 8x smaller image (fast)
TRIG_DIFF, TRIG_PIXELS = 25, 15    # grey-level change and number of small pixels that mean "object"
PRE, POST, MERGE = 5, 5, 0.6       # frames before / quiet frames after / seconds bounce window
FPS = 104.35                       # camera frame rate (used for the replay clock)
FIELDS = ["trial_id", "timestamp", "ground_truth", "pred_type", "diameter_mm", "size_min_mm", "size_max_mm",
          "size_result", "foreign_result", "decision", "processing_ms", "best_match", "distance",
          "n_frames", "n_used", "model_version", "settings_version", "images", "source"]


# ------------------------------------------------------------------ frame sources
class Camera:
    """Basler camera with the frozen settings of the lab day (camera_v1_final.pfs)."""

    def __init__(self):
        from pypylon import pylon
        self.pylon = pylon
        self.cam = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        self.cam.Open()
        pylon.FeaturePersistence.Load(PFS, self.cam.GetNodeMap(), True)
        self.cam.MaxNumBuffer.Value = 100
        self.cam.StartGrabbing(pylon.GrabStrategy_OneByOne)     # every frame, in order
        print(f"camera {self.cam.GetDeviceInfo().GetModelName()}: exposure {self.cam.ExposureTime.Value:.0f} us, "
              f"gain {self.cam.Gain.Value:.1f} dB, {self.cam.Width.Value}x{self.cam.Height.Value}")
        self.lost, self.last_id = 0, None

    def grab(self):
        """-> (raw Bayer frame, time in s) or (None, None)."""
        r = self.cam.RetrieveResult(1000, self.pylon.TimeoutHandling_Return)
        if r is None or not r.IsValid():
            return None, None
        try:
            if not r.GrabSucceeded():
                return None, None
            if self.last_id is not None and r.BlockID > self.last_id + 1:
                self.lost += r.BlockID - self.last_id - 1          # frames lost on the USB link
            self.last_id = r.BlockID
            return r.Array.copy(), time.time()
        finally:
            r.Release()

    def close(self):
        self.cam.StopGrabbing()
        self.cam.Close()


class Replay:
    """Saved drops played back like a camera (read-only). Before each drop it repeats the drop's
    own empty first frame for 1 s (the scene is static before a drop), so each drop is a
    separate passage. The ground truth (folder name) is kept
    in a separate list and only looked up for the log."""

    def __init__(self, folders, shuffle=False, realtime=False):
        self.drops = []
        for f in folders:
            self.drops += sorted(os.path.dirname(p) for p in glob.glob(os.path.join(f, "drops", "*", "*", "meta.json")))
        if shuffle:
            random.Random(0).shuffle(self.drops)
        self.realtime, self.n, self.t0, self.lost = realtime, 0, time.time(), 0
        self.starts = []                       # (frame number, label, source) per drop
        self.it = self.frames()

    def frames(self):
        for k, d in enumerate(self.drops):
            with open(os.path.join(d, "meta.json")) as f:
                meta = json.load(f)
            raws = [cv2.imread(os.path.join(d, fr["file"]), cv2.IMREAD_UNCHANGED) for fr in meta["frames"]]
            for _ in range(105):                       # 1 s of this drop's own empty scene before it
                yield raws[0]
            self.starts.append((self.n, os.path.basename(os.path.dirname(d)), os.path.relpath(d, HERE)))
            yield from raws
        for _ in range(105):                           # and 1 s after the last drop
            yield raws[0]

    def truth(self, frame_no):
        lab = src = ""
        for n, lb, s in self.starts:
            if n <= frame_no:
                lab, src = lb, s
        return lab, src

    def grab(self):
        raw = next(self.it, None)
        if raw is None:
            return None, None
        self.n += 1
        if self.realtime:
            time.sleep(max(0.0, self.n / FPS - (time.time() - self.t0)))
        return raw, self.n / FPS

    def close(self):
        pass


# ------------------------------------------------------------------ analysis + log
class Inspector(threading.Thread):
    def __init__(self, mdl, run_dir, save_raw, settings):
        super().__init__(daemon=True)
        self.mdl, self.run_dir, self.save_raw, self.settings = mdl, run_dir, save_raw, settings
        self.q, self.n, self.last = queue.Queue(), 0, collections.deque(maxlen=4)
        path = os.path.join(run_dir, "log.csv")
        new = not os.path.exists(path)
        if not new:
            with open(path) as f:
                self.n = sum(1 for _ in f) - 1      # continue the numbering of an existing run
        self.fh = open(path, "a", newline="")
        self.log = csv.DictWriter(self.fh, FIELDS)
        if new:
            self.log.writeheader()
        self.start()

    def run(self):
        while True:
            raws, truth, source = self.q.get()
            try:
                self.inspect(raws, truth, source)
            except Exception as e:                  # one bad passage must not stop the program
                print("  analysis error:", repr(e))
            self.q.task_done()

    def inspect(self, raws, truth, source):
        t0 = time.perf_counter()
        frames = [cv2.cvtColor(r, cv2.COLOR_BayerRGGB2BGR) for r in raws]
        res = vision.analyse(frames)                 # images only: no ground truth here
        if not res:      # trigger fired but no object in any frame (light flicker, shadow): not a trial
            with open(os.path.join(self.run_dir, "ignored.txt"), "a") as f:
                f.write(f"{datetime.datetime.now():%H:%M:%S} passage of {len(raws)} frames without object, {source}\n")
            print("  (trigger without object: ignored)")
            return
        self.n += 1
        tid = f"{os.path.basename(self.run_dir)}-{self.n:04d}"
        s = M.summarise(res)
        r = M.decide(self.mdl, s)
        ms = (time.perf_counter() - t0) * 1000
        tdir = os.path.join(self.run_dir, "trials", tid)
        os.makedirs(tdir, exist_ok=True)
        used = [m for m in res if m["complete"] and m["mid"]] or res
        if used:                                     # picture of the measured object with its outline
            m = used[len(used) // 2]
            pic = frames[m["i"]].copy()
            cv2.drawContours(pic, cv2.findContours(m["_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(tdir, "object.jpg"), vision.crop(pic, m, 200))
        if self.save_raw:                            # the whole passage, raw and lossless
            for k, raw in enumerate(raws):
                cv2.imwrite(os.path.join(tdir, f"f{k:03d}.png"), raw)
        row = dict(trial_id=tid, timestamp=datetime.datetime.now().isoformat(timespec="milliseconds"),
                   ground_truth=truth, pred_type=r["pred_type"], diameter_mm=f"{r['diameter_mm']:.2f}",
                   size_min_mm=f"{r['size_min_mm']:.2f}", size_max_mm=f"{r['size_max_mm']:.2f}",
                   size_result=r["size_result"], foreign_result=r["foreign_result"], decision=r["decision"],
                   processing_ms=f"{ms:.0f}", best_match=r["best_match"], distance=f"{r['dist']:.3f}",
                   n_frames=len(raws), n_used=s["n_used"] if s else 0, model_version=self.mdl["version"],
                   settings_version=self.settings, images=os.path.relpath(tdir, HERE), source=source)
        self.log.writerow(row)
        self.fh.flush()
        self.last.appendleft(row)
        print(f"{tid}  {r['pred_type']:18s} {r['diameter_mm']:6.2f} mm  {r['decision']:15s} {ms:4.0f} ms"
              + (f"   [truth {truth}]" if truth else ""), flush=True)

    def close(self):
        self.q.join()
        self.fh.close()


# ------------------------------------------------------------------ main loop
def small(raw):
    x, y, w, h = ROI
    return cv2.resize(raw[y:y + h, x:x + w], (w // SHRINK, h // SHRINK), interpolation=cv2.INTER_AREA).astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--model", default=os.path.join(HERE, "model_v2.json"))
    ap.add_argument("--replay", nargs="+", help="session folders with drops/ to play back instead of the camera")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="replay at the camera frame rate")
    ap.add_argument("--window", action="store_true", help="show the window also in replay mode")
    args = ap.parse_args()

    mdl = M.load(args.model)
    run_dir = os.path.join(HERE, "runs", args.run)
    os.makedirs(run_dir, exist_ok=True)
    src = Replay(args.replay, args.shuffle, args.realtime) if args.replay else Camera()
    settings = f"camera_v1_final.pfs; ROI {ROI}; trigger {TRIG_DIFF}/{TRIG_PIXELS}; threshold {vision.THRESH}"
    with open(os.path.join(run_dir, f"run_{datetime.datetime.now():%H%M%S}.json"), "w") as f:
        json.dump(dict(mode="replay" if args.replay else "live", model=args.model, settings=settings,
                       drops=getattr(src, "drops", None)), f, indent=1)
    insp = Inspector(mdl, run_dir, save_raw=not args.replay, settings=settings)
    show = args.window or not args.replay

    # background: the scene must be empty at the start
    first = []
    while len(first) < 15:
        raw, _ = src.grab()
        if raw is not None:
            first.append(raw)
    bg = np.median(np.stack([small(r) for r in first]), axis=0)
    prev = small(first[-1])
    pre = collections.deque(maxlen=PRE)
    passage, quiet, until, start_no, n = None, 0, None, 0, 0
    truth, quit_t = "", 0.0
    keys = {str(i + 1): lb for i, lb in enumerate(sorted(mdl["types"]))} | {"9": "oversize", "0": "foreign", "-": ""}
    try:
        while True:
            raw, t = src.grab()
            if raw is None:
                if args.replay:
                    break
                continue
            n += 1
            s = small(raw)
            obj = (np.abs(s - bg).max(-1) > TRIG_DIFF) & (np.abs(s - prev).max(-1) > TRIG_DIFF) if s.ndim == 3 else \
                  (np.abs(s - bg) > TRIG_DIFF) & (np.abs(s - prev) > TRIG_DIFF)
            prev = s
            seen = int(obj.sum()) >= TRIG_PIXELS
            if passage is None:
                if seen:                                   # an object starts a passage
                    passage, quiet, until = list(pre) + [raw], 0, None
                    start_no = src.n - 1 if args.replay else n    # replay: frame number in the replay
                else:
                    pre.append(raw)
                    bg = 0.98 * bg + 0.02 * s              # follow slow light changes
            elif until is None:                            # inside a passage
                passage.append(raw)
                quiet = 0 if seen else quiet + 1
                if quiet == POST:                          # object gone: wait MERGE s for a bounce
                    until = t + MERGE
                    pre.clear()
            else:                                          # waiting: frames are kept only if it comes back
                if seen:                                   # bounce = the same passage
                    passage += list(pre) + [raw]
                    quiet, until = 0, None
                else:
                    pre.append(raw)
            if passage is not None and ((until is not None and t > until) or len(passage) > 300):
                # passage over (or something stuck in view): one trial
                gt, source = src.truth(start_no) if args.replay else (truth, "live")
                insp.q.put((passage, gt, source))
                passage = None
                pre.clear()
            if show and n % 4 == 0:                        # ~25 updates per second
                view = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BayerRGGB2BGR), None, fx=0.5, fy=0.5)
                panel = np.full((view.shape[0], 460, 3), 30, np.uint8)
                lines = [f"model {mdl['version']}   trials {insp.n}   lost frames {src.lost}",
                         f"ground truth of next drop: {truth or '-'}"]
                for row in insp.last:
                    lines += ["", f"{row['trial_id']}", f"  {row['pred_type']}  {row['diameter_mm']} mm",
                              f"  {row['decision'].upper()}"]
                for k, line in enumerate(lines):
                    colour = (0, 220, 0) if "ACCEPT" in line else (0, 0, 255) if "REJECT" in line else (230, 230, 230)
                    cv2.putText(panel, line, (10, 30 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
                cv2.imshow("v2 marble inspection", np.hstack([view, panel]))
                key = chr(cv2.waitKey(1) & 0xFF)
                if key in keys:
                    truth = keys[key]
                elif key == "b" and passage is None:
                    bg = s.astype(np.float64)
                elif key == "q":
                    if time.time() - quit_t < 2:
                        break
                    quit_t = time.time()
                    print("press q again to quit")
    except KeyboardInterrupt:
        pass
    finally:
        if passage is not None:
            gt, source = src.truth(start_no) if args.replay else (truth, "live")
            insp.q.put((passage, gt, source))
        insp.close()
        src.close()
        cv2.destroyAllWindows()
        print(f"{insp.n} trials, lost frames {src.lost}, log: {os.path.relpath(os.path.join(run_dir, 'log.csv'), HERE)}")
        if args.replay:
            print(f"replayed {len(src.drops)} drops -> {insp.n} results")


if __name__ == "__main__":
    main()
