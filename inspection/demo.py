"""Free-fall marble inspection: live demonstration and offline replay.

One inspection result per object that falls through the camera's view:
predicted type, measured diameter, size result, foreign-object result and the
final decision (ACCEPT / REJECT_SIZE / REJECT_FOREIGN), written to an
inspection log together with an image of every item.

Modes
    live    (default) grabs from the Basler camera with acquisition/camera_settings.json
    replay  --replay feeds recorded drops from data/raw through the SAME
            pipeline (grabber, detector, inspector) via a fake camera,
            including the bounces and rig-shake events that followed each
            drop, at their real camera timestamps. Used to test that every
            drop gives exactly one result before going to the lab.

Pipeline (threads)
    Grabber (acquisition/capture.py)   every frame -> drop detector -> events
    Inspector (this file)              event -> whole-object frames (marble_vision)
                                       -> bounce / noise suppression -> crops ->
                                       classifier -> diameter (mm) -> decision -> log
    main thread                        display (~25 Hz) and the arm key

Decision rules
    no whole object in any frame          -> ignored (rig shake, noise)
    object starting < BOUNCE_GAP_S after the previous event (any event,
    also shake without an object), or < SLOW_GAP_S after it while not
    falling fast (bounces roll, hop or move up)
                                          -> ignored (bounce of the previous item)
    (checked on all 883 recorded events: 0 errors; real drops fall at
    97-136 px/frame, came >= 0.68 s after the previous event; slow bounces
    came up to 1.22 s after it. Drop items >= 2 s apart in the demo.)
    classifier: far from every known type (CNN check), colour not
    matching the predicted type (colour check) or low confidence
    (cnn.py)                              -> REJECT_FOREIGN
    diameter outside 0.9..1.1 x d_ref of
    the predicted type                    -> REJECT_SIZE
    otherwise                             -> ACCEPT
    (without a classifier: type unknown   -> NO_CLASSIFIER, diameter still measured)

Operator input (live): only arming.
    Space       arm / disarm (arming also takes a fresh empty-pipe background)
    Q Q         end the session after the demo (twice within 3 s), not used during it
The screen shows, for every item: marble type, measured diameter against
the allowed range (d_ref +/- 10 %) with the tolerance verdict, the foreign
score against its threshold, and ACCEPTED / REJECTED.

Ground truth is never given to the classifier or the decision rules. In live
mode ground_truth.csv lists every trial ID with an empty label, to be filled
in from the demo's trial list afterwards, then re-export with --export.
in replay mode it holds the recorded labels.

Output: data/inspection_logs/<live|replay>_<YYYYmmdd_HHMMSS>/
    inspection_log.csv          one row per item (no ground truth)
    ground_truth.csv            trial_id -> ground-truth label
    inspection_log_export.csv   both merged (the deliverable), re-written after every item
    evaluation.txt              error counts per type of error, re-written after every item
    suppressed.csv              ignored events (bounce / noise) with the reason
    operator_notes.csv          (kept for the evaluation format; no keys write it any more)
    session_info.json           settings, calibration, classifier, thresholds
    items/<trial_id>/           evidence.png (+ raw frames in live mode)

Usage
    ~/uni/STB600/STB600/bin/python inspection/demo.py                  # live
    ~/uni/STB600/STB600/bin/python inspection/demo.py --replay --split test
    ~/uni/STB600/STB600/bin/python inspection/demo.py --replay --split all --gui
    ~/uni/STB600/STB600/bin/python inspection/demo.py --export data/inspection_logs/live_<...>
        after a live demo: fill in the gt_label column of ground_truth.csv (t1_... to
        t8_..., challenge, foreign) and re-write inspection_log_export.csv + evaluation.txt
"""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "acquisition"))

import marble_vision as mv                                   # noqa: E402
from cam_config import DEFAULT_SETTINGS, apply_settings, load_settings, open_camera  # noqa: E402
from capture import Grabber                                  # noqa: E402

# --------------------------------------------------------------------------- parameters
BOUNCE_GAP_S = 0.6        # an object starting sooner after the previous event is a bounce
SLOW_GAP_S = 2.0          # ...and up to this long after it, unless it falls fast
FAST_PX_PER_FRAME = 60    # falling = moving right->left at least this fast (free fall ~130)
BG_REFRESH_S = 60         # take a fresh empty-pipe background this often while idle
QUIT_CONFIRM_S = 3.0
PREVIEW_HZ = 25
PANEL_W = 1000

CALIBRATION = HERE / "calibration.json"
LOG_ROOT = ROOT / "data/inspection_logs"
EXTRA_GT = ["challenge", "foreign"]           # ground-truth labels of non-standard items

DECISION_COLOURS = {"ACCEPT": (60, 200, 60), "REJECT_SIZE": (0, 140, 255),
                    "REJECT_FOREIGN": (60, 60, 255), "NO_CLASSIFIER": (200, 200, 200),
                    "ERROR": (255, 0, 255), "MISSED": (255, 0, 255)}

LOG_FIELDS = ["trial_id", "timestamp", "predicted_type", "confidence", "foreign_score",
              "foreign_threshold", "colour_distance", "colour_threshold", "diameter_mm", "nominal_mm", "allowed_min_mm", "allowed_max_mm",
              "diameter_px", "size_result", "foreign_result", "decision",
              "processing_ms", "latency_ms", "n_frames_used", "partial_view",
              "model_version", "settings_version", "image_ref", "note"]


# --------------------------------------------------------------------------- classifier
class NullClassifier:
    """Placeholder when no trained model is used: no type prediction."""
    name = "none"
    version = "none"
    labels = []

    def classify(self, crops):
        return None


def load_classifier(name):
    """'cnn' = inspection/cnn.py model, 'none' = placeholder, 'auto' = cnn if trained."""
    if name == "auto":
        name = "cnn" if (HERE / "models/marble_cnn.keras").exists() else "none"
    if name == "none":
        return NullClassifier()
    import cnn                                 # inspection/cnn.py (trained model)
    return cnn.load()                          # .labels .version .classify(crops) -> dict


# --------------------------------------------------------------------------- decision
def decide(cls, diam_px, calib):
    """Type, size and final decision for one item (no ground truth involved).

    cls: classifier result (type, confidence, ood_score, foreign, reason) or None.
    A foreign object keeps the nearest type in the log (predicted_type) but is
    rejected as foreign whatever its size; its diameter uses the global scale.
    """
    scale = calib["px_per_mm"]
    out = dict(predicted_type="unknown", confidence="", foreign_score="", foreign_threshold="",
               colour_distance="", colour_threshold="",
               foreign_result="n/a", size_result="n/a", nominal_mm="", allowed_min_mm="",
               allowed_max_mm="", diameter_mm=round(diam_px / scale["global"], 2), note="")
    if cls is None:
        out["decision"] = "NO_CLASSIFIER"
        return out
    t = cls["type"]
    lo, hi = calib["allowed_range_mm"][t]
    # foreign_score: CNN detectors' score / own threshold (max of them), foreign above
    # foreign_threshold; colour_distance: colour vs the predicted type, foreign above
    # colour_threshold (cnn.py). Either check failing -> foreign.
    out.update(predicted_type=t, confidence=round(cls["confidence"], 4),
               foreign_score=round(cls["ood_score"], 2),
               foreign_threshold=round(cls.get("foreign_rel_threshold", 1.0), 2),
               colour_distance="" if cls.get("colour_distance") is None else round(cls["colour_distance"], 3),
               colour_threshold="" if cls.get("colour_threshold") is None else round(cls["colour_threshold"], 3),
               nominal_mm=round(calib["d_ref_mm"][t], 2), allowed_min_mm=round(lo, 2),
               allowed_max_mm=round(hi, 2))
    if cls["foreign"]:
        mm = out["diameter_mm"]
        out.update(foreign_result="foreign", decision="REJECT_FOREIGN", note=cls["reason"],
                   size_result="in_tolerance" if lo <= mm <= hi else ("undersize" if mm < lo else "oversize"))
        return out
    px_per_mm = scale["per_type"][t] if calib.get("scale_mode") == "per_type" else scale["global"]
    mm = diam_px / px_per_mm
    size = "in_tolerance" if lo <= mm <= hi else ("undersize" if mm < lo else "oversize")
    out.update(foreign_result="known_type", diameter_mm=round(mm, 2), size_result=size,
               decision="ACCEPT" if size == "in_tolerance" else "REJECT_SIZE")
    return out


def settings_version(cam_settings_path, calib_path, classifier):
    """Short hash of everything that affects a decision."""
    h = hashlib.sha1()
    for p in (cam_settings_path, calib_path):
        h.update(Path(p).read_bytes())
    params = dict(BOUNCE_GAP_S=BOUNCE_GAP_S, SLOW_GAP_S=SLOW_GAP_S,
                  FAST_PX_PER_FRAME=FAST_PX_PER_FRAME,
                  vision={k: getattr(mv, k) for k in (
                      "DIFF_THRESH", "SHIFT_DS", "MIN_SHIFT", "CLOSE_KERNEL", "EDGE_MARGIN",
                      "MIN_OBJ_DIAM_PX", "MIN_SOLIDITY", "CROP_MARGIN", "CROP_OUT")},
                  classifier=classifier.version,
                  classifier_thresholds={k: getattr(classifier, k) for k in (
                      "ood_threshold", "conf_min", "foreign_rel_threshold") if hasattr(classifier, k)},
                  colour_thresholds=(classifier.colour or {}).get("thresholds") if hasattr(classifier, "colour") else None)
    h.update(json.dumps(params, sort_keys=True).encode())
    return h.hexdigest()[:10], params


# --------------------------------------------------------------------------- log
class InspectionLog:
    """CSV logs + evidence images; image writing runs in its own thread."""

    def __init__(self, out_dir, info, save_frames):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / "items").mkdir()
        (self.dir / "session_info.json").write_text(json.dumps(info, indent=2, default=str))
        self.save_frames = save_frames
        self._files = {}
        self._writers = {}
        self._open("inspection_log.csv", LOG_FIELDS)
        self._open("ground_truth.csv", ["trial_id", "gt_label"])
        self._open("suppressed.csv", ["timestamp", "reason", "gap_s", "vx_px_per_frame", "n_obs",
                                      "gt_label", "first_frame_id"])
        self._open("operator_notes.csv", ["timestamp", "note", "trial_id", "gt_label"])
        self.lock = threading.Lock()
        self.img_q = queue.Queue()
        self.img_thread = threading.Thread(target=self._image_worker, daemon=True)
        self.img_thread.start()

    def _open(self, name, fields):
        f = open(self.dir / name, "w", newline="")
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        f.flush()
        self._files[name], self._writers[name] = f, w

    def write(self, name, row):
        with self.lock:
            self._writers[name].writerow(row)
            self._files[name].flush()

    def add_item(self, row, gt_label, raws=None, evidence=None):
        self.write("inspection_log.csv", row)
        self.write("ground_truth.csv", {"trial_id": row["trial_id"], "gt_label": gt_label})
        self.img_q.put((row["trial_id"], raws, evidence))

    def _image_worker(self):
        while True:
            job = self.img_q.get()
            if job is None:
                break
            trial, raws, evidence = job
            try:
                d = self.dir / "items" / trial
                d.mkdir(exist_ok=True)
                if evidence is not None:
                    cv2.imwrite(str(d / "evidence.png"), evidence)
                if raws is not None and self.save_frames:
                    for i, raw in enumerate(raws):
                        cv2.imwrite(str(d / f"f{i:03d}.png"), raw, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            except Exception as e:                       # never stop the demo for an image
                print(f"! could not save images of {trial}: {e}")
            self.img_q.task_done()

    def close(self):
        self.img_q.put(None)
        self.img_thread.join()
        for f in self._files.values():
            f.close()

    # ---- export + evaluation
    def export(self, extra_report=""):
        with self.lock:
            for f in self._files.values():
                f.flush()
        items = list(csv.DictReader(open(self.dir / "inspection_log.csv")))
        gt = {r["trial_id"]: r["gt_label"] for r in csv.DictReader(open(self.dir / "ground_truth.csv"))}
        fields = ["trial_id", "timestamp", "gt_label"] + LOG_FIELDS[2:]
        with open(self.dir / "inspection_log_export.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in items:
                w.writerow({**r, "gt_label": gt.get(r["trial_id"], "")})
        notes = list(csv.DictReader(open(self.dir / "operator_notes.csv")))
        report = evaluate(items, gt, notes) + extra_report
        (self.dir / "evaluation.txt").write_text(report)
        return report


def export_log(log_dir):
    """Re-export a finished session after its ground_truth.csv has been filled in."""
    log_dir = Path(log_dir)
    for name in ("inspection_log.csv", "ground_truth.csv", "operator_notes.csv"):
        if not (log_dir / name).exists():
            raise SystemExit(f"{log_dir / name} not found: give a session folder of data/inspection_logs")
    valid = set(json.loads(CALIBRATION.read_text())["d_ref_mm"]) | set(EXTRA_GT)
    gt = list(csv.DictReader(open(log_dir / "ground_truth.csv")))
    bad = [(r["trial_id"], r["gt_label"]) for r in gt if r["gt_label"].strip() not in valid | {""}]
    empty = [r["trial_id"] for r in gt if not r["gt_label"].strip()]
    if bad:
        raise SystemExit("unknown ground-truth labels (typo?): "
                         + ", ".join(f"{i}={l!r}" for i, l in bad)
                         + "\nvalid labels: " + ", ".join(sorted(valid)))
    log = object.__new__(InspectionLog)           # existing session: no new folder, no writer threads
    log.dir, log.lock, log._files = log_dir, threading.Lock(), {}
    report = log.export()
    print(report)
    if empty:
        print(f"WARNING: {len(empty)} trial(s) still without ground truth: {', '.join(empty)}")
    print(f"written: {log_dir / 'inspection_log_export.csv'}, {log_dir / 'evaluation.txt'}")


def evaluate(items, gt, notes):
    """Error counts, each error type separately (brief: stage 1 + stage 2)."""
    by_gt = collections.defaultdict(list)
    no_gt = []                       # live mode: labels are filled in after the demo
    for r in items:
        label = gt.get(r["trial_id"], "").strip()
        (by_gt[label] if label else no_gt).append(r)
    missed = collections.Counter(n["gt_label"] for n in notes if n["note"] == "MISSED")
    dup = collections.Counter(n["gt_label"] for n in notes if n["note"] == "DUPLICATE")
    lines = [f"Evaluation {dt.datetime.now().isoformat(timespec='seconds')}",
             f"items logged: {len(items)}   with ground truth: {len(items) - len(no_gt)}   "
             f"without (not evaluated): {len(no_gt)}", ""]
    hdr = (f"{'ground truth':18} {'n':>4} {'type_err':>8} {'false_rej_size':>14} "
           f"{'false_rej_foreign':>17} {'false_accept':>12} {'wrong_reason':>12} "
           f"{'missed(op)':>10} {'dup(op)':>7} {'no_clf':>6}")
    lines.append(hdr)
    tot = collections.Counter()
    for label in sorted(by_gt):
        rs = by_gt[label]
        c = collections.Counter()
        for r in rs:
            dec = r["decision"]
            if dec == "MISSED":
                continue
            c["n"] += 1
            if dec == "NO_CLASSIFIER":
                c["no_clf"] += 1
            elif label in EXTRA_GT:                       # challenge / foreign object
                expected = "REJECT_SIZE" if label == "challenge" else "REJECT_FOREIGN"
                if dec == "ACCEPT":
                    c["false_accept"] += 1
                elif dec != expected:
                    c["wrong_reason"] += 1
            else:                                         # standard marble, should be ACCEPT
                if r["predicted_type"] not in ("unknown", label):
                    c["type_err"] += 1
                if dec == "REJECT_SIZE":
                    c["false_rej_size"] += 1
                elif dec == "REJECT_FOREIGN":
                    c["false_rej_foreign"] += 1
        c["missed"], c["dup"] = missed[label], dup[label]
        tot.update(c)
        lines.append(f"{label[:18]:18} {c['n']:4} {c['type_err']:8} {c['false_rej_size']:14} "
                     f"{c['false_rej_foreign']:17} {c['false_accept']:12} {c['wrong_reason']:12} "
                     f"{c['missed']:10} {c['dup']:7} {c['no_clf']:6}")
    lines.append(f"{'TOTAL':18} {tot['n']:4} {tot['type_err']:8} {tot['false_rej_size']:14} "
                 f"{tot['false_rej_foreign']:17} {tot['false_accept']:12} {tot['wrong_reason']:12} "
                 f"{tot['missed']:10} {tot['dup']:7} {tot['no_clf']:6}")
    if no_gt:
        dec = collections.Counter(r["decision"] for r in no_gt)
        typ = collections.Counter(r["predicted_type"] for r in no_gt if r["decision"] == "ACCEPT")
        lines += ["", f"WITHOUT GROUND TRUTH ({len(no_gt)} items, not counted above; fill in "
                      "ground_truth.csv and re-export to evaluate them):",
                  "  decisions: " + ", ".join(f"{k} {v}" for k, v in sorted(dec.items())),
                  "  accepted as: " + ", ".join(f"{k} {v}" for k, v in sorted(typ.items()))]
    lines += ["", "type_err: standard marble given a wrong type; false_rej_*: in-tolerance marble "
              "rejected; false_accept: challenge/foreign item accepted; wrong_reason: rejected "
              "for the wrong reason; missed/dup: operator notes (operator_notes.csv; no keys during the demo, count missed drops from the trial list)."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- inspector
class Inspector(threading.Thread):
    """Turns grabber events into inspection results."""

    def __init__(self, in_q, classifier, calib, log, sv, replay=False):
        super().__init__(daemon=True)
        self.q = in_q
        self.clf = classifier
        self.calib = calib
        self.log = log
        self.sv = sv
        self.replay = replay
        self.bg = None
        self.last_end_ts = None       # camera timestamp (ns) of the previous event's end
        self.n_items = 0
        self.n_suppressed = collections.Counter()
        self.recent = collections.deque(maxlen=8)
        self.last = None              # (row, crops) of the newest item, for the display
        # the display (main thread) reads these while this thread updates them:
        # every update and every read goes through this lock (an unlocked read
        # crashed the first live dry run: "deque mutated during iteration")
        self.ui_lock = threading.Lock()
        self.items = []               # (row, first_frame_id, gt) for replay evaluation
        self.gt_counts = collections.Counter()
        self.bg_time = None
        self.source_of = None         # replay: first frame id -> recorded source folder

    def run(self):
        while True:
            msg = self.q.get()
            try:
                if msg is None:
                    break
                if msg.get("kind") == "background":
                    self.bg = mv.Background(msg["img"])
                    self.bg_time = time.time()
                else:
                    self.inspect(msg)
            except Exception as e:      # one bad event must never stop the demo
                traceback.print_exc()
                if msg and msg.get("kind") != "background":
                    self._record_error(msg, e)
            finally:
                self.q.task_done()

    def snapshot(self):
        """Consistent copy of the display state, safe to use from another thread."""
        with self.ui_lock:
            return dict(recent=list(self.recent), last=self.last, n_items=self.n_items,
                        suppressed=dict(self.n_suppressed), gt_counts=dict(self.gt_counts))

    def _suppress(self, ev, reason, gap=None, dx=None, n_obs=0):
        with self.ui_lock:
            self.n_suppressed[reason] += 1
        self.log.write("suppressed.csv", {
            "timestamp": ev["wall_time"].isoformat(timespec="milliseconds"), "reason": reason,
            "gap_s": "" if gap is None else round(gap, 3), "vx_px_per_frame": "" if dx is None else round(dx, 1),
            "n_obs": n_obs, "gt_label": ev.get("label", ""), "first_frame_id": ev["frames"][0][1]})

    def _record_error(self, ev, err):
        with self.ui_lock:
            self.n_items += 1
        row = {k: "" for k in LOG_FIELDS}
        row.update(trial_id=f"T{self.n_items:04d}", decision="ERROR",
                   timestamp=ev["wall_time"].isoformat(timespec="milliseconds"),
                   model_version=self.clf.version, settings_version=self.sv, note=repr(err)[:200])
        self.log.add_item(row, ev.get("label", ""))
        with self.ui_lock:
            self.recent.appendleft(row)

    def inspect(self, ev):
        t0 = time.perf_counter()
        gt_label = ev.pop("label", "")          # ground truth: only for the log, never used below
        frames = ev["frames"]
        raws = [f[0] for f in frames]
        ts = [f[2] for f in frames]
        active = [i for i, f in enumerate(frames) if f[4]]
        bg = self.bg if self.bg is not None else mv.Background(raws[0])   # first pre-trigger frame

        obs_all = mv.observe(raws, bg, active)
        ev["label"] = gt_label                  # restored for suppressed.csv only
        # time since the end of the previous event of ANY kind: a chain of
        # bounces / landing shake keeps the bounce window open
        gap = (ts[0] - self.last_end_ts) / 1e9 if self.last_end_ts is not None else None
        self.last_end_ts = ts[-1]
        if gap is not None and gap < 0:         # camera clock reset: no previous event
            gap = None
        if not obs_all:
            self._suppress(ev, "no_object", gap)
            return
        vx = mv.passage_speed(obs_all)          # px/frame, negative = falling (right -> left)
        fast = vx is not None and vx <= -FAST_PX_PER_FRAME
        if gap is not None and gap < BOUNCE_GAP_S:
            self._suppress(ev, "bounce_gap", gap, vx, len(obs_all))
            return
        if gap is not None and gap < SLOW_GAP_S and not fast:
            self._suppress(ev, "bounce_slow", gap, vx, len(obs_all))
            return
        passage = mv.first_pass(obs_all)

        crops = [mv.crop_object(o.bgr, o.cx, o.cy, o.diam_px) for o in passage]
        cls = self.clf.classify(crops)
        diam_px = float(np.median([o.diam_px for o in passage]))
        res = decide(cls, diam_px, self.calib)
        proc_ms = (time.perf_counter() - t0) * 1000

        with self.ui_lock:
            self.n_items += 1
            trial = f"T{self.n_items:04d}"
        row = dict(trial_id=trial, timestamp=ev["wall_time"].isoformat(timespec="milliseconds"),
                   diameter_px=round(diam_px, 1), processing_ms=round(proc_ms, 1),
                   latency_ms=round((time.perf_counter() - ev["t_done"]) * 1000, 1)
                   if "t_done" in ev and not self.replay else "",
                   n_frames_used=len(passage),
                   partial_view=int(all(o.blob.cut_top_bottom for o in passage)),
                   model_version=self.clf.version, settings_version=self.sv,
                   image_ref=(f"items/{trial}/ + data/raw/{self.source_of(frames[0][1])}"
                              if self.source_of else f"items/{trial}/"),
                   **res)
        if ev.get("truncated"):
            row["note"] = "; ".join(x for x in ("truncated event", row["note"]) if x)
        evidence = make_evidence(row, crops)
        self.log.add_item(row, gt_label, None if self.replay else raws, evidence)
        if not self.replay:                    # the deliverable is always up to date
            try:
                self.log.export()
            except Exception:
                traceback.print_exc()
        self.items.append((row, frames[0][1], gt_label))
        with self.ui_lock:
            self.gt_counts[gt_label] += 1
            self.recent.appendleft(row)
            self.last = (row, crops)
        print(f"{trial} {res['predicted_type']:18} {res['diameter_mm']:6.2f} mm "
              f"{res['decision']:15} {proc_ms:6.1f} ms", flush=True)


# --------------------------------------------------------------------------- drawing
def make_evidence(row, crops, size=128):
    """Crops of the item side by side + a text line: saved with every item."""
    tiles = [cv2.resize(c, (size, size)) for c in crops[:6]]
    strip = np.hstack(tiles) if tiles else np.zeros((size, size, 3), np.uint8)
    bar = np.full((52, max(strip.shape[1], 1000), 3), 25, np.uint8)
    col = DECISION_COLOURS.get(row["decision"], (255, 255, 255))
    cv2.putText(bar, f"{row['trial_id']}  {row['predicted_type']}  conf {row['confidence']}  "
                f"{row['diameter_mm']} mm (allowed {row['allowed_min_mm']}-{row['allowed_max_mm']})  "
                f"{row['size_result']}  CNN {row['foreign_score']}/{row['foreign_threshold']}  "
                f"colour {row['colour_distance']}/{row['colour_threshold']}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(bar, row["decision"], (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    out = np.zeros((size + bar.shape[0], bar.shape[1], 3), np.uint8)
    out[:size, :strip.shape[1]] = strip
    out[size:] = bar
    return out


def text(img, s, org, scale=0.55, col=(235, 235, 235), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def nice_type(label):
    """'t3_blue_speckled' -> 'T3  Blue speckled'."""
    if not label or label == "unknown":
        return "unknown"
    num, _, name = label.partition("_")
    return f"{num.upper()}  {name.replace('_', ' ').capitalize()}"


GREEN, ORANGE, RED, GREY, WHITE = (60, 200, 60), (0, 150, 255), (60, 60, 255), (160, 160, 160), (235, 235, 235)


def verdict(row):
    """Texts + colours of one result for the screen."""
    dec = row["decision"]
    foreign = row["foreign_result"] == "foreign"
    v = {}
    v["type"] = (f"FOREIGN OBJECT  (nearest: {nice_type(row['predicted_type'])})" if foreign
                 else nice_type(row["predicted_type"]))
    v["conf"] = f"confidence {100 * float(row['confidence']):.1f} %" if row["confidence"] != "" else ""
    if row["allowed_min_mm"] != "":
        v["range"] = (("nearest type " if foreign else "") +
                      f"allowed {row['allowed_min_mm']:.2f} - {row['allowed_max_mm']:.2f} mm  "
                      f"({row['nominal_mm']:.2f} mm +/- 10 %)")
    else:
        v["range"] = "allowed range: n/a (no type)"
    size = row["size_result"]
    if foreign:
        v["tol"] = ("not judged: foreign object", GREY)
    elif size == "in_tolerance":
        v["tol"] = ("WITHIN TOLERANCE", GREEN)
    elif size in ("oversize", "undersize"):
        v["tol"] = (f"OUT OF TOLERANCE ({size})", ORANGE)
    else:
        v["tol"] = ("tolerance: n/a", GREY)
    if row["foreign_score"] != "":
        fs, ft = float(row["foreign_score"]), float(row["foreign_threshold"])
        bad = fs > ft
        v["foreign"] = (f"CNN check:     score {fs:.2f}   threshold {ft:.2f}  -> "
                        + ("FOREIGN" if bad else "known marble type"), RED if bad else GREEN)
    else:
        v["foreign"] = ("CNN check: n/a (no classifier)", GREY)
    if row.get("colour_distance", "") != "":
        cd, ct = float(row["colour_distance"]), float(row["colour_threshold"])
        bad = cd > ct
        v["colour"] = (f"colour check: distance {cd:.2f}   threshold {ct:.2f}  -> "
                       + ("colour does NOT match the type" if bad else "colour matches"), RED if bad else GREEN)
    else:
        v["colour"] = ("colour check: n/a", GREY)
    v["decision"] = {"ACCEPT": ("ACCEPTED", GREEN),
                     "REJECT_SIZE": ("REJECTED - out of tolerance", ORANGE),
                     "REJECT_FOREIGN": ("REJECTED - foreign object", RED),
                     "NO_CLASSIFIER": ("NO DECISION (no classifier)", GREY),
                     "ERROR": ("ERROR - see log", (255, 0, 255))}.get(dec, (dec, WHITE))
    return v


def render(grabber, insp, status_msg, camera_ok=True):
    """The demo screen: live view, status, last result (large), recent results."""
    parts = []
    if grabber.latest is not None:
        raw, count, active = grabber.latest
        img = mv.to_bgr(raw)
        img = cv2.resize(img, (PANEL_W, int(img.shape[0] * PANEL_W / img.shape[1])),
                         interpolation=cv2.INTER_AREA)
        if active:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 3)
        parts.append(img)

    snap = insp.snapshot()
    top = np.full((44, PANEL_W, 3), 30, np.uint8)
    if grabber.armed:
        text(top, "ARMED", (10, 30), 0.9, RED, 2)
    else:
        text(top, "DISARMED - press SPACE with the pipe empty", (10, 30), 0.8, GREY, 2)
    sup = sum(snap["suppressed"].values())
    text(top, f"items {snap['n_items']}   ignored (bounce/shake) {sup}   fps {grabber.fps:.0f}   "
              f"lost frames {grabber.dropped}", (560, 28), 0.45, (200, 200, 200))
    if not camera_ok:
        text(top, "CAMERA STOPPED", (560, 28), 0.6, RED, 2)
    parts.append(top)

    res = np.full((258, PANEL_W, 3), 15, np.uint8)
    if snap["last"] is not None:
        row, crops = snap["last"]
        v = verdict(row)
        x = 10
        for c in crops[:2]:                       # two views of the item
            res[12:212, x:x + 200] = cv2.resize(c, (200, 200))
            x += 206
        x0 = 440
        text(res, f"{row['trial_id']}   {row['timestamp'][11:19]}", (x0, 24), 0.5, GREY)
        text(res, v["type"], (x0, 58), 0.85 if len(v["type"]) < 30 else 0.6, WHITE, 2)
        text(res, v["conf"], (x0 + 360, 24), 0.5, GREY)
        text(res, f"diameter {float(row['diameter_mm']):.2f} mm", (x0, 92), 0.7, WHITE, 2)
        text(res, v["range"], (x0, 116), 0.5, (200, 200, 200))
        text(res, v["tol"][0], (x0, 146), 0.7, v["tol"][1], 2)
        text(res, v["foreign"][0], (x0, 172), 0.5, v["foreign"][1])
        text(res, v["colour"][0], (x0, 194), 0.5, v["colour"][1])
        text(res, v["decision"][0], (x0, 242), 1.1 if len(v["decision"][0]) < 20 else 0.9,
             v["decision"][1], 3)
    else:
        text(res, "waiting for the first item...", (20, 120), 0.8, GREY, 2)
    parts.append(res)

    tab = np.full((28 + 22 * 8, PANEL_W, 3), 30, np.uint8)
    cols = [("trial", 10), ("time", 68), ("type", 140), ("diameter", 310), ("allowed range", 392),
            ("tolerance", 505), ("CNN/thr", 605), ("colour/thr", 690), ("decision", 790)]
    for name, x in cols:
        text(tab, name, (x, 20), 0.45, GREY)
    for i, r in enumerate(snap["recent"]):
        v = verdict(r)
        foreign = r["foreign_result"] == "foreign"
        cells = [r["trial_id"], r["timestamp"][11:19],
                 "FOREIGN" if foreign else nice_type(r["predicted_type"]),
                 f"{float(r['diameter_mm']):.2f} mm" if r["diameter_mm"] != "" else "-",
                 f"{r['allowed_min_mm']:.2f} - {r['allowed_max_mm']:.2f}"
                 if r["allowed_min_mm"] != "" and not foreign else "-",
                 "-" if foreign else {"in_tolerance": "within", "oversize": "OUT (over)",
                                      "undersize": "OUT (under)"}.get(r["size_result"], "-"),
                 f"{float(r['foreign_score']):.2f} / {float(r['foreign_threshold']):.2f}"
                 if r["foreign_score"] != "" else "n/a",
                 f"{float(r['colour_distance']):.2f} / {float(r['colour_threshold']):.2f}"
                 if r.get("colour_distance", "") != "" else "n/a",
                 v["decision"][0]]
        for (name, x), cell in zip(cols, cells):
            text(tab, cell, (x, 44 + 22 * i), 0.45, v["decision"][1])
    parts.append(tab)

    foot = np.full((30, PANEL_W, 3), 30, np.uint8)
    text(foot, status_msg or "SPACE arm / disarm", (10, 20), 0.5, (0, 220, 255) if status_msg else GREY)
    parts.append(foot)
    return np.vstack(parts)


# --------------------------------------------------------------------------- replay camera
class _Result:
    """Mimics a pylon grab result (only what the Grabber uses)."""

    def __init__(self, arr=None, block=0, ts=0):
        self._arr, self.BlockID, self.TimeStamp = arr, block, ts

    def IsValid(self):
        return self._arr is not None

    def GrabSucceeded(self):
        return True

    def GetArray(self):
        return self._arr

    def Release(self):
        pass


class ReplayCamera:
    """Fake camera that streams recorded drops (+ their bounce/shake events).

    Each drop is preceded by empty frames (its own pre-trigger frame repeated)
    so the detector sees a normal idle -> drop -> idle sequence. Camera
    timestamps are the recorded ones, so the bounce timing is real. The
    background of the drop's session is handed to the inspector, exactly as
    arming does in live mode.
    """

    N_IDLE = 20

    def __init__(self, raw_dir, groups, inspector_q, frame_period_ns, realtime=False):
        self.raw = raw_dir
        self.groups = groups
        self.q = inspector_q
        self.period = frame_period_ns
        self.realtime = realtime
        self.grabber = None
        self.finished = False
        self.block_group = {}         # first block id of each emitted frame range -> group index
        self._gen = self._stream()

    def StartGrabbing(self, *a):
        pass

    def StopGrabbing(self):
        pass

    def RetrieveResult(self, *a):
        try:
            return next(self._gen)
        except StopIteration:
            self.finished = True
            time.sleep(0.01)
            return _Result()

    def _frames_of(self, ev_dir):
        meta = json.loads((self.raw / ev_dir / "meta.json").read_text())
        n = len(meta["active"])
        return meta, [self.raw / ev_dir / f"f{i:03d}.png" for i in range(n)]

    def _stream(self):
        block = 0
        current_bg = None
        t_wall = time.perf_counter()
        for gi, g in enumerate(self.groups):
            meta, files = self._frames_of(g["drop"]["dir"])
            if meta["background"] != current_bg:          # new session/background
                current_bg = meta["background"]
                self.q.put({"kind": "background", "img": cv2.imread(str(self.raw / current_bg), -1)})
            # Replay jumps over the (seconds to minutes of) idle time between two
            # recorded drops, during which the live detector keeps adapting its
            # background. Without this reset the small scene drift over that time
            # makes the idle frames look "active" and merges them with the drop.
            self.grabber.detector.reset()
            self.grabber.label = g["gt"]
            idle = cv2.imread(str(files[0]), -1)
            ts0 = meta["timestamps_ns"][0]
            for k in range(self.N_IDLE, 0, -1):
                block += 1
                yield _Result(idle, block, ts0 - k * self.period)
            for ev_i, ev in enumerate([g["drop"]] + g["attached"]):
                meta, files = self._frames_of(ev["dir"])
                if ev_i > 0:                                  # idle frames up to the attached event
                    gap = (meta["timestamps_ns"][0] - last_ts) / self.period - 1
                    idle2 = cv2.imread(str(files[0]), -1)
                    for k in range(int(min(max(gap, 0), self.N_IDLE)), 0, -1):
                        block += 1
                        yield _Result(idle2, block, meta["timestamps_ns"][0] - k * self.period)
                for f, t in zip(files, meta["timestamps_ns"]):
                    block += 1
                    self.block_group[block] = gi
                    if self.realtime:
                        time.sleep(max(0, self.period / 1e9 - (time.perf_counter() - t_wall)))
                        t_wall = time.perf_counter()
                    yield _Result(cv2.imread(str(f), -1), block, t)
                last_ts = meta["timestamps_ns"][-1]
            for k in range(1, self.N_IDLE + 1):               # let the last event finish
                block += 1
                yield _Result(idle, block, last_ts + k * self.period)


def replay_groups(raw_dir, split, sessions=None):
    """Drops to replay, each with the bounce/no-object events that followed it."""
    flags = list(csv.DictReader(open(raw_dir / "flags.csv")))
    splits = {}
    sp_path = ROOT / "data/dataset/splits.csv"
    if sp_path.exists():
        splits = {(r["session"], r["event"]): r["split"] for r in csv.DictReader(open(sp_path))}
    groups, current = [], None
    for f in sorted(flags, key=lambda r: (r["session"], int(r["event"]))):
        if sessions and f["session"] not in sessions:
            continue
        if f["category"] in ("clean", "shake_tail"):          # a physical drop
            current = {"drop": f, "attached": [], "gt": f["label"],
                       "split": splits.get((f["session"], f["event"]), "unsplit")}
            groups.append(current)
        elif current is not None and current["drop"]["session"] == f["session"]:
            current["attached"].append(f)                      # its bounce / shake events
    if split != "all":
        groups = [g for g in groups if g["split"] == split]
    return groups


def replay_report(insp, cam, groups):
    """Missed / duplicate / per-group check of a replay run."""
    per_group = collections.defaultdict(list)
    for row, first_id, gt in insp.items:
        # frames of an event start before the group's first recorded frame (idle frames),
        # so map by the nearest recorded block id at or after the event's first frame
        gi = None
        for b in range(first_id, first_id + 200):
            if b in cam.block_group:
                gi = cam.block_group[b]
                break
        per_group[gi].append(row)
    missed = [i for i in range(len(groups)) if not per_group.get(i)]
    dups = {i: len(v) for i, v in per_group.items() if i is not None and len(v) > 1}
    lines = ["", "REPLAY CHECK",
             f"drops replayed: {len(groups)}  (attached bounce/noise events: "
             f"{sum(len(g['attached']) for g in groups)})",
             f"results: {len(insp.items)}   missed drops: {len(missed)}   "
             f"drops with duplicates: {len(dups)}   unmapped results: {len(per_group.get(None, []))}",
             f"ignored events: {dict(insp.n_suppressed)}"]
    for i in missed[:20]:
        g = groups[i]
        lines.append(f"  MISSED  {g['drop']['session']} e{g['drop']['event']} {g['gt']}")
    for i, n in list(dups.items())[:20]:
        g = groups[i]
        lines.append(f"  DUPLICATE x{n}  {g['drop']['session']} e{g['drop']['event']} {g['gt']}")
    # diameter vs d_ref of the TRUE type (evaluation only), global and per-type scale
    calib = insp.calib
    errs = collections.defaultdict(list)
    for row, _, gt in insp.items:
        if gt in calib["d_ref_mm"] and row["diameter_px"] != "":
            px = float(row["diameter_px"])
            errs["global"].append(100 * (px / calib["px_per_mm"]["global"] / calib["d_ref_mm"][gt] - 1))
            errs["per_type"].append(100 * (px / calib["px_per_mm"]["per_type"][gt] / calib["d_ref_mm"][gt] - 1))
    for k, v in errs.items():
        v = np.array(v)
        lines.append(f"diameter error vs d_ref of the true type ({k} scale): mean {v.mean():+.2f} %, "
                     f"std {v.std():.2f} %, max |err| {np.abs(v).max():.2f} %, "
                     f"inside ±10 %: {(np.abs(v) <= 10).sum()}/{len(v)}")
    ms = [float(r["processing_ms"]) for r, _, _ in insp.items if r["processing_ms"] != ""]
    if ms:
        lines.append(f"processing time per item: median {np.median(ms):.0f} ms, max {max(ms):.0f} ms")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    ap.add_argument("--classifier", default="auto",
                    help="'cnn', 'none' (placeholder) or 'auto' (cnn if a model is trained)")
    ap.add_argument("--replay", action="store_true", help="replay recorded drops instead of the camera")
    ap.add_argument("--split", default="test", help="replay: train / val / test / unsplit / all")
    ap.add_argument("--sessions", nargs="*", help="replay: only these capture sessions")
    ap.add_argument("--limit", type=int, help="replay: only the first N drops")
    ap.add_argument("--realtime", action="store_true", help="replay at the camera frame rate")
    ap.add_argument("--gui", action="store_true", help="replay: show the demo window")
    ap.add_argument("--export", metavar="LOG_DIR",
                    help="re-export a finished session after filling in its ground_truth.csv (no camera)")
    args = ap.parse_args()
    if args.export:
        export_log(args.export)
        return

    if not CALIBRATION.exists():
        raise SystemExit("inspection/calibration.json missing: run inspection/calibrate.py first")
    s = load_settings(args.settings)
    calib = json.loads(CALIBRATION.read_text())
    clf = load_classifier(args.classifier)
    sv, params = settings_version(args.settings, CALIBRATION, clf)
    types = list(calib["d_ref_mm"])
    mode = "replay" if args.replay else "live"
    out_dir = LOG_ROOT / f"{mode}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    info = dict(mode=mode, started=dt.datetime.now().isoformat(timespec="seconds"),
                settings_version=sv, decision_params=params, classifier=clf.name,
                model_version=clf.version, camera_settings=s, calibration=calib,
                replay=dict(split=args.split, sessions=args.sessions, limit=args.limit) if args.replay else None)
    log = InspectionLog(out_dir, info, save_frames=not args.replay)
    q = queue.Queue()
    insp = Inspector(q, clf, calib, log, sv, replay=args.replay)

    if args.replay:
        raw_dir = ROOT / "data/raw"
        groups = replay_groups(raw_dir, args.split, args.sessions)[:args.limit]
        period = int(1e9 / s.get("info", {}).get("resulting_fps", 310))
        cam = ReplayCamera(raw_dir, groups, q, period, args.realtime)
        insp.source_of = lambda fid: next((groups[cam.block_group[b]]["drop"]["dir"]
                                           for b in range(fid, fid + 200) if b in cam.block_group), "?")
        print(f"replaying {len(groups)} drops ({args.split}) -> {out_dir}")
    else:
        cam = open_camera()
        apply_settings(cam, s)
        cam.MaxNumBuffer.Value = int(min(max(cam.ResultingFrameRate.Value, 50), 1000))
        print(f"{cam.DeviceModelName.Value}: {cam.Width.Value}x{cam.Height.Value} "
              f"{cam.ResultingFrameRate.Value:.0f} fps, settings {sv}, model {clf.version} -> {out_dir}")

    grabber = Grabber(cam, s, q, keep_long_events=True)
    grabber.label = ""                         # live: no ground truth input (filled in afterwards)
    if args.replay:
        cam.grabber = grabber
        grabber.armed = True
    insp.start()
    grabber.start()

    show = args.gui or not args.replay
    win = "marble inspection"
    if show:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    status, quit_t, last_bg_req = "", 0.0, 0.0
    try:
        while True:
            if args.replay and cam.finished:
                break
            if show:
                t = time.time()
                try:
                    if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # closed by mistake
                        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
                except cv2.error:
                    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
                try:
                    cv2.imshow(win, render(grabber, insp, status, grabber.is_alive()))
                except Exception:              # a display problem must never stop the demo
                    traceback.print_exc()
                k = cv2.waitKey(max(1, int(1000 / PREVIEW_HZ - (time.time() - t) * 1000))) & 0xFF
            else:
                time.sleep(0.05)
                k = 255
            if k == 255:
                pass
            elif k in (ord("q"), ord("Q"), 27):
                if time.time() - quit_t < QUIT_CONFIRM_S:
                    break
                quit_t = time.time()
                status = "Press Q again within 3 s to END the session (the demo cannot be restarted)"
            elif k == ord(" "):
                grabber.armed = not grabber.armed
                if grabber.armed:
                    grabber.bg_request = True
                    last_bg_req = time.time()
                status = "armed: background taken" if grabber.armed else "disarmed"
            # fresh background now and then while armed and idle (slow light drift)
            if (not args.replay and grabber.armed and time.time() - last_bg_req > BG_REFRESH_S
                    and grabber.latest is not None and not grabber.latest[2]):
                grabber.bg_request = True
                last_bg_req = time.time()
    finally:
        if args.replay:
            q.join()                           # all events inspected
        grabber.stop_flag.set()
        grabber.join(timeout=3)
        if not args.replay:
            cam.Close()
        q.join()
        q.put(None)
        insp.join()
        extra = replay_report(insp, cam, groups) if args.replay else ""
        report = log.export(extra)
        log.close()
        if show:
            cv2.destroyAllWindows()
        print("\n" + report)
        print(f"log: {out_dir}")


if __name__ == "__main__":
    main()
