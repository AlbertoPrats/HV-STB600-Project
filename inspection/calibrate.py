"""Image-scale calibration (pixels -> millimetres) and reference diameters.

No calibration object is available, so the approved standard-size marbles are
used as calibration objects: their diameters were measured independently with
a caliper (data/reference_measurements.csv, 3 marbles x 3 readings per type).

Method
  1. d_ref per type = mean of the 9 caliper readings (as the brief requires);
     allowed range = 0.90..1.10 x d_ref (inclusive).
  2. For every TRAIN-split drop (data/dataset/splits.csv) the diameter in
     pixels is measured exactly as the demo does it (marble_vision.observe:
     robust circle fit on each whole-object frame, median over the drop).
  3. px/mm per type = median drop diameter (px) / d_ref (mm). A per-type
     scale corrects the type-dependent edge bias of the segmentation (clear
     marbles show a weaker rim and measure ~4 % smaller). The global scale
     (median of the per-type values) is used for foreign objects.
  4. Validation on the VAL and TEST drops (never used for the scale):
     measured mm vs d_ref of the true type -> error statistics, and the share
     of drops that fall inside the +/-10 % tolerance (must be 100 %).

Writes inspection/calibration.json, which demo.py loads.

Usage
    ~/uni/STB600/STB600/bin/python inspection/calibrate.py
"""

import csv
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import marble_vision as mv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOLERANCE = 0.10


def reference_diameters(path):
    readings = defaultdict(list)
    for r in csv.DictReader(open(path)):
        readings[r["item_label"]] += [float(r[k]) for k in ("d1_mm", "d2_mm", "d3_mm")]
    return {label: float(np.mean(v)) for label, v in sorted(readings.items())}, readings


def drop_diameter_px(raw_dir, event_dir, bg_cache):
    """Median fitted diameter (px) over the whole-object frames of one drop."""
    d = raw_dir / event_dir
    meta = json.loads((d / "meta.json").read_text())
    if meta["background"] not in bg_cache:
        bg_cache[meta["background"]] = mv.Background(cv2.imread(str(raw_dir / meta["background"]), -1))
    act = [i for i, a in enumerate(meta["active"]) if a]
    raws = {i: cv2.imread(str(d / f"f{i:03d}.png"), -1) for i in act}
    obs = mv.first_pass(mv.observe(raws, bg_cache[meta["background"]], act))
    return float(np.median([o.diam_px for o in obs])) if obs else None


def main():
    raw_dir = ROOT / "data/raw"
    d_ref, readings = reference_diameters(ROOT / "data/reference_measurements.csv")
    drops = list(csv.DictReader(open(ROOT / "data/dataset/splits.csv")))

    bg_cache = {}
    px = defaultdict(lambda: defaultdict(list))        # split -> label -> [px]
    for n, r in enumerate(drops, 1):
        v = drop_diameter_px(raw_dir, r["dir"], bg_cache)
        if v is not None:
            px[r["split"]][r["label"]].append(v)
        if n % 100 == 0:
            print(f"{n}/{len(drops)} drops measured", flush=True)

    per_type = {l: float(np.median(px["train"][l])) / d_ref[l] for l in d_ref}
    global_scale = float(np.median(list(per_type.values())))

    # validation on drops never used for the scale
    val = {}
    for mode, scale_of in (("per_type", lambda l: per_type[l]), ("global", lambda l: global_scale)):
        errs, inside = [], 0
        worst = {}
        for split in ("val", "test"):
            for l, vals in px[split].items():
                for v in vals:
                    mm = v / scale_of(l)
                    e = 100 * (mm / d_ref[l] - 1)
                    errs.append(e)
                    inside += abs(e) <= 100 * TOLERANCE
                    worst[l] = max(worst.get(l, 0), abs(e))
        errs = np.array(errs)
        val[mode] = {"n_drops": int(len(errs)), "inside_tolerance": int(inside),
                     "mean_err_pct": round(float(errs.mean()), 2),
                     "std_err_pct": round(float(errs.std()), 2),
                     "max_abs_err_pct": round(float(np.abs(errs).max()), 2),
                     "max_abs_err_pct_per_type": {k: round(v, 2) for k, v in sorted(worst.items())}}

    calib = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "method": ("Standard marbles as calibration objects (caliper d_ref). Diameter = robust "
                   "circle fit on the segmented outline (marble_vision), median over the whole-"
                   "object frames of the first passage of a drop. px/mm per type = median train-split drop diameter "
                   "/ d_ref; global px/mm = median of the per-type values (used for foreign "
                   "objects). Validated on val+test drops."),
        "tolerance": TOLERANCE,
        "d_ref_mm": {l: round(v, 3) for l, v in d_ref.items()},
        "allowed_range_mm": {l: [round((1 - TOLERANCE) * v, 3), round((1 + TOLERANCE) * v, 3)]
                             for l, v in d_ref.items()},
        "caliper_readings_mm": {l: v for l, v in readings.items()},
        "px_per_mm": {"global": round(global_scale, 4),
                      "per_type": {l: round(v, 4) for l, v in per_type.items()}},
        "scale_mode": "per_type",
        "train_drops_per_type": {l: len(px["train"][l]) for l in d_ref},
        "train_median_px": {l: round(float(np.median(px["train"][l])), 2) for l in d_ref},
        "validation": val,
    }
    (HERE / "calibration.json").write_text(json.dumps(calib, indent=2))

    print(f"\n{'type':18} {'d_ref mm':>8} {'range mm':>14} {'px/mm':>7}")
    for l in d_ref:
        lo, hi = calib["allowed_range_mm"][l]
        print(f"{l:18} {d_ref[l]:8.2f} {lo:6.2f}-{hi:<7.2f} {per_type[l]:7.3f}")
    print(f"global px/mm {global_scale:.3f}")
    for mode, v in val.items():
        print(f"validation ({mode} scale): {v['inside_tolerance']}/{v['n_drops']} inside +/-10 %, "
              f"error mean {v['mean_err_pct']} %, std {v['std_err_pct']} %, max |err| {v['max_abs_err_pct']} %")
    print(f"wrote {HERE / 'calibration.json'}")


if __name__ == "__main__":
    main()
