"""Build the marble-classification dataset (v2) with the inspection pipeline's crops.

The crops are made exactly like demo.py makes them at inspection time
(inspection/marble_vision.py): colour + shake-compensated segmentation, robust
circle fit, then a SCALE-NORMALISED square crop (1.25 x the fitted diameter,
resized to 224 x 224). The CNN therefore never sees the absolute size of an
object: type comes from the CNN, size from the measured diameter.

Input (read only): data/raw/  (flags.csv, per-event Bayer PNG frames + meta.json,
                               empty-pipe backgrounds)
                   data/dataset/splits_v1.csv  (v1 split, reused; copy of the old data/dataset_v1/splits.csv)
Output:            data/dataset/
    {train,val,test}/<label>/<session>_e<NNNNN>_f<NNN>.png   224x224 BGR crop
    manifest.csv       one row per crop (split, label, source frame, circle fit)
    splits.csv         one row per drop -> split (same columns as v1)
    dataset_info.json  parameters + counts

Rules
  * Drops = events flagged clean or shake_tail with >= 1 whole-object frame.
  * Crops = every frame of the drop's FIRST passage (consecutive object frames),
    also frames cut by the top/bottom edge of the ROI (they occur in the demo
    too). Column `demo_frame` marks the frames demo.py itself would use
    (marble_vision.first_pass: uncut frames preferred).
  * Split by DROP (never by frame: the frames of one drop are near-duplicates).
    Drops already in the v1 split keep their split, so the test drops stay
    unseen; drops new in v2 (found by the better segmentation) are assigned
    70/15/15 per label with a fixed seed.

Usage
    ~/uni/STB600/STB600/bin/python dataset_tools/build_dataset.py [--force] [--workers N]
"""

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inspection"))
import marble_vision as mv  # noqa: E402

RAW = ROOT / "data/raw"
OUT = ROOT / "data/dataset"
V1_SPLITS = ROOT / "data/dataset/splits_v1.csv"    # v1 split (copy of the deleted data/dataset_v1/splits.csv)
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
DROP_CATEGORIES = ("clean", "shake_tail")

_bg_cache = {}


def first_run(obs, max_gap=2):
    """Observations of the first passage (consecutive frames, gaps <= max_gap)."""
    run = obs[:1]
    for o in obs[1:]:
        if o.index - run[-1].index > max_gap:
            break
        run.append(o)
    return run


def process_drop(flag):
    """Worker: crops of one drop -> list of (frame, crop, cx, cy, diam, cut, demo)."""
    cv2.setNumThreads(1)
    d = RAW / flag["dir"]
    meta = json.loads((d / "meta.json").read_text())
    if meta["background"] not in _bg_cache:
        _bg_cache[meta["background"]] = mv.Background(cv2.imread(str(RAW / meta["background"]), -1))
    active = [i for i, a in enumerate(meta["active"]) if a]
    raws = {i: cv2.imread(str(d / f"f{i:03d}.png"), -1) for i in active}
    obs = mv.observe(raws, _bg_cache[meta["background"]], active)
    run = first_run(obs)
    demo_idx = {o.index for o in mv.first_pass(obs)}
    return flag, [(o.index, mv.crop_object(o.bgr, o.cx, o.cy, o.diam_px), o.cx, o.cy, o.diam_px,
                   o.blob.cut_top_bottom, o.index in demo_idx) for o in run]


def assign_splits(drops):
    """v1 split for known drops, seeded 70/15/15 per label for the new ones."""
    v1 = {}
    if V1_SPLITS.exists():
        v1 = {(r["session"], r["event"]): r["split"] for r in csv.DictReader(open(V1_SPLITS))}
    split = {}
    new = defaultdict(list)
    label_of = {(f["session"], f["event"]): f["label"] for f in drops}
    for f in drops:
        key = (f["session"], f["event"])
        if key in v1:
            split[key] = v1[key]
        else:
            new[f["label"]].append(key)
    rng = random.Random(SEED)
    for label, keys in sorted(new.items()):
        # put each new drop where the label is furthest below its target share
        have = Counter(s for k, s in split.items() if label_of[k] == label)
        rng.shuffle(keys)
        for key in keys:
            total = sum(have.values()) + 1
            s = max(FRACTIONS, key=lambda n: FRACTIONS[n] * total - have[n])
            split[key] = s
            have[s] += 1
    return split, len(v1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite data/dataset")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if OUT.exists():
        if not args.force:
            raise SystemExit(f"{OUT} exists: use --force to rebuild")
        shutil.rmtree(OUT)

    flags = [f for f in csv.DictReader(open(RAW / "flags.csv")) if f["category"] in DROP_CATEGORIES]
    flags.sort(key=lambda f: (f["session"], int(f["event"])))
    print(f"{len(flags)} candidate drops, segmenting with {args.workers} workers...")
    with Pool(args.workers) as pool:
        results = pool.map(process_drop, flags, chunksize=4)
    drops = [(f, crops) for f, crops in results if crops]
    skipped = [f for f, crops in results if not crops]
    split, n_v1 = assign_splits([f for f, _ in drops])

    manifest, split_rows = [], []
    for f, crops in drops:
        s = split[(f["session"], f["event"])]
        sub = OUT / s / f["label"]
        sub.mkdir(parents=True, exist_ok=True)
        for idx, crop, cx, cy, diam, cut, demo in crops:
            name = f"{f['session']}_e{int(f['event']):05d}_f{idx:03d}.png"
            cv2.imwrite(str(sub / name), crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            manifest.append(dict(split=s, label=f["label"], file=f"{s}/{f['label']}/{name}",
                                 session=f["session"], event=f["event"], frame=idx,
                                 category=f["category"], src=f"{f['dir']}/f{idx:03d}.png",
                                 cx=round(cx, 1), cy=round(cy, 1), diam_px=round(diam, 1),
                                 cut_top_bottom=int(cut), demo_frame=int(demo)))
        split_rows.append(dict(session=f["session"], event=f["event"], label=f["label"],
                               category=f["category"], split=s, n_full=len(crops), dir=f["dir"]))

    for name, rows in (("manifest.csv", manifest), ("splits.csv", split_rows)):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    labels = sorted({f["label"] for f, _ in drops})
    drops_n = {s: dict(Counter(r["label"] for r in split_rows if r["split"] == s)) for s in FRACTIONS}
    crops_n = {s: dict(Counter(r["label"] for r in manifest if r["split"] == s)) for s in FRACTIONS}
    info = dict(version=2, source=str(RAW), crop=mv.CROP_OUT, crop_margin=mv.CROP_MARGIN,
                crop_method="marble_vision.crop_object (scale-normalised, replicate border)",
                seed=SEED, split_fractions=FRACTIONS, split_unit="drop (event)",
                split_source=(f"v1 splits.csv ({n_v1} drops) reused; drops not in v1 assigned "
                              f"per label towards 70/15/15 (seed {SEED})"),
                categories=list(DROP_CATEGORIES), labels=labels,
                orientation="sensor (unrotated), objects move right->left",
                colour="BGR (OpenCV), debayered with cv2.COLOR_BayerBG2BGR",
                n_drops=len(drops), n_crops=len(manifest), drops=drops_n, crops=crops_n,
                skipped_no_object=[f"{f['session']} e{f['event']}" for f in skipped])
    (OUT / "dataset_info.json").write_text(json.dumps(info, indent=2))

    print(f"{len(drops)} drops, {len(manifest)} crops, skipped (no object): {len(skipped)}")
    print(f"{'label':18} " + " ".join(f"{s:>12}" for s in FRACTIONS))
    for lab in labels:
        print(f"{lab:18} " + " ".join(f"{drops_n[s].get(lab, 0):4d} /{crops_n[s].get(lab, 0):5d}"
                                      for s in FRACTIONS))
    print("(drops / crops)  ->", OUT)


if __name__ == "__main__":
    main()
