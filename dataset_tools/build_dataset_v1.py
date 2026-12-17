"""[v1, superseded by build_dataset.py] Build the marble-classification dataset (v1) from the captured drops.

Input (read only): data/raw/  (events.csv, flags.csv from acquisition/flag_events.py,
                               per-event Bayer PNG frames + meta.json, backgrounds)
Output:            data/dataset/  (the v1 build now lives in data/dataset_v1/)
    {train,val,test}/<label>/<session>_e<NNNNN>_f<NNN>.png        256x256 BGR crop
    masks/{train,val,test}/<label>/<same name>.png                marble mask (0/255)
    manifest.csv       one row per crop (split, label, source frame, blob geometry)
    splits.csv         one row per drop (event) -> split
    dataset_info.json  parameters + counts

Rules
  * Only drops flagged clean or shake_tail with >= 1 full-marble frame
    (--include-bounce adds the bounce events too).
  * Split 70/15/15 per label at DROP level: all frames of one drop go to the
    same split (frames of a drop are near-duplicates, splitting them would
    leak). Fixed seed, so the split is reproducible.
  * Crop centred on the marble, window shifted to stay inside the frame
    (no artificial padding). Frames are kept in sensor orientation.

Usage
    ~/uni/STB600/STB600/bin/python dataset_tools/build_dataset.py [--force]
"""

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "acquisition"))
from flag_events import DIFF_THRESH, gray  # noqa: E402  same marble segmentation as the flags

BAYER_TO_BGR = cv2.COLOR_BayerBG2BGR
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def marble_mask(g, bg):
    """Filled mask of the largest blob in |frame - background| (the marble)."""
    mask = (cv2.absdiff(g, bg) > DIFF_THRESH).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    c = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [c], -1, 255, cv2.FILLED)
    return filled, c


def split_events(events, seed):
    """{label: [events]} -> {event_key: split}, 70/15/15 per label."""
    rng = random.Random(seed)
    out = {}
    for label in sorted(events):
        evs = sorted(events[label], key=lambda e: (e["session"], int(e["event"])))
        rng.shuffle(evs)
        n = len(evs)
        n_val = round(n * SPLITS[1][1])
        n_test = round(n * SPLITS[2][1])
        n_train = n - n_val - n_test
        for i, e in enumerate(evs):
            out[(e["session"], e["event"])] = ("train" if i < n_train else
                                               "val" if i < n_train + n_val else "test")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--out", default=str(ROOT / "data/dataset"))
    ap.add_argument("--crop", type=int, default=256, help="crop size in pixels")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-bounce", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing output folder")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; use --force to rebuild it")
        shutil.rmtree(out)

    cats = {"clean", "shake_tail"} | ({"bounce"} if args.include_bounce else set())
    flags = [f for f in csv.DictReader(open(raw / "flags.csv"))
             if f["category"] in cats and int(f["n_full"]) > 0]
    by_label = defaultdict(list)
    for f in flags:
        by_label[f["label"]].append(f)
    split_of = split_events(by_label, args.seed)

    out.mkdir(parents=True)
    with open(out / "splits.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "event", "label", "category", "split", "n_full", "dir"])
        for f in flags:
            w.writerow([f["session"], f["event"], f["label"], f["category"],
                        split_of[(f["session"], f["event"])], f["n_full"], f["dir"]])

    S = args.crop
    bg_cache = {}
    rows = []
    too_big = 0
    for n_ev, f in enumerate(flags, 1):
        split = split_of[(f["session"], f["event"])]
        d = raw / f["dir"]
        meta = json.loads((d / "meta.json").read_text())
        if meta["background"] not in bg_cache:
            bg_cache[meta["background"]] = gray(cv2.imread(str(raw / meta["background"]), -1))
        bg = bg_cache[meta["background"]]
        for i in map(int, f["full_frames"].split(";")):
            rawimg = cv2.imread(str(d / f"f{i:03d}.png"), -1)
            mask, contour = marble_mask(gray(rawimg), bg)
            if mask is None:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            H, W = mask.shape
            cx, cy = x + w / 2, y + h / 2
            x0 = int(round(min(max(cx - S / 2, 0), W - S)))
            y0 = int(round(min(max(cy - S / 2, 0), H - S)))
            if w > S or h > S or x < x0 or y < y0 or x + w > x0 + S or y + h > y0 + S:
                too_big += 1          # marble not fully inside the crop: skip it
                continue
            bgr = cv2.cvtColor(rawimg, BAYER_TO_BGR)[y0:y0 + S, x0:x0 + S]
            name = f"{f['session']}_e{int(f['event']):05d}_f{i:03d}.png"
            img_path = out / split / f["label"] / name
            mask_path = out / "masks" / split / f["label"] / name
            img_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(str(mask_path), mask[y0:y0 + S, x0:x0 + S], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            area = float(cv2.contourArea(contour))
            rows.append(dict(split=split, label=f["label"],
                             file=str(img_path.relative_to(out)),
                             mask=str(mask_path.relative_to(out)),
                             session=f["session"], event=f["event"], frame=i,
                             category=f["category"], src=f"{f['dir']}/f{i:03d}.png",
                             crop_x0=x0, crop_y0=y0, blob_cx=round(cx, 1), blob_cy=round(cy, 1),
                             blob_w=w, blob_h=h, blob_area=area,
                             equiv_diam_px=round(float(np.sqrt(4 * area / np.pi)), 1)))
        if n_ev % 100 == 0:
            print(f"{n_ev}/{len(flags)} drops", flush=True)

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    drops = Counter((split_of[(f["session"], f["event"])], f["label"]) for f in flags)
    frames = Counter((r["split"], r["label"]) for r in rows)
    labels = sorted(by_label)
    info = {
        "source": str(raw), "crop": S, "seed": args.seed,
        "split_fractions": dict(SPLITS), "split_unit": "drop (event)",
        "categories": sorted(cats), "orientation": "sensor (unrotated), marbles move right->left",
        "colour": "BGR (OpenCV), debayered with cv2.COLOR_BayerBG2BGR",
        "skipped_not_in_crop": too_big,
        "labels": labels,
        "drops": {s: {l: drops[(s, l)] for l in labels} for s, _ in SPLITS},
        "frames": {s: {l: frames[(s, l)] for l in labels} for s, _ in SPLITS},
    }
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2))

    print(f"\n{'label':18} " + " ".join(f"{s:>13}" for s, _ in SPLITS) + "   (drops / frames)")
    for l in labels:
        print(f"{l:18} " + " ".join(f"{drops[(s, l)]:>5} / {frames[(s, l)]:<5}" for s, _ in SPLITS))
    print(f"{'total':18} " + " ".join(
        f"{sum(drops[(s, l)] for l in labels):>5} / {sum(frames[(s, l)] for l in labels):<5}"
        for s, _ in SPLITS))
    print(f"skipped (marble not inside a {S}px crop): {too_big}")


if __name__ == "__main__":
    main()
