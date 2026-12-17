"""Run vision.analyse on every lab-day drop once and store the numbers (the slow part).

Reads (never writes) the original data:
    ../data/main/drops/<type>/<drop>/   480+ drops of the 24 caliper-measured marbles
    ../data/test/drops/<type>/<drop>/   114 drops of other, random marbles
    ../marbles_main.csv                 which caliper marble (1, 2, 3) each main drop is
Writes:
    work/frames.csv      one row per frame with a detected object
    work/crops/...       96x96 colour crop of every measured frame (for the CNN)

    python extract.py
"""
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import vision

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.path.join(HERE, "work")
SAVE_CROPS = True


def marble_numbers():
    out = {}
    with open(os.path.join(ROOT, "marbles_main.csv")) as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            out[r["drop_id"]] = int(r["marble_no"])
    return out


def one_drop(args):
    session, label, drop_dir, marble = args
    meta, frames = vision.load_drop(drop_dir)
    res = vision.analyse(frames)
    rows = []
    for m in res:
        mask = m.pop("_mask")
        rows.append(dict(session=session, label=label, drop=os.path.basename(drop_dir), marble=marble,
                         n_frames=len(frames), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}))
    # 96x96 colour crop of every measured frame (complete, in the band): input for the lab-6 CNN
    if SAVE_CROPS:
        d = os.path.join(WORK, "crops", session, label)
        os.makedirs(d, exist_ok=True)
        for m in res:
            if m["complete"] and m["mid"]:
                cv2.imwrite(os.path.join(d, f"{os.path.basename(drop_dir)}_f{m['i']:03d}.png"),
                            vision.crop(frames[m["i"]], m))
    return rows


def init(thresh):
    vision.THRESH = None if thresh is not None and thresh < 0 else thresh


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresh", type=float, default=vision.THRESH, help="fixed threshold, -1 = Otsu")
    ap.add_argument("--out", default="frames.csv")
    ap.add_argument("--no-crops", action="store_true")
    args = ap.parse_args()
    global SAVE_CROPS
    SAVE_CROPS = not args.no_crops
    mn = marble_numbers()
    jobs = []
    for session in ("main", "test"):
        for d in sorted(glob.glob(os.path.join(ROOT, "data", session, "drops", "*", "*"))):
            if os.path.isfile(os.path.join(d, "meta.json")):
                label = os.path.basename(os.path.dirname(d))
                jobs.append((session, label, d, mn.get(os.path.basename(d), 0) if session == "main" else 0))
    print(f"{len(jobs)} drops")
    os.makedirs(WORK, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, os.cpu_count() - 2), initializer=init,
                             initargs=(args.thresh,)) as ex:
        rows = [r for rs in ex.map(one_drop, jobs, chunksize=4) for r in rs]
    with open(os.path.join(WORK, args.out), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} object frames -> work/{args.out}")


if __name__ == "__main__":
    main()
