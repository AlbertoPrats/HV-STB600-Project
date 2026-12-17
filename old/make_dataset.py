"""Build the training / evaluation dataset from the captured sessions.

Reads data/main and data/test (raw drops) and writes:

  dataset/drops.csv    one row per drop (key uid = session/drop_id): session, label, type_id, drop_id, path,
                       marble_no + d_ref_mm (main only), split, fold, QC flags
  dataset/frames.csv   one row per frame: object bbox / centre / width in full-AOI pixels,
                       whether the marble is complete and inside the middle band
  data/dataset/crops/<session>/<label>/<drop_id>_fNNN.png
                       colour crops (CROP x CROP, marble centred) of every complete
                       middle-band frame: ready for a classifier (ImageFolder layout)

Splits (by MARBLE, never by drop, so the same marble is never in train and val):
  main: fold = marble_no (1..3) -> leave-one-marble-out cross-validation;
        default split: marbles 1, 2 = train, marble 3 = val
  test: split = test (other random marbles, one drop each: independent test set)

    python make_dataset.py            # (re)builds everything, ~10 min
    python make_dataset.py --no-crops # only the CSVs
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np

from check_session import MID_BAND, blobs, flags
from marble_io import load_drop

HERE = os.path.dirname(os.path.abspath(__file__))
CROP = 288          # marble is ~205-250 px wide; leaves a margin of background around it
SESSIONS = ["main", "test"]


def read_reference(path):
    """caliper sheet -> {(label, marble_no): mean diameter in mm}"""
    ref = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            v = [float(r[k]) for k in ("d1_mm", "d2_mm", "d3_mm") if r.get(k, "").strip()]
            if v:
                ref[(r["item_label"], int(r["marble_no"]))] = round(float(np.mean(v)), 3)
    return ref


def read_marble_map(path):
    """marbles_main.csv -> {drop_id: marble_no}"""
    with open(path) as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return {r["drop_id"]: int(r["marble_no"]) for r in rows}


def read_qc(session_dir):
    p = os.path.join(session_dir, "review", "check.csv")
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return {r["drop"]: r for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "dataset"))
    ap.add_argument("--no-crops", action="store_true")
    args = ap.parse_args()

    ref = read_reference(os.path.join(HERE, "reference_measurements.csv"))
    marble_of = read_marble_map(os.path.join(HERE, "marbles_main.csv"))
    crop_root = os.path.join(args.data, "dataset", "crops")
    os.makedirs(args.out, exist_ok=True)

    drop_rows, frame_rows = [], []
    for sess in SESSIONS:
        sdir = os.path.join(args.data, sess)
        qc = read_qc(sdir)
        for dd in sorted(glob.glob(os.path.join(sdir, "drops", "*", "*"))):
            if not os.path.exists(os.path.join(dd, "meta.json")):
                continue
            meta, frames = load_drop(dd)
            label, drop_id = meta["label"], meta["drop_id"]
            h = frames[0].shape[0]
            empty = [f for f, fm in zip(frames, meta["frames"]) if fm["area"] == 0]
            bg = np.median(np.stack(empty[:8]), 0).astype(np.float32)

            n_mid = 0
            for f, fm in zip(frames, meta["frames"]):
                bl = blobs(f, bg)
                row = dict(uid=f"{sess}/{drop_id}", session=sess, drop_id=drop_id, file=fm["file"], frame_id=fm["frame_id"],
                           cam_ts_ns=fm["cam_ts"], n_objects=len(bl),
                           x=None, y=None, w=None, h=None, cx=None, cy=None,
                           complete=0, mid_band=0, crop=None)
                if bl:
                    st, c, _ = max(bl, key=lambda b: b[0][4])     # largest object
                    x, y, w, hh = (int(v) for v in st[:4])
                    complete = int(y > 2 and y + hh < h - 2)
                    mid = int(complete and MID_BAND[0] <= c[1] <= MID_BAND[1] and 150 < w < 300)
                    row.update(x=x, y=y, w=w, h=hh, cx=round(float(c[0]), 1), cy=round(float(c[1]), 1),
                               complete=complete, mid_band=mid)
                    if mid:
                        n_mid += 1
                        rel = os.path.join(sess, label, f"{drop_id}_{fm['file']}")
                        row["crop"] = rel
                        if not args.no_crops:
                            pad = CROP // 2
                            big = cv2.copyMakeBorder(f, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
                            cx, cy = int(round(c[0])), int(round(c[1]))
                            crop = big[cy:cy + CROP, cx:cx + CROP]
                            os.makedirs(os.path.dirname(os.path.join(crop_root, rel)), exist_ok=True)
                            cv2.imwrite(os.path.join(crop_root, rel), crop)
                frame_rows.append(row)

            marble = marble_of.get(drop_id) if sess == "main" else None
            q = qc.get(drop_id, {})
            drop_rows.append(dict(
                uid=f"{sess}/{drop_id}", session=sess, label=label, type_id=int(label[1]), drop_id=drop_id,
                path=os.path.relpath(dd, HERE), time=meta["time"], n_frames=meta["n_frames"],
                segments=meta["segments"], n_mid_frames=n_mid,
                marble_no=marble or "", d_ref_mm=ref.get((label, marble), "") if marble else "",
                fold=marble or "", split=("train" if marble in (1, 2) else "val") if sess == "main" else "test",
                qc_width_px=q.get("width", ""), qc_flags=q.get("flags", "")))
            print(f"{drop_id:24s} {sess:5s} mid frames {n_mid}", flush=True)

    for name, rows in (("drops.csv", drop_rows), ("frames.csv", frame_rows)):
        with open(os.path.join(args.out, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, rows[0].keys())
            wr.writeheader()
            wr.writerows(rows)

    # summary
    print()
    for sp in ("train", "val", "test"):
        ds = [r for r in drop_rows if r["split"] == sp]
        ids = {r["uid"] for r in ds}
        nc = sum(1 for r in frame_rows if r["uid"] in ids and r["crop"])
        print(f"{sp:5s}: {len(ds):4d} drops, {nc:5d} middle-band crops")
    print(f"written: {args.out}/drops.csv, frames.csv" + ("" if args.no_crops else f", crops in {crop_root}"))


if __name__ == "__main__":
    main()
