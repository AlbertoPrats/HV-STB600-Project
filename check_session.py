"""Quality check of a capture session: is every drop usable?

For every drop it measures the marble on the frames whose centre lies in the
middle band of the image (the bottom of the disc is darker and gives widths that
are too small), and flags anything suspicious:
  - more than 20 frames or more than one segment (bounce, stuck object, double drop)
  - no full marble frame in the middle band
  - two objects in the same frame
  - something already in view in the first frame (pile, stuck marble)
  - width more than 4 % away from the type's median

Output in <session>/review/: check.csv (one row per drop) and
sheet_<label>.jpg (crop of the most central frame of every drop, for a visual check).

    python check_session.py data/main
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np

from marble_io import load_drop, to_bgr

MID_BAND = (205, 1005)      # marble-centre y range used for the width (AOI 800x1440)
K_OPEN = np.ones((7, 7), np.uint8)
K_CLOSE = np.ones((21, 21), np.uint8)


def blobs(img, bg, min_area=3000):
    """Objects in img that differ from the background bg: list of (stats, centroid, mask)."""
    d = np.abs(img.astype(np.float32) - bg).max(2)
    d = cv2.GaussianBlur(d, (0, 0), 4)
    m = (d > np.median(d) + 25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K_OPEN)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K_CLOSE)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    return [(st[i], cen[i], lab == i) for i in range(1, n) if st[i, 4] > min_area]


def check_drop(drop_dir, session_bg):
    meta, frames = load_drop(drop_dir)
    h = frames[0].shape[0]
    empty = [f for f, fm in zip(frames, meta["frames"]) if fm["area"] == 0]
    bg = np.median(np.stack(empty[:8]), 0).astype(np.float32) if len(empty) >= 3 else session_bg
    pre_area = sum(int(b[0][4]) for b in blobs(frames[0], session_bg))

    widths, colours, multi, best = [], [], 0, None
    for f in frames:
        full = [b for b in blobs(f, bg) if b[0][1] > 2 and b[0][1] + b[0][3] < h - 2]
        if len(full) > 1:
            multi += 1
        for st, c, mask in full:
            cy = c[1]
            if MID_BAND[0] <= cy <= MID_BAND[1] and 150 < st[2] < 300:
                widths.append(int(st[2]))
                colours.append(f[mask].astype(np.float32).mean(0))
                dist = abs(cy - (MID_BAND[0] + MID_BAND[1]) / 2)
                if best is None or dist < best[0]:
                    cx, cyi, pad = int(st[0] + st[2] // 2), int(cy), 150
                    big = cv2.copyMakeBorder(f, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
                    best = (dist, big[cyi:cyi + 2 * pad, cx:cx + 2 * pad])
    col = np.median(colours, 0) if colours else [np.nan] * 3
    row = dict(type=meta["label"], drop=os.path.basename(drop_dir),
               time=meta["time"][11:19], n_frames=meta["n_frames"], segments=meta["segments"],
               n_mid=len(widths), width=float(np.median(widths)) if widths else np.nan,
               wspread=(max(widths) - min(widths)) if widths else np.nan,
               multi=multi, pre_area=pre_area, B=col[0], G=col[1], R=col[2])
    return row, (best[1] if best else None)


def flags(row, type_median):
    f = []
    if row["n_frames"] > 20:
        f.append(f"frames={row['n_frames']}")
    if row["segments"] > 1:
        f.append(f"segments={row['segments']}")
    if row["n_mid"] == 0:
        f.append("no middle-band frame")
    if row["multi"]:
        f.append(f"2 objects in {row['multi']} frame(s)")
    if row["pre_area"]:
        f.append("object in view before the drop")
    w = row["width"]
    if w == w and abs(w - type_median) / type_median > 0.04:
        f.append(f"width {w:.0f} px ({(w / type_median - 1) * 100:+.1f} %)")
    return "; ".join(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session folder, e.g. data/main")
    args = ap.parse_args()

    out = os.path.join(args.session, "review")
    os.makedirs(out, exist_ok=True)
    bg_raw = cv2.imread(sorted(glob.glob(os.path.join(args.session, "background", "bg_*.png")))[0],
                        cv2.IMREAD_UNCHANGED)
    session_bg = to_bgr(bg_raw, "BayerRG8").astype(np.float32)

    rows, crops = [], {}
    for tdir in sorted(glob.glob(os.path.join(args.session, "drops", "*"))):
        for dd in sorted(glob.glob(os.path.join(tdir, "*"))):
            if not os.path.exists(os.path.join(dd, "meta.json")):
                continue
            row, crop = check_drop(dd, session_bg)
            rows.append(row)
            if crop is not None:
                crop = crop.copy()
                cv2.putText(crop, row["drop"][-4:], (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                crops.setdefault(row["type"], []).append(cv2.resize(crop, (150, 150)))

    for t in sorted({r["type"] for r in rows}):
        g = [r for r in rows if r["type"] == t]
        med = float(np.nanmedian([r["width"] for r in g]))
        for r in g:
            r["flags"] = flags(r, med)
        bad = [r for r in g if r["flags"]]
        print(f"{t}: {len(g)} drops, median width {med:.1f} px, flagged {len(bad)}")
        for r in bad:
            print(f"    {r['drop']}  {r['flags']}")

    with open(os.path.join(out, "check.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    for t, cs in crops.items():
        cs = cs + [np.zeros_like(cs[0])] * (-len(cs) % 10)
        sheet = np.vstack([np.hstack(cs[i:i + 10]) for i in range(0, len(cs), 10)])
        cv2.imwrite(os.path.join(out, f"sheet_{t}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"written: {out}/check.csv and sheet_<label>.jpg")


if __name__ == "__main__":
    main()
