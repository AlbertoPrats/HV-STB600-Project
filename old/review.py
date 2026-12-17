"""Quick quality check of a capture session. Run it in the lab BEFORE you leave.

    ~/uni/STB600/STB600/bin/python review.py data/<session>

Writes into data/<session>/review/:
    <label>.jpg     one crop per drop (the frame where the object is largest)
    drops.csv       one row per drop: frames, segments, a first diameter estimate in px
and prints a table per label. Things to look for:
    - every drop shows exactly one sharp, whole marble (not cut by the image edge)
    - "segments" > 1 means the object came back into view (bounce / roll-back)
    - "width_px" per type should be tight (std a few px); a big spread = depth/blur issues
    - colours look right (orange is orange, not blue -> Bayer pattern problem)

The diameter here is only a first look (background difference + largest blob,
horizontal width, because motion blur only stretches the marble vertically).
The real measurement comes later in the project.
"""

import csv
import glob
import os
import sys

import cv2
import numpy as np

from marble_io import iter_drops, montage, read_json, to_bgr


def measure(frame, bg, thresh=30):
    """Largest foreground blob in a BGR frame. Returns dict or None."""
    diff = cv2.absdiff(frame, bg).max(axis=2)
    mask = (diff > thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    H, W = mask.shape
    return dict(bbox=(x, y, w, h), width_px=w, height_px=h, circle_d_px=2 * r,
                area_d_px=2 * np.sqrt(cv2.contourArea(c) / np.pi), cx=cx, cy=cy,
                touches_edge=x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1)


def main(session):
    sess = read_json(os.path.join(session, "session.json"))
    bgs = sorted(glob.glob(os.path.join(session, "background", "bg_*.png")))
    out = os.path.join(session, "review")
    os.makedirs(out, exist_ok=True)
    rows, sheets = [], {}
    bg_cache = {}
    for label, ddir in iter_drops(session):
        meta = read_json(os.path.join(ddir, "meta.json"))
        pix = meta.get("demosaic_as") or meta["pixel_format"]
        if not bgs:
            print("no background image in session"); return
        bg = bg_cache.setdefault(pix, to_bgr(cv2.imread(bgs[-1], cv2.IMREAD_UNCHANGED), pix))
        det = [i for i, f in enumerate(meta["frames"]) if f["bbox"]]
        best = max(range(len(meta["frames"])), key=lambda i: meta["frames"][i]["area"])
        raw = cv2.imread(os.path.join(ddir, meta["frames"][best]["file"]), cv2.IMREAD_UNCHANGED)
        img = to_bgr(raw, pix)
        m = measure(img, bg)
        row = dict(label=label, drop=meta["drop_id"], time=meta["time"], n_frames=meta["n_frames"],
                   detected_frames=len(det), segments=meta["segments"], best_frame=best,
                   width_px="", height_px="", circle_d_px="", touches_edge="")
        crop = img
        if m:
            row.update(width_px=m["width_px"], height_px=m["height_px"],
                       circle_d_px=round(m["circle_d_px"], 1), touches_edge=m["touches_edge"])
            x, y, w, h = m["bbox"]
            s = int(max(w, h) * 0.8)
            cx, cy = x + w // 2, y + h // 2
            pad = cv2.copyMakeBorder(img, s, s, s, s, cv2.BORDER_CONSTANT)  # keep crops square at the edges
            crop = pad[cy:cy + 2 * s, cx:cx + 2 * s]
        rows.append(row)
        flag = ("!" if meta["segments"] > 1 or (m and m["touches_edge"]) or not m else "")
        sheets.setdefault(label, []).append((crop, f"{meta['drop_id'][-4:]} {row['width_px']}{flag}"))

    with open(os.path.join(out, "drops.csv"), "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for label, items in sheets.items():
        sq = [cv2.resize(c, (128, 128)) if c.size else np.zeros((128, 128, 3), np.uint8) for c, _ in items]
        cv2.imwrite(os.path.join(out, f"{label}.jpg"), montage(sq, cols=10, width=128, labels=[t for _, t in items]))

    print(f"session {os.path.basename(session)}  camera {sess.get('camera_model')}  "
          f"exposure {sess.get('camera', {}).get('ExposureTime')} us")
    print(f"{'label':22s} {'drops':>5s} {'frames/drop':>11s} {'multi-seg':>9s} {'edge':>4s} "
          f"{'no-blob':>7s} {'width_px mean±std':>18s}")
    for label in sheets:
        r = [x for x in rows if x["label"] == label]
        wpx = np.array([x["width_px"] for x in r if x["width_px"] != ""], float)
        print(f"{label:22s} {len(r):5d} {np.mean([x['detected_frames'] for x in r]):11.1f} "
              f"{sum(x['segments'] > 1 for x in r):9d} {sum(x['touches_edge'] is True for x in r):4d} "
              f"{sum(x['width_px'] == '' for x in r):7d} "
              f"{(f'{wpx.mean():.1f} ± {wpx.std():.1f}' if len(wpx) else '-'):>18s}")
    print(f"\ncontact sheets + drops.csv in {out}  ('!' = check this drop)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1].rstrip("/"))
