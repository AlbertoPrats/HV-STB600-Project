"""Simulated oversize marbles and foreign objects for an offline Stage 2 rehearsal.

No oversize marbles or foreign objects were available on the lab day. This script makes
EDITED COPIES of real test-session drops (the originals are only read) and writes them
to work/synthetic/drops/<label>/<drop>/ in the same format as the camera data:
  oversize : marble enlarged x1.25 or x1.35 around its centre (out of the +-10 % range)
  foreign  : solid marble recoloured to a colour no known type has (hue turned, or made
             grey or dark), or squeezed to an oval (not round)
These are a rehearsal only; the real test is the live demonstration.

    python make_test_objects.py
"""
import glob
import json
import os
import random

import cv2
import numpy as np

import vision

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "data", "test", "drops")
OUT = os.path.join(HERE, "work", "synthetic", "drops")


def to_bayer(bgr):
    """BGR image -> raw BayerRG8 mosaic (what the camera delivers)."""
    b = np.empty(bgr.shape[:2], np.uint8)
    b[0::2, 0::2] = bgr[0::2, 0::2, 2]     # R
    b[0::2, 1::2] = bgr[0::2, 1::2, 1]     # G
    b[1::2, 0::2] = bgr[1::2, 0::2, 1]     # G
    b[1::2, 1::2] = bgr[1::2, 1::2, 0]     # B
    return b


def edit_drop(src_dir, label, idx, edit, note):
    meta, frames = vision.load_drop(src_dir)
    bg = vision.background(frames)
    new = []
    for f in frames:
        seg = vision.segment(f, bg)
        new.append(f if seg is None else edit(f, bg, seg[0]))
    name = f"{label}_{idx:04d}"
    d = os.path.join(OUT, label, name)
    os.makedirs(d, exist_ok=True)
    for f, fm in zip(new, meta["frames"]):
        cv2.imwrite(os.path.join(d, fm["file"]), to_bayer(f))
    meta.update(label=label, drop_id=name, session="synthetic", synthetic=note,
                source=os.path.relpath(src_dir, os.path.dirname(HERE)))
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)


def warp(f, bg, mask, sx, sy):
    """Scale the object by (sx, sy) around its centre and paste it on the background."""
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    A = np.float32([[sx, 0, cx * (1 - sx)], [0, sy, cy * (1 - sy)]])
    size = (f.shape[1], f.shape[0])
    big = cv2.warpAffine(f, A, size, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.GaussianBlur(cv2.warpAffine(mask, A, size), (7, 7), 0)[..., None] / 255.0
    return (big * m + bg * (1 - m)).astype(np.uint8)


def recolour(f, bg, mask, dh, s, v):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + dh) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * s, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * v, 0, 255)
    new = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    m = cv2.GaussianBlur(mask, (7, 7), 0)[..., None] / 255.0
    return (new * m + f * (1 - m)).astype(np.uint8)


def main():
    rnd = random.Random(2)
    types = sorted(os.listdir(SRC))
    drops = {t: sorted(glob.glob(os.path.join(SRC, t, "*"))) for t in types}
    n = 0
    for t in types:                                   # 2 oversize per type
        for src, k in zip(rnd.sample(drops[t], 2), (1.25, 1.35)):
            edit_drop(src, "oversize", n, lambda f, bg, m, k=k: warp(f, bg, m, k, k), f"{t} enlarged x{k}")
            n += 1
    solid = drops["t2_blue_solid"] + drops["t5_teal_solid"]
    recipes = [(25, 1, 1.1, "yellow"), (50, 1, 1, "green"), (80, 1, 1, "red/pink"), (115, 1, 1, "violet"),
               (0, 0.15, 1.3, "pale grey"), (0, 1, 0.35, "dark")]
    n = 0
    for dh, s, v, name in recipes:                    # 3 recoloured balls per colour
        for src in rnd.sample(solid, 3):
            edit_drop(src, "foreign", n, lambda f, bg, m, a=(dh, s, v): recolour(f, bg, m, *a), f"recoloured {name}")
            n += 1
    for src in rnd.sample(sum(drops.values(), []), 4):   # 4 oval objects
        edit_drop(src, "foreign", n, lambda f, bg, m: warp(f, bg, m, 0.7, 1.0), "squeezed to an oval")
        n += 1
    print(f"written to {os.path.relpath(OUT, HERE)}: 16 oversize, {n} foreign")


if __name__ == "__main__":
    main()
