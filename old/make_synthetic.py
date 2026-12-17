"""Synthetic oversize marbles and foreign balls, to rehearse Stage 2 offline.

No oversize marbles or foreign objects were available on the lab day, so this script
makes SIMULATED ones from real test-session drops (they are only a rehearsal, not
evidence; the real Stage 2 test is the live demonstration):

  oversize : every frame of a real drop with the marble enlarged by a factor (1.25 and
             1.35) around its centre, pasted onto the drop's own empty background
             -> the same type, but out of tolerance (> 1.10 d_ref).
  foreign  : a solid marble (t2 blue / t5 teal) recoloured to a colour no known type has
             (hue rotated in HSV, optionally made pale or dark) -> a plain plastic-like ball.

The drops are written like captured ones (raw BayerRG8 PNG + meta.json with label =
ground truth "oversize" / "foreign") under data/synthetic/drops/, so inspect_marbles.py
can replay them:   python inspect_marbles.py --replay data/test data/synthetic --shuffle

    python make_synthetic.py
"""
import glob
import json
import os
import random

import cv2
import numpy as np

import marble_vision as mv
from marble_io import load_drop, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "synthetic", "drops")


def mosaic(bgr):
    """BGR image -> raw BayerRG8 mosaic (the inverse of the demosaicing)."""
    b = np.empty(bgr.shape[:2], np.uint8)
    b[0::2, 0::2] = bgr[0::2, 0::2, 2]
    b[0::2, 1::2] = bgr[0::2, 1::2, 1]
    b[1::2, 0::2] = bgr[1::2, 0::2, 1]
    b[1::2, 1::2] = bgr[1::2, 1::2, 0]
    return b


def object_mask(img, bg):
    m, _ = mv.segment(img, bg)
    if m is None:
        return None
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)  # soft edge for pasting


def enlarge(img, bg, factor):
    """Marble scaled by `factor` about its centre, pasted on the empty background."""
    m = object_mask(img, bg.astype(np.float32))
    if m is None:
        return img
    ys, xs = np.nonzero(m > 0.5)
    cx, cy = xs.mean(), ys.mean()
    M = np.float32([[factor, 0, cx * (1 - factor)], [0, factor, cy * (1 - factor)]])
    big = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    bm = cv2.warpAffine(m, M, (img.shape[1], img.shape[0]))[..., None]
    return (big * bm + bg * (1 - bm)).astype(np.uint8)


def recolour(img, bg, hue_shift, sat=1.0, val=1.0):
    m = object_mask(img, bg.astype(np.float32))
    if m is None:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * val, 0, 255)
    new = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    m = m[..., None]
    return (new * m + img * (1 - m)).astype(np.uint8)


def write_drop(label, idx, frames_bgr, meta, how):
    did = f"{label}_{idx:04d}"
    ddir = os.path.join(OUT, label, did)
    os.makedirs(ddir, exist_ok=True)
    for f, fm in zip(frames_bgr, meta["frames"]):
        cv2.imwrite(os.path.join(ddir, fm["file"]), mosaic(f), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    m = dict(meta, label=label, drop_id=did, session="synthetic", synthetic=how)
    write_json(os.path.join(ddir, "meta.json"), m)


def main():
    rnd = random.Random(1)
    test = sorted(glob.glob(os.path.join(HERE, "data", "test", "drops", "*", "*")))
    by_type = {}
    for d in test:
        by_type.setdefault(os.path.basename(os.path.dirname(d)), []).append(d)
    n = 0
    # oversize: 2 drops per type, enlarged 1.25 x and 1.35 x (out of tolerance even for a marble
    # that is itself 7 % under d_ref; x1.15 was tried and is NOT reliably oversize)
    for lb, ds in sorted(by_type.items()):
        for k, (d, fac) in enumerate(zip(rnd.sample(ds, 2), (1.25, 1.35))):
            meta, frames = load_drop(d)
            bg = np.median(np.stack([f for f, fm in zip(frames, meta["frames"]) if fm["area"] == 0][:5]), 0)
            out = [enlarge(f, bg, fac) if fm["bbox"] else f for f, fm in zip(frames, meta["frames"])]
            write_drop("oversize", n, out, meta, f"{os.path.relpath(d, HERE)} enlarged x{fac} (true type {lb})")
            n += 1
    # foreign: solid marbles recoloured to colours no known type has
    recipes = [(25, 1.0, 1.1, "yellow"), (50, 1.0, 1.0, "green"), (80, 1.0, 1.0, "red/pink"),
               (115, 1.0, 1.0, "violet"), (0, 0.15, 1.3, "pale grey"), (0, 1.0, 0.35, "dark/black"),
               (40, 0.6, 1.2, "pale green")]
    src = by_type["t2_blue_solid"] + by_type["t5_teal_solid"]
    n = 0
    for hue, s, v, name in recipes:
        for d in rnd.sample(src, 3):
            meta, frames = load_drop(d)
            bg = np.median(np.stack([f for f, fm in zip(frames, meta["frames"]) if fm["area"] == 0][:5]), 0)
            out = [recolour(f, bg, hue, s, v) if fm["bbox"] else f for f, fm in zip(frames, meta["frames"])]
            write_drop("foreign", n, out, meta, f"{os.path.relpath(d, HERE)} recoloured: {name}")
            n += 1
    print(f"written to {os.path.relpath(OUT, HERE)}: 16 oversize, {n} foreign")


if __name__ == "__main__":
    main()
