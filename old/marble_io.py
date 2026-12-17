"""Shared helpers for reading and writing the marble image data.

Frames are stored exactly as the camera delivered them ("raw"): for a colour
Basler camera that is a single-channel Bayer mosaic (e.g. BayerRG8). Keeping
the raw mosaic is lossless and 3x smaller than BGR; it is demosaiced to BGR
only when an image is looked at or processed.

Folder layout of one capture session (see capture.py):

    data/<session>/
        session.json            camera model, pixel format, ROI, thresholds ...
        camera.pfs              full pylon feature dump (reload it to reproduce the setup)
        background/bg_XXX.png   empty-scene frames (median of a short burst)
        stills/<label>_XXX.png  single frames (setup, empty scene ...)
        drops/<label>/<label>_XXXX/
            f000.png ...        raw frames of one marble passage
            meta.json           per-frame timestamps, foreground area, bounding box, settings
            preview.jpg         contact sheet of the frames (for a quick look)
        continuous/rec_XXX/     raw continuous recordings (for tuning the trigger offline)
"""

import json
import os

import cv2
import numpy as np

# Basler/GenICam Bayer names give the colour order of the top-left 2x2 block.
# OpenCV >= 4.x has unambiguous 4-letter aliases (COLOR_BayerRGGB2BGR etc.);
# the old 2-letter OpenCV names are shifted by one pixel and easy to get wrong.
BAYER_CODES = {
    "BayerRG": cv2.COLOR_BayerRGGB2BGR,
    "BayerBG": cv2.COLOR_BayerBGGR2BGR,
    "BayerGR": cv2.COLOR_BayerGRBG2BGR,
    "BayerGB": cv2.COLOR_BayerGBRG2BGR,
}


def to_bgr(raw, pixfmt):
    """Convert one raw camera frame to an 8-bit BGR image."""
    if raw.ndim == 3:
        return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if pixfmt.startswith("RGB") else raw
    for prefix, code in BAYER_CODES.items():
        if pixfmt.startswith(prefix):
            return cv2.cvtColor(raw, code)
    return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)  # Mono camera


def to_gray(raw, pixfmt):
    """Grayscale version of a raw frame (demosaic first so it is not checker-patterned)."""
    if raw.ndim == 2 and not pixfmt.startswith("Bayer"):
        return raw
    return cv2.cvtColor(to_bgr(raw, pixfmt), cv2.COLOR_BGR2GRAY)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written file


def load_drop(drop_dir, color=True):
    """Return (meta, list of frames) for one saved drop folder."""
    meta = read_json(os.path.join(drop_dir, "meta.json"))
    pixfmt = meta.get("demosaic_as") or meta["pixel_format"]
    frames = []
    for fr in meta["frames"]:
        raw = cv2.imread(os.path.join(drop_dir, fr["file"]), cv2.IMREAD_UNCHANGED)
        frames.append(to_bgr(raw, pixfmt) if color else to_gray(raw, pixfmt))
    return meta, frames


def iter_drops(session_dir):
    """Yield (label, drop_dir) for every drop in a session, sorted."""
    root = os.path.join(session_dir, "drops")
    if not os.path.isdir(root):
        return
    for label in sorted(os.listdir(root)):
        ldir = os.path.join(root, label)
        for d in sorted(os.listdir(ldir)):
            if os.path.isfile(os.path.join(ldir, d, "meta.json")):
                yield label, os.path.join(ldir, d)


def draw_text(img, lines, org=(10, 24), scale=0.55, color=(0, 255, 0)):
    """Readable text on any background: darkened box behind each line, text drawn once.
    (A thick black "outline" pass does not line up in OpenCV 5: thick glyphs are wider.)"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = org
    step = int(28 * scale / 0.55)
    for ln in lines:
        (w, h), base = cv2.getTextSize(ln, font, scale, 1)
        x0, y0 = max(0, x - 3), max(0, y - h - 4)
        x1, y1 = min(img.shape[1], x + w + 3), min(img.shape[0], y + base + 2)
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.3).astype(img.dtype)
        cv2.putText(img, ln, (x, y), font, scale, color, 1, cv2.LINE_AA)
        y += step


def montage(images, cols=6, width=240, labels=None):
    """Tile images into one contact sheet (each resized to `width` px wide)."""
    if not images:
        return np.zeros((50, width, 3), np.uint8)
    tiles = []
    for i, im in enumerate(images):
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        h = max(1, int(im.shape[0] * width / im.shape[1]))
        t = cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA)
        if labels:
            draw_text(t, [str(labels[i])], org=(4, 16), scale=0.45, color=(0, 255, 255))
        tiles.append(t)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    return np.vstack(rows)
