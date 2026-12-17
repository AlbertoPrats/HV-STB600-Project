"""v2 image analysis: find the marble in one frame, measure it, describe its colour.

Everything here is a method from the course labs:
  lab 2  Gaussian blur against noise
  lab 4  Otsu threshold (picks the threshold from the histogram by itself)
  lab 3  opening/closing with a disk, keep the largest component, convex hull,
         width from the extreme points, centroid from the moments
  lab 5  contour features: fitEllipse, equivalent diameter, circularity, mean colour in the mask

The camera looks at a bright, back-lit disc; the marble falls in front of it. Some marbles
(clear glass, white) look much like the background, so the frame is compared with an
EMPTY frame of the same passage (background subtraction) instead of thresholding the
frame itself.
"""
import json
import os

import cv2
import numpy as np

MID_BAND = (205, 1005)   # marble centre y (px) where the diameter is measured (see report: lower = darker disc)
THRESH = 30              # threshold on the difference image (grey levels); None = Otsu (lab 4). See report:
                         # Otsu cuts every marble at a different relative level -> type-dependent size bias
MIN_DIFF = 20            # Otsu threshold below this = nothing in the frame (only noise)
MIN_AREA = 8000          # px; a 16 mm marble is ~40 000 px
DISK_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
DISK_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))


def load_drop(drop_dir):
    """Read one saved passage READ-ONLY: list of colour frames (BGR) and its meta.json."""
    with open(os.path.join(drop_dir, "meta.json")) as f:
        meta = json.load(f)
    frames = []
    for fr in meta["frames"]:
        raw = cv2.imread(os.path.join(drop_dir, fr["file"]), cv2.IMREAD_UNCHANGED)
        frames.append(cv2.cvtColor(raw, cv2.COLOR_BayerRGGB2BGR))   # raw Bayer mosaic -> colour
    return meta, frames


def background(frames, n=4):
    """Empty scene = per-pixel median of the first frames of the passage (recorded before the marble came)."""
    return np.median(np.stack(frames[:n]), axis=0).astype(np.uint8)


def segment(frame, bg):
    """Mask (0/255) of the object in `frame`, or None. Lab 3 pipeline on the difference image."""
    diff = cv2.absdiff(frame, bg).max(axis=2)          # changed in ANY colour channel (pale/coloured marbles)
    diff = cv2.GaussianBlur(diff, (15, 15), 0)         # lab 2: smooth noise and the disc texture
    if THRESH is None:
        T, th = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)   # lab 4: Otsu
        if T < MIN_DIFF:
            return None                                # Otsu split only noise: empty frame
    else:
        _, th = cv2.threshold(diff, THRESH, 255, cv2.THRESH_BINARY)                # fixed threshold
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, DISK_OPEN)     # lab 3: remove small specks
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, DISK_CLOSE)   # lab 3: join a marble split in two (white marble)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)                 # lab 3: keep the largest object
    if cv2.contourArea(c) < MIN_AREA:
        return None
    hull = cv2.convexHull(c)                           # lab 3: fills the see-through parts of clear marbles
    mask = np.zeros(th.shape, np.uint8)
    cv2.drawContours(mask, [hull], -1, 255, cv2.FILLED)
    return mask, hull


def measure(mask, hull):
    """Shape numbers of one object (lab 3 + lab 5)."""
    x, y, w, h = cv2.boundingRect(hull)
    M = cv2.moments(mask, binaryImage=True)
    area = M["m00"]
    (_, _), (a1, a2), _ = cv2.fitEllipse(hull)
    perim = cv2.arcLength(hull, True)
    return dict(cx=M["m10"] / area, cy=M["m01"] / area, x=x, y=y, width=w, height=h, area=area,
                ell_minor=min(a1, a2), ell_major=max(a1, a2), eq_diam=np.sqrt(4 * area / np.pi),
                circularity=4 * np.pi * area / perim ** 2)


def colour_features(frame, mask):
    """Lab 5 idea 'mean intensity inside the mask', per colour channel, in HSV and BGR.
    Mask shrunk first so the soft edge (mixed with the background) is not counted."""
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    if cv2.countNonZero(inner) < 2000:
        inner = mask
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    px_hsv = hsv[inner > 0].astype(np.float32)
    px_bgr = frame[inner > 0].astype(np.float32)
    # hue is an angle (0..180 in OpenCV): average it as a direction (cos, sin), weighted by saturation
    ang = px_hsv[:, 0] * np.pi / 90
    w = px_hsv[:, 1] / 255
    hue_c, hue_s = (np.cos(ang) * w).mean(), (np.sin(ang) * w).mean()
    return dict(B=px_bgr[:, 0].mean(), G=px_bgr[:, 1].mean(), R=px_bgr[:, 2].mean(),
                hue_cos=hue_c, hue_sin=hue_s, S=px_hsv[:, 1].mean(), V=px_hsv[:, 2].mean(),
                V_std=px_hsv[:, 2].std(),      # brightness spread: speckles, lines, stripes
                S_std=px_hsv[:, 1].std())      # colour spread: coloured parts in clear/white glass


def find_box(f_small, bg_small, shape, margin=48):
    """Quick look on a 4x smaller image: where is something different? -> (x0, y0, x1, y1) or None.
    The full-resolution pipeline then only runs inside this box (much faster, same result)."""
    d = cv2.absdiff(f_small, bg_small).max(axis=2)
    ys, xs = np.nonzero(d > (THRESH or MIN_DIFF))
    if len(xs) < 20:                     # 20 small pixels = 320 full pixels: no marble here
        return None
    H, W = shape
    return (max(0, 4 * xs.min() - margin), max(0, 4 * ys.min() - margin),
            min(W, 4 * xs.max() + 4 + margin), min(H, 4 * ys.max() + 4 + margin))


def analyse(frames, bg=None):
    """All frames of one passage -> list of per-frame results for frames with an object."""
    if bg is None:
        bg = background(frames)
    H, W = frames[0].shape[:2]
    shrink = lambda im: cv2.resize(im, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    bg_small = shrink(bg)
    out = []
    for i, f in enumerate(frames):
        box = find_box(shrink(f), bg_small, (H, W))
        if box is None:
            continue
        x0, y0, x1, y1 = box
        seg = segment(f[y0:y1, x0:x1], bg[y0:y1, x0:x1])
        if seg is None:
            continue
        mask = np.zeros((H, W), np.uint8)                 # back to full-image coordinates
        mask[y0:y1, x0:x1] = seg[0]
        hull = seg[1] + np.array([x0, y0], np.int32)
        m = measure(mask, hull)
        m["i"] = i
        # complete = not cut by the image edge (nor by the box edge)
        m["complete"] = (m["y"] > max(2, y0) and m["y"] + m["height"] < min(H - 2, y1)
                         and m["x"] > max(2, x0) and m["x"] + m["width"] < min(W - 2, x1))
        m["mid"] = MID_BAND[0] <= m["cy"] <= MID_BAND[1]
        m.update(colour_features(f, mask))
        m["_mask"] = mask
        out.append(m)
    return out


def crop(frame, m, size=96):
    """Square colour crop centred on the object, 1.2 x its size, resized to size x size (CNN input)."""
    r = int(max(m["width"], m["height"]) * 0.6)
    cx, cy = int(m["cx"]), int(m["cy"])
    big = cv2.copyMakeBorder(frame, r, r, r, r, cv2.BORDER_REPLICATE)
    return cv2.resize(big[cy:cy + 2 * r, cx:cx + 2 * r], (size, size), interpolation=cv2.INTER_AREA)
