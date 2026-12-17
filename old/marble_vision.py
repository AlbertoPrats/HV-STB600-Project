"""Image analysis of one marble passage ("drop"): segmentation, diameter and colour features.

This module is shared by train.py (building the model from the saved data) and
inspect_marbles.py (live camera / offline replay), so the measurement used for the
calibration is exactly the measurement used during the inspection.

Pipeline for one drop (a list of raw Bayer frames of one passage):

  1. Region: union of the detector boxes of all frames + a margin, so only a small
     part of the 800x1440 image is processed (fast). The region starts on even
     pixel coordinates so the Bayer pattern (RGGB) is not shifted.
  2. Background: per-pixel median of the frames in which the detector saw nothing
     (the ~5 frames recorded before the trigger). Same lighting, same moment.
  3. Segmentation of every frame (lab 3/4 methods): colour difference to the
     background (largest difference over B, G, R), Gaussian blur, threshold
     (noise level + 25), opening (remove specks), closing (fill gaps), then the
     convex hull of all blobs. The hull fills the clear parts of glass marbles and
     re-joins a white marble that was split into two blobs.
  4. Frame selection: only frames in which the object is complete (not cut by the
     image edge) and whose centre lies in the middle band of the image. The bottom
     of the back-lit disc is darker, which shrinks the measured width there.
  5. Diameter in pixels: the motion blur (about 32 px) is vertical, so the
     horizontal width is used: the width of every mask row within +-30 rows of the
     centre, median of those rows, then median over the selected frames.
  6. Colour and texture features of the marble pixels (mask eroded so the edge and
     background are not included): in the CIE Lab colour space the mean, spread and
     percentiles of L, a, b, a 2-D a/b colour histogram and the fraction of dark and
     bright pixels; the colour divided by the background behind it (evens out the
     lighting); and the amount of fine detail (speckled vs solid marbles).
"""

import cv2
import numpy as np

from marble_io import BAYER_CODES

MID_BAND = (205, 1005)   # allowed marble-centre y range in the 800x1440 image (pixels)
MARGIN = 60              # pixels added around the detector boxes
DIFF_OFFSET = 25         # threshold = background noise level + this (grey levels)
K_OPEN = np.ones((7, 7), np.uint8)
K_CLOSE = np.ones((21, 21), np.uint8)
MIN_BLOB = 1500          # pixels: smaller blobs are noise
ROW_BAND = 30            # rows above/below the centre used for the width
ERODE_FEAT = 15          # pixels removed from the mask edge before colour features
AB_BINS = 6              # a/b histogram bins per axis (6 x 6 = 36 features)


def demosaic(raw, pixfmt="BayerRG8"):
    for prefix, code in BAYER_CODES.items():
        if pixfmt.startswith(prefix):
            return cv2.cvtColor(raw, code)
    return raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)


def drop_region(bboxes, shape, margin=MARGIN):
    """Union of the detector boxes + margin, as (x0, y0, x1, y1) with even x0, y0."""
    boxes = [b for b in bboxes if b]
    if not boxes:
        return None
    x0 = max(0, min(b[0] for b in boxes) - margin) // 2 * 2
    y0 = max(0, min(b[1] for b in boxes) - margin) // 2 * 2
    x1 = min(shape[1], max(b[0] + b[2] for b in boxes) + margin)
    y1 = min(shape[0], max(b[1] + b[3] for b in boxes) + margin)
    return x0, y0, x1, y1


def segment(img, bg):
    """Object mask (convex hull of all blobs) of one colour image vs its background, or None."""
    d = np.abs(img.astype(np.float32) - bg).max(axis=2)
    d = cv2.GaussianBlur(d, (0, 0), 4)
    ring = np.concatenate([d[:8].ravel(), d[-8:].ravel(), d[:, :8].ravel(), d[:, -8:].ravel()])
    m = (d > np.median(ring) + DIFF_OFFSET).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K_OPEN)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K_CLOSE)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MIN_BLOB]
    if not keep:
        return None, 0
    pts = np.column_stack(np.nonzero(np.isin(lab, keep)))[:, ::-1]  # (x, y) points
    hull = cv2.convexHull(pts.astype(np.int32))
    mask = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask, len(keep)


def row_width(mask, cy):
    """Median horizontal width (px) of the mask rows within +-ROW_BAND rows of the centre."""
    rows = mask[max(0, int(cy) - ROW_BAND):int(cy) + ROW_BAND + 1]
    w = rows.sum(axis=1)       # the hull is convex: row sum = row width
    w = w[w > 0]
    return float(np.median(w)) if len(w) else float("nan")


def colour_features(img, mask, bg):
    """Feature vector describing the marble's colour and texture (length 64, see FEATURE_NAMES)."""
    inner = cv2.erode(mask, np.ones((2 * ERODE_FEAT + 1,) * 2, np.uint8))
    if inner.sum() < 500:
        inner = mask
    sel = inner > 0
    lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab = lab_img[sel].astype(np.float32)                   # N x 3 (L, a, b)
    f = [lab.mean(0), lab.std(0), np.percentile(lab, [10, 50, 90], axis=0).ravel()]
    h, _, _ = np.histogram2d(lab[:, 1], lab[:, 2], bins=AB_BINS, range=[[100, 180], [80, 200]])
    f.append(h.ravel() / len(lab))
    f.append([np.mean(lab[:, 0] < 90), np.mean(lab[:, 0] > 215)])   # dark lines / white parts
    # colour relative to the background behind the same pixels (removes the uneven lighting)
    ratio = (img[sel].astype(np.float32) + 1) / (bg[sel] + 1)    # B, G, R transmission/reflectance
    f += [ratio.mean(0), ratio.std(0)]
    # texture: fine detail = image minus a blurred copy; speckled marbles have much more of it.
    # Only horizontal changes are used for the gradient, because the motion blur is vertical.
    L = lab_img[..., 0].astype(np.float32)
    detail = L - cv2.GaussianBlur(L, (0, 0), 4)
    gx = np.abs(cv2.Sobel(cv2.GaussianBlur(L, (0, 0), 1), cv2.CV_32F, 1, 0, ksize=3))
    ab = lab_img[..., 1:].astype(np.float32)
    detail_ab = np.abs(ab - cv2.GaussianBlur(ab, (0, 0), 4)).sum(2)
    f.append([detail[sel].std(), gx[sel].mean(), detail_ab[sel].mean(),
              np.mean(np.abs(detail[sel]) > 8), np.mean(gx[sel] > 20)])
    return np.concatenate([np.ravel(x) for x in f]).astype(np.float32)


FEATURE_NAMES = (["L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std"]
                 + [f"{c}_p{p}" for p in (10, 50, 90) for c in "Lab"]
                 + [f"ab_hist_{i}_{j}" for i in range(AB_BINS) for j in range(AB_BINS)]
                 + ["dark_frac", "bright_frac"]
                 + ["ratio_B", "ratio_G", "ratio_R", "ratio_B_std", "ratio_G_std", "ratio_R_std"]
                 + ["detail_L_std", "grad_x_mean", "detail_ab_mean", "detail_L_frac", "grad_x_frac"])


def analyse_drop(raws, bboxes, empty, pixfmt="BayerRG8", fallback_bg=None):
    """Analyse one passage.

    raws    : list of raw frames (Bayer, full AOI)
    bboxes  : detector box per frame [x, y, w, h] in full-resolution pixels, or None
    empty   : per frame True if the detector saw nothing (used for the background)
    fallback_bg : raw empty-scene frame used if the drop has fewer than 2 empty frames

    Returns a dict with the per-frame measurements, the selected frames, the drop
    width in pixels and the feature vectors of the selected frames.
    """
    H, W = raws[0].shape[:2]
    reg = drop_region(bboxes, (H, W))
    out = dict(frames=[], used=[], width_px=float("nan"), height_px=float("nan"),
               feats=[], n_objects=0, region=reg, note="")
    if reg is None:
        out["note"] = "nothing detected"
        return out
    x0, y0, x1, y1 = reg
    empties = [r[y0:y1, x0:x1] for r, e in zip(raws, empty) if e]
    if len(empties) >= 2:
        bg_raw = np.median(np.stack(empties[:8]), axis=0).astype(np.uint8)
    elif fallback_bg is not None:
        bg_raw = fallback_bg[y0:y1, x0:x1]
    else:
        bg_raw = empties[0] if empties else raws[0][y0:y1, x0:x1]
    bg = demosaic(bg_raw, pixfmt).astype(np.float32)

    for i, (raw, bb) in enumerate(zip(raws, bboxes)):
        if not bb:
            continue
        img = demosaic(raw[y0:y1, x0:x1], pixfmt)
        mask, nblob = segment(img, bg)
        if mask is None:
            continue
        ys, xs = np.nonzero(mask)
        cy, cx = ys.mean(), xs.mean()
        top, bot = y0 + ys.min(), y0 + ys.max()
        left, right = x0 + xs.min(), x0 + xs.max()
        complete = top > 2 and bot < H - 3 and left > 2 and right < W - 3 \
            and ys.min() > 0 and ys.max() < mask.shape[0] - 1 and xs.min() > 0 and xs.max() < mask.shape[1] - 1
        fr = dict(i=i, cx=float(x0 + cx), cy=float(y0 + cy), w=float(row_width(mask, cy)),
                  h=float(bot - top + 1), area=int(mask.sum()), blobs=nblob, complete=bool(complete),
                  mid=bool(MID_BAND[0] <= y0 + cy <= MID_BAND[1]))
        fr["_img"], fr["_mask"] = img, mask
        out["frames"].append(fr)

    full = [f for f in out["frames"] if f["complete"]]
    used = [f for f in full if f["mid"]]
    if not used and full:   # no frame in the middle band: take the one nearest to it
        mid_y = sum(MID_BAND) / 2
        used = [min(full, key=lambda f: abs(f["cy"] - mid_y))]
        out["note"] = "no middle-band frame, used the nearest complete frame"
    if not full:
        out["note"] = "object never completely in view"
    out["used"] = [f["i"] for f in used]
    out["n_objects"] = max((f["blobs"] for f in out["frames"]), default=0)
    if used:
        out["width_px"] = float(np.median([f["w"] for f in used]))
        out["height_px"] = float(np.median([f["h"] for f in used]))
        out["feats"] = [colour_features(f["_img"], f["_mask"], bg) for f in used]
        c = used[len(used) // 2]
        out["crop"] = crop_view(c["_img"], c["_mask"])
    for f in out["frames"]:
        f.pop("_img"), f.pop("_mask")
    return out


def crop_view(img, mask, size=200):
    """Small picture of the analysed marble with its mask outline (for logs and display)."""
    ys, xs = np.nonzero(mask)
    cy, cx, r = int(ys.mean()), int(xs.mean()), int(max(np.ptp(ys), np.ptp(xs)) * 0.6) + 5
    big = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REPLICATE)
    c = big[cy:cy + 2 * r, cx:cx + 2 * r].copy()
    cnts, _ = cv2.findContours(cv2.copyMakeBorder(mask, r, r, r, r, cv2.BORDER_CONSTANT)[cy:cy + 2 * r, cx:cx + 2 * r],
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(c, cnts, -1, (0, 255, 0), 1)
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
