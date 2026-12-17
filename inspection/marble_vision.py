"""Shared image processing for the marble inspection system.

Every script that looks at an object (dataset builder, calibration, CNN
training, live demo, replay) uses these functions, so the images the
classifier is trained on and the images it sees in the demo are produced in
exactly the same way.

Pipeline for one frame (BGR image + empty-pipe Background)
  1. shake compensation: the rig shakes when a marble lands, which shifts the
     image by up to ~5 px. The shift against the background is measured with
     phase correlation and the background is shifted to match.
  2. colour difference: largest per-channel |frame - background|, so light
     but coloured marbles (e.g. red speckled) still stand out.
  3. mask = difference > DIFF_THRESH, small opening (noise), closing (bridges
     the broken rim of clear marbles), fill holes, opening (thin leftovers).
  4. the largest blob is the object. is_object(): solid, big enough and not
     cut by the left/right frame edge. Touching the top/bottom edge is
     allowed (marbles falling along the pipe wall).
  5. fit_circle(): robust circle fit on the visible outline (points on the
     frame edge and outliers such as the shadow are ignored) -> diameter.
  6. crop_object(): square crop centred on the circle, side proportional to
     the diameter, resized to CROP_OUT. Scale-normalised: the classifier
     judges the TYPE, the diameter measurement judges the SIZE.

Tested on all 883 recorded events (2026-12-16): every real drop (738) gives
object frames, none of the 50 shake-only events does; DIFF_THRESH 25-35 all
give this result (18 gives one false object), 30 is used for margin.
"""

from dataclasses import dataclass

import cv2
import numpy as np

# Basler BayerRG8 corresponds to OpenCV's BG code (checked against the
# camera's own BGR8 output).
BAYER_TO_BGR = cv2.COLOR_BayerBG2BGR

DIFF_THRESH = 30          # colour change vs background that counts as object
SHIFT_DS = 2              # downscale factor for the shift (phase correlation)
MIN_SHIFT = 0.5           # px; smaller shifts are not compensated
CLOSE_KERNEL = 15         # bridges gaps in the rim of clear marbles
EDGE_MARGIN = 2           # px from the frame edge = touching it
MIN_OBJ_DIAM_PX = 60      # smaller blobs are noise (60 px ~ 4.5 mm)
MIN_SOLIDITY = 0.90       # blob area / convex hull area
CROP_MARGIN = 1.25        # crop side = CROP_MARGIN x fitted diameter
CROP_OUT = 224            # classifier input size (px)

_OPEN_SMALL = np.ones((3, 3), np.uint8)
_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL))
_OPEN_FINAL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def to_bgr(raw):
    """Raw camera frame (BayerRG8, or already 3-channel) -> BGR image."""
    if raw.ndim == 3:
        return raw
    return cv2.cvtColor(raw, BAYER_TO_BGR)


def _small_gray(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, None, fx=1 / SHIFT_DS, fy=1 / SHIFT_DS,
                      interpolation=cv2.INTER_AREA).astype(np.float32)


class Background:
    """Empty-pipe reference image, prepared once for fast comparisons."""

    def __init__(self, raw_or_bgr):
        self.bgr = to_bgr(raw_or_bgr)
        self.bgr16 = self.bgr.astype(np.int16)
        self.small = _small_gray(self.bgr)
        self.window = cv2.createHanningWindow(self.small.shape[::-1], cv2.CV_32F)

    def shift_to(self, bgr):
        """(dx, dy) in px by which the frame is shifted against the background."""
        (dx, dy), _ = cv2.phaseCorrelate(self.small, _small_gray(bgr), self.window)
        return dx * SHIFT_DS, dy * SHIFT_DS

    def aligned(self, shift):
        """Background shifted by `shift` (int16 BGR), to compare with a shaken frame."""
        if abs(shift[0]) < MIN_SHIFT and abs(shift[1]) < MIN_SHIFT:
            return self.bgr16
        M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        h, w = self.bgr.shape[:2]
        return cv2.warpAffine(self.bgr, M, (w, h),
                              borderMode=cv2.BORDER_REPLICATE).astype(np.int16)


@dataclass
class Blob:
    contour: np.ndarray       # outline points (N x 1 x 2), CHAIN_APPROX_NONE
    area: float
    x: int
    y: int
    w: int
    h: int
    solidity: float
    cut_left_right: bool      # touches the left/right edge (entering/leaving)
    cut_top_bottom: bool      # touches the top/bottom edge (along the pipe wall)
    shift: tuple              # shake shift of this frame (px)

    @property
    def equiv_diam(self):
        """Diameter of a circle with the same area (px)."""
        return float(np.sqrt(4 * self.area / np.pi))


def object_mask(bgr, bg):
    """Binary mask (0/1) of everything that differs from the background."""
    shift = bg.shift_to(bgr)
    diff = np.abs(bgr.astype(np.int16) - bg.aligned(shift)).max(axis=2)
    m = (diff > DIFF_THRESH).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _OPEN_SMALL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _CLOSE)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)          # fill holes
    return cv2.morphologyEx(filled, cv2.MORPH_OPEN, _OPEN_FINAL), shift


def segment(bgr, bg):
    """Largest blob that differs from the background, or None."""
    mask, shift = object_mask(bgr, bg)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    hull = float(cv2.contourArea(cv2.convexHull(c)))
    x, y, w, h = cv2.boundingRect(c)
    H, W = mask.shape
    return Blob(c, area, x, y, w, h, area / hull if hull > 0 else 0.0,
                x <= EDGE_MARGIN or x + w >= W - EDGE_MARGIN,
                y <= EDGE_MARGIN or y + h >= H - EDGE_MARGIN, shift)


def is_object(blob):
    """A whole, solid object in view (marble or foreign object), not noise/shake."""
    return (blob is not None and not blob.cut_left_right
            and blob.equiv_diam >= MIN_OBJ_DIAM_PX and blob.solidity >= MIN_SOLIDITY)


def fit_circle(contour, shape, iterations=4):
    """Robust least-squares circle through the visible outline points.

    Points lying on the frame edge (object cut by the top/bottom of the strip)
    are not part of the real outline and are dropped. Algebraic (Kasa) fit,
    repeated while discarding points far from the current circle (e.g. the
    shadow bump at the upper right of the marble). Returns (cx, cy, r) in px.
    """
    H, W = shape[:2]
    pts = contour.reshape(-1, 2).astype(np.float64)
    on_edge = ((pts[:, 0] <= EDGE_MARGIN) | (pts[:, 0] >= W - 1 - EDGE_MARGIN) |
               (pts[:, 1] <= EDGE_MARGIN) | (pts[:, 1] >= H - 1 - EDGE_MARGIN))
    pts = pts[~on_edge] if (~on_edge).sum() >= 10 else pts
    keep = np.ones(len(pts), bool)
    cx = cy = r = 0.0
    for _ in range(iterations):
        p = pts[keep]
        if len(p) < 10:
            break
        A = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
        b = -(p[:, 0] ** 2 + p[:, 1] ** 2)
        (a1, a2, a3), *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = -a1 / 2, -a2 / 2
        r = float(np.sqrt(max(cx * cx + cy * cy - a3, 0.0)))
        resid = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r
        mad = np.median(np.abs(resid[keep])) + 1e-6
        keep = np.abs(resid) < max(2.0, 3.0 * mad)
    return float(cx), float(cy), r


def crop_object(bgr, cx, cy, diam_px, out=CROP_OUT, margin=CROP_MARGIN):
    """Square crop centred on (cx, cy), side margin x diameter, resized to out.

    Parts outside the frame are filled by replicating the border, so objects
    at the top/bottom of the strip still give a centred crop.
    """
    side = max(int(round(margin * diam_px)), 8)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    H, W = bgr.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad
        y0 += pad
    crop = bgr[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA)


@dataclass
class Observation:
    """One frame in which a whole object is visible."""
    index: int                # frame index within the event
    cx: float
    cy: float
    diam_px: float            # fitted circle diameter
    blob: Blob
    bgr: np.ndarray           # the debayered frame (for cropping / evidence)


def first_pass(obs, max_gap=2):
    """Observations of the object's first passage only, best frames first.

    One recorded event can contain the passage AND a bounce back through the
    view (or rig shake) later on; only the first run of consecutive
    observations (gaps <= max_gap frames) is the real passage. Within it,
    frames where the outline is cut by the top/bottom edge are used only if
    there is no uncut frame (a cut outline gives a less precise diameter).
    """
    if not obs:
        return []
    run = [obs[0]]
    for o in obs[1:]:
        if o.index - run[-1].index > max_gap:
            break
        run.append(o)
    uncut = [o for o in run if not o.blob.cut_top_bottom]
    return uncut or run


def passage_speed(obs, max_gap=2):
    """Median horizontal speed (px/frame) of the first passage; None if < 2 frames.

    Negative = right -> left in the image = falling (camera mounted sideways).
    A free-falling marble moves ~130 px/frame at 310 fps; bounces are slower.
    """
    run = [obs[0]] if obs else []
    for o in obs[1:]:
        if o.index - run[-1].index > max_gap:
            break
        run.append(o)
    if len(run) < 2:
        return None
    return float(np.median([(b.cx - a.cx) / (b.index - a.index) for a, b in zip(run, run[1:])]))


def observe(raws, bg, indices=None):
    """Observations (whole objects only) in the given frames of one event."""
    obs = []
    for i in (range(len(raws)) if indices is None else indices):
        bgr = to_bgr(raws[i])
        blob = segment(bgr, bg)
        if not is_object(blob):
            continue
        cx, cy, r = fit_circle(blob.contour, bgr.shape)
        obs.append(Observation(i, cx, cy, 2 * r, blob, bgr))
    return obs
