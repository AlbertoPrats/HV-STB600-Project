"""Flag captured drop events for the dataset builder (read-only on the data).

Reads data/raw/events.csv + every event's meta.json and frames, and writes
data/raw/flags.csv with one row per event:

    category    clean       single right->left pass, nothing after it
                shake_tail  clean pass, then the event runs on because the rig
                            shakes after the impact (marble frames are fine)
                bounce      marble back in view < BOUNCE_GAP s after the
                            previous event (duplicate view of the same drop)
                no_marble   no marble in any frame (triggered by the shake)
    full_frames frame indices where the marble is completely inside the strip
                (round blob of marble size, not touching any edge); for
                shake_tail only frames of the first pass are listed

Nothing is deleted or moved. Re-run after every capture session:
    ~/uni/STB600/STB600/bin/python acquisition/flag_events.py
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BAYER_TO_BGR = cv2.COLOR_BayerBG2BGR

DIFF_THRESH = 25          # grey-level change vs the empty-pipe background
BOUNCE_GAP = 0.6          # s; a marble seen sooner after an event is a bounce
MARBLE_PX = (150, 280)    # plausible marble diameter in pixels (~200-230 measured)
MIN_FILL = 0.70           # blob area / ellipse area of its bounding box
MAX_ASPECT = 1.25         # bounding box long side / short side


def gray(raw):
    return cv2.cvtColor(cv2.cvtColor(raw, BAYER_TO_BGR), cv2.COLOR_BGR2GRAY)


def marble_blob(g, bg):
    """Largest blob in |frame - background|, holes filled. Returns stats or None."""
    mask = (cv2.absdiff(g, bg) > DIFF_THRESH).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    area = cv2.contourArea(c)
    return dict(x=x, y=y, w=w, h=h, area=area, cx=x + w / 2,
                fill=area / (np.pi * w * h / 4) if w and h else 0)


def is_full(b, shape):
    """Marble completely inside the image: right size, round, not on an edge."""
    if b is None:
        return False
    H, W = shape
    on_edge = b["x"] <= 2 or b["y"] <= 2 or b["x"] + b["w"] >= W - 2 or b["y"] + b["h"] >= H - 2
    size_ok = all(MARBLE_PX[0] <= s <= MARBLE_PX[1] for s in (b["w"], b["h"]))
    aspect = max(b["w"], b["h"]) / max(1, min(b["w"], b["h"]))
    return not on_edge and size_ok and aspect <= MAX_ASPECT and b["fill"] >= MIN_FILL


def runs_of(active):
    runs, start = [], None
    for i, a in enumerate(active + [False]):
        if a and start is None:
            start = i
        elif not a and start is not None:
            runs.append((start, i - 1))
            start = None
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str((HERE / "../data/raw").resolve()))
    root = Path(ap.parse_args().raw)

    rows = list(csv.DictReader(open(root / "events.csv")))
    bg_cache = {}
    out = []
    prev_end = {}             # session -> timestamp (ns) of the previous event's last frame
    for r in rows:
        d = root / r["dir"]
        m = json.loads((d / "meta.json").read_text())
        if m["background"] not in bg_cache:
            bg_cache[m["background"]] = gray(cv2.imread(str(root / m["background"]), -1))
        bg = bg_cache[m["background"]]
        act, ts = m["active"], m["timestamps_ns"]
        runs = runs_of(act)

        blobs = []
        for i in range(len(act)):
            g = gray(cv2.imread(str(d / f"f{i:03d}.png"), -1))
            blobs.append(marble_blob(g, bg) if act[i] else None)
        full = [i for i, b in enumerate(blobs) if is_full(b, bg.shape)]
        seen = [i for i, b in enumerate(blobs) if b is not None and b["area"] > 3000]

        sess = r["session"]
        gap = (ts[m["trigger_idx"]] - prev_end[sess]) / 1e9 if sess in prev_end else None
        prev_end[sess] = ts[-1]
        cx = [blobs[i]["cx"] for i in full]
        dx = cx[-1] - cx[0] if len(cx) > 1 else 0.0

        if not full and not seen:
            cat = "no_marble"
        elif gap is not None and gap < BOUNCE_GAP:
            cat = "bounce"
        elif len(runs) > 1:
            cat = "shake_tail"
            first_end = runs[0][1]
            full = [i for i in full if i <= first_end]
        elif dx > 0:
            cat = "bounce"            # moving left->right = coming back up
        else:
            cat = "clean"

        out.append(dict(session=sess, event=r["event"], label=r["label"], dir=r["dir"],
                        category=cat, n_frames=len(act), n_active=m["n_active"],
                        n_runs=len(runs), gap_s="" if gap is None else round(gap, 3),
                        n_full=len(full), full_frames=";".join(map(str, full)),
                        diam_px=round(float(np.median([max(blobs[i]["w"], blobs[i]["h"])
                                                       for i in full])), 1) if full else ""))

    with open(root / "flags.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {root / 'flags.csv'} ({len(out)} events)")


if __name__ == "__main__":
    main()
