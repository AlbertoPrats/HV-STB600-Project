import sys, csv, json, glob
from pathlib import Path
import cv2, numpy as np
P = Path("/home/alberto/uni/STB600/STB600/HV-STB600-Project")
sys.path[:0] = [str(P / "inspection"), str(P / "acquisition")]
import marble_vision as mv
import demo
OUT = Path(sys.argv[1])

def load_event(d):
    d = Path(d)
    return [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in sorted(d.glob("f*.png"))], json.load(open(d / "meta.json"))

# ---------- fig: drop sequence (every 2nd active frame) + segmentation steps
ev = P / "data/raw/t3_blue_speckled/20261216_162929_160_e00169"
raws, meta = load_event(ev)
bg = mv.Background(raws[0])
obs = mv.observe(raws, bg)
idx = [o.index for o in obs]
print("object frames", idx)
seq = [mv.to_bgr(raws[i]) for i in range(3, 13)]
tiles = []
for i, im in zip(range(3, 13), seq):
    t = cv2.resize(im, (500, 192))
    cv2.putText(t, f"frame {i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(t)
grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 8, 2)])
cv2.imwrite(str(OUT / "sequence.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

o = mv.first_pass(obs)[0]
frame = o.bgr
mask, shift = mv.object_mask(frame, bg)
diff = np.abs(frame.astype(np.int16) - bg.aligned(shift)).max(axis=2).astype(np.uint8)
fit = frame.copy()
cv2.drawContours(fit, [o.blob.contour], -1, (0, 255, 255), 2)
cv2.circle(fit, (int(o.cx), int(o.cy)), int(o.diam_px / 2), (0, 0, 255), 2)
cv2.circle(fit, (int(o.cx), int(o.cy)), 3, (0, 0, 255), -1)
crop = mv.crop_object(frame, o.cx, o.cy, o.diam_px)
def lab(im, s):
    im = im.copy() if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.putText(im, s, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return im
x0 = max(int(o.cx - 260), 0); x1 = min(x0 + 520, frame.shape[1]); x0 = x1 - 520
panel = [lab(mv.to_bgr(raws[0])[:, x0:x1], "a) background (empty pipe)"),
         lab(frame[:, x0:x1], "b) frame"),
         lab(cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)[:, x0:x1], "c) colour difference"),
         lab((mask * 255)[:, x0:x1], "d) mask after morphology"),
         lab(fit[:, x0:x1], f"e) outline + circle fit, d = {o.diam_px:.0f} px")]
cr = cv2.resize(crop, (384, 384))
cv2.putText(cr, "f) crop 224x224", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
row1 = np.hstack(panel[:3]); row2 = np.hstack(panel[3:] + [cv2.copyMakeBorder(cr, 0, 0, 0, 520 - 384, cv2.BORDER_CONSTANT, value=(255, 255, 255))])
cv2.imwrite(str(OUT / "segmentation.jpg"), np.vstack([row1, np.full((8, row1.shape[1], 3), 255, np.uint8), row2]), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("diam px", o.diam_px, "shift", shift)

# ---------- fig: one crop per type
man = [r for r in csv.DictReader(open(P / "data/dataset/manifest.csv")) if r["split"] == "test" and r["demo_frame"] == "1"]
per = {}
for r in man:
    per.setdefault(r["label"], r)
tiles = []
for lbl, r in sorted(per.items()):
    t = cv2.resize(cv2.imread(str(P / "data/dataset" / r["file"])), (200, 200))
    bar = np.full((30, 200, 3), 255, np.uint8)
    cv2.putText(bar, demo.nice_type(lbl), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(np.vstack([t, bar]))
cv2.imwrite(str(OUT / "types.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])

# ---------- fig: demo screen rebuilt from logged items of dry run 6
run = P / "results/live/live_20261218_212606"
rows = list(csv.DictReader(open(run / "inspection_log.csv")))
NUM = ["confidence", "foreign_score", "foreign_threshold", "colour_distance", "colour_threshold", "diameter_mm",
       "nominal_mm", "allowed_min_mm", "allowed_max_mm", "diameter_px"]
for r in rows:
    for k in NUM:
        if r[k] != "":
            r[k] = float(r[k])
nframes = {r["trial_id"]: int(r["n_frames_used"]) for r in rows}
def crops_of(tid):
    ev = cv2.imread(str(run / "evidence" / f"{tid}.jpg"))
    return [ev[:128, i * 128:(i + 1) * 128] for i in range(min(2, nframes[tid]))]
class G: pass
class I:
    def __init__(s, last_i): s.last_i = last_i
    def snapshot(s):
        upto = rows[:s.last_i + 1]
        t_last = upto[-1]["timestamp"]
        sup = [r for r in csv.DictReader(open(run / "suppressed.csv")) if r["timestamp"] <= t_last]
        return dict(recent=list(reversed(upto))[:8], last=(upto[-1], crops_of(upto[-1]["trial_id"])),
                    n_items=len(upto), suppressed={"ignored": len(sup)}, gt_counts={})
g = G(); g.armed = True; g.fps = 310.4; g.dropped = 0
g.latest = (raws[8], 0, True)
for name, i, live in (("screen_accept", 7, (raws[8], 0, True)), ("screen_foreign", 9, (raws[0], 0, False))):
    g.latest = live
    img = demo.render(g, I(i), "")
    img[384:428, 540:] = 30                       # status counters: lost frames were not logged -> redraw
    sup = I(i).snapshot()["suppressed"]["ignored"]
    demo.text(img, f"items {i + 1}   ignored (bounce/shake) {sup}   fps 310", (560, 384 + 28), 0.45, (200, 200, 200))
    cv2.imwrite(str(OUT / f"{name}.png"), img)

# ---------- evidence examples
import shutil
for t in ("T0008", "T0010"):
    shutil.copy(run / "evidence" / f"{t}.jpg", OUT / f"evidence_{t}.jpg")
shutil.copy(P / "data/fictional/examples_single.png", OUT / "fictional.png")
print("done")
