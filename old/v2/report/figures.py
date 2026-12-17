"""Figures (PNG) and numbers (numbers.json) for the v2 report. Run after extract.py, build.py
and the replay runs:   python report/figures.py
"""
import collections
import csv
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
sys.path.insert(0, V2)
os.chdir(V2)
import build  # noqa: E402
import model as M  # noqa: E402
import vision  # noqa: E402

OUT = os.path.join(HERE, "fig")
os.makedirs(OUT, exist_ok=True)
# validated default palette (dataviz skill), light surface
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#bdbdbd", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
SHORT = {"t1_clear_catseye": "t1 clear catseye", "t2_blue_solid": "t2 blue solid", "t3_blue_speckled": "t3 blue speckled",
         "t4_red_speckled": "t4 red speckled", "t5_teal_solid": "t5 teal solid", "t6_clear_orange": "t6 clear orange",
         "t7_white_line": "t7 white line", "t8_orange_swirl": "t8 orange swirl"}
N = {}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- data
drops = build.load_drops()
labels = sorted({d["label"] for d in drops})
dref, per_marble = M.caliper()
N["n_drops"] = len(drops)
N["n_main"] = sum(d["session"] == "main" for d in drops)
N["n_test"] = sum(d["session"] == "test" for d in drops)
N["n_marbles"] = len({d["group"] for d in drops})
N["caliper"] = {lb: dict(d_ref=dref[lb], marbles=[per_marble[(lb, k)] for k in (1, 2, 3)]) for lb in labels}

# ---------------------------------------------------------------- F1: one crop per type
fig, axes = plt.subplots(2, 8, figsize=(9, 2.6))
for j, lb in enumerate(labels):
    for i, ses in enumerate(("main", "test")):
        p = sorted(f for f in os.listdir(f"work/crops/{ses}/{lb}"))[3 if ses == "main" else 1]
        axes[i, j].imshow(cv2.cvtColor(cv2.imread(f"work/crops/{ses}/{lb}/{p}"), cv2.COLOR_BGR2RGB))
        axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
        for s in axes[i, j].spines.values():
            s.set_visible(False)
    axes[0, j].set_title(SHORT[lb].replace(" ", "\n", 1), fontsize=8, color=INK)
axes[0, 0].set_ylabel("caliper\nmarble", fontsize=8); axes[1, 0].set_ylabel("random\nmarble", fontsize=8)
save(fig, "f1_types.png")

# ---------------------------------------------------------------- F2: segmentation steps on one frame
d = "../data/main/drops/t6_clear_orange/t6_clear_orange_0010"
meta, frames = vision.load_drop(d)
bg = vision.background(frames)
res = vision.analyse(frames)
m = [r for r in res if r["mid"] and r["complete"]][0]
f = frames[m["i"]]
x0, x1 = 120, 680
y0 = int(max(0, m["cy"] - 280)); y1 = y0 + 560
diff = cv2.absdiff(f, bg).max(axis=2)
blur = cv2.GaussianBlur(diff, (15, 15), 0)
_, th = cv2.threshold(blur, vision.THRESH, 255, cv2.THRESH_BINARY)
op = cv2.morphologyEx(th, cv2.MORPH_OPEN, vision.DISK_OPEN)
cl = cv2.morphologyEx(op, cv2.MORPH_CLOSE, vision.DISK_CLOSE)
res_img = f.copy()
cnt = cv2.findContours(m["_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
cv2.drawContours(res_img, cnt, -1, (0, 220, 0), 3)
ell = cv2.fitEllipse(cnt[0])
cv2.ellipse(res_img, ell, (255, 120, 0), 2)
steps = [("1 frame\n(raw -> colour)", f), ("2 background\n(median, empty frames)", bg), ("3 difference\n|frame - bg|", diff),
         ("4 Gaussian 15x15 +\nthreshold 30", th), ("5 open (disk 9) +\nclose (disk 31)", cl),
         ("6 convex hull (green)\n+ fitted ellipse (blue)", res_img)]
fig, axes = plt.subplots(1, 6, figsize=(10.5, 3.0))
for ax, (t, im) in zip(axes, steps):
    im = im[y0:y1, x0:x1]
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap="gray")
    ax.set_title(t, fontsize=7.5, color=INK); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
save(fig, "f2_segmentation.png")
N["seg_example"] = dict(width=m["width"], height=m["height"], ell_minor=m["ell_minor"], ell_major=m["ell_major"],
                        circularity=m["circularity"])

# ---------------------------------------------------------------- F3: width vs position
fr = [r for r in csv.DictReader(open("work/frames.csv")) if r["complete"] == "True"]
med = {lb: np.median([float(r["ell_minor"]) for r in fr if r["label"] == lb and r["mid"] == "True"]) for lb in labels}
cy = np.array([float(r["cy"]) for r in fr]); rel = np.array([float(r["ell_minor"]) / med[r["label"]] for r in fr])
fig, ax = plt.subplots(figsize=(6.5, 2.6))
ax.axvspan(*vision.MID_BAND, color="#efefef", zorder=0)
ax.text(np.mean(vision.MID_BAND), 9.6, "measuring band (y 205-1005)", ha="center", color=INK2, fontsize=8)
ax.scatter(cy, rel * 100 - 100, s=4, color=BLUE, alpha=0.35, linewidths=0)
bins = np.arange(100, 1401, 100)
mids = [(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])]
meds = [np.median(rel[(cy >= a) & (cy < b)]) * 100 - 100 if np.any((cy >= a) & (cy < b)) else np.nan for a, b in zip(bins[:-1], bins[1:])]
ax.plot(mids, meds, color=INK, lw=2, label="median per 100 px")
ax.set_xlabel("marble centre y in the image (px, 0 = top)"); ax.set_ylabel("size vs type median (%)")
ax.set_ylim(-12, 11.5); ax.legend(frameon=False, loc="lower left")
save(fig, "f3_position.png")

# ---------------------------------------------------------------- threshold / size-measure comparison (table)
def cal_errors(path, measure):
    rows = [r for r in csv.DictReader(open(path)) if r["complete"] == "True" and r["mid"] == "True"]
    by = collections.defaultdict(list); info = {}
    for r in rows:
        by[(r["session"], r["drop"])].append(float(r[measure])); info[(r["session"], r["drop"])] = r
    w = {k: np.median(v) for k, v in by.items()}
    sc = {lb: np.median([w[k] / per_marble[(lb, int(info[k]["marble"]))] for k in w
                         if info[k]["session"] == "main" and info[k]["label"] == lb and info[k]["marble"] in "12"]) for lb in labels}
    g = np.median([w[k] / per_marble[(info[k]["label"], int(info[k]["marble"]))] for k in w
                   if info[k]["session"] == "main" and info[k]["marble"] in "12"])
    out = {}
    for name, S in (("type", sc), ("global", {lb: g for lb in labels})):
        e = np.array([(w[k] / S[info[k]["label"]] / dref[info[k]["label"]] - 1) * 100 for k in w if info[k]["session"] == "test"])
        out[name] = dict(sd=float(e.std()), lo=float(e.min()), hi=float(e.max()))
    out["px_per_mm"] = {lb: float(v) for lb, v in sc.items()}
    return out


N["threshold_study"] = {}
for tname, path in (("Otsu", "work/frames_otsu.csv"), ("fixed 20", "work/frames_T20.csv"),
                    ("fixed 30", "work/frames.csv"), ("fixed 45", "work/frames_T45.csv")):
    N["threshold_study"][tname] = {mname: cal_errors(path, mname) for mname in ("width", "ell_minor", "eq_diam")}

# ---------------------------------------------------------------- cross-validation, both rules
cvs = {meth: build.leave_one_marble_out(drops, meth) for meth in ("nearest_mean", "knn")}
split = {}
tr = [d for d in drops if d["session"] == "main" and d["marble"] in (1, 2)]
for meth in ("nearest_mean", "knn"):
    mm = M.fit(build.as_fit(tr), meth)
    split[meth] = {name: sum(M.decide(mm, d["s"])["pred_type"] == d["label"] for d in ds) for name, ds in
                   (("m3", [d for d in drops if d["session"] == "main" and d["marble"] == 3]),
                    ("test", [d for d in drops if d["session"] == "test"]))}
N["split"] = split
N["n_m3"] = sum(d["session"] == "main" and d["marble"] == 3 for d in drops)
N["lomo"] = {meth: sum(r["pred_type"] == d["label"] for d, r in zip(drops, cv)) for meth, cv in cvs.items()}
N["lomo_errors"] = {meth: [(d["session"] + "/" + d["drop"], r["pred_type"]) for d, r in zip(drops, cv) if r["pred_type"] != d["label"]]
                    for meth, cv in cvs.items()}

# F4: confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
for ax, (meth, title) in zip(axes, (("nearest_mean", "baseline: nearest type mean"), ("knn", "final: 3-nearest neighbours"))):
    C = np.zeros((8, 8), int)
    for d, r in zip(drops, cvs[meth]):
        C[labels.index(d["label"]), labels.index(r["best_match"])] += 1
    off = C.copy(); np.fill_diagonal(off, 0)
    ax.imshow(np.where(np.eye(8, dtype=bool), 0, off), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#84b9f3", "#1757ac"]), vmin=0, vmax=max(6, off.max()))
    for i in range(8):
        for j in range(8):
            if C[i, j]:
                ax.text(j, i, C[i, j], ha="center", va="center", fontsize=7.5,
                        color=INK2 if i == j else (INK if C[i, j] < 4 else "white"))
    ax.set_xticks(range(8)); ax.set_yticks(range(8))
    ax.set_xticklabels([lb[:2] for lb in labels]); ax.set_yticklabels([SHORT[lb] for lb in labels] if ax is axes[0] else [lb[:2] for lb in labels])
    ax.set_xlabel("predicted type"); ax.grid(False)
    ax.set_title(f"{title}\n{N['lomo'][meth]}/{len(drops)} correct", fontsize=9, color=INK)
axes[0].set_ylabel("true type")
save(fig, "f4_confusion.png")

# F5: diameters vs tolerance (unseen marbles, final rule)
fig, ax = plt.subplots(figsize=(6.8, 3.4))
for i, lb in enumerate(labels):
    y = 7 - i
    ax.add_patch(plt.Rectangle((0.9 * dref[lb], y - 0.35), 0.2 * dref[lb], 0.7, color="#efefef", zorder=0))
    ax.plot([dref[lb]] * 2, [y - 0.35, y + 0.35], color=INK2, lw=1)
    for ses, col, dy in (("main", BLUE, 0.12), ("test", ORANGE, -0.12)):
        v = [r["diameter_mm"] for d, r in zip(drops, cvs["knn"]) if d["label"] == lb and d["session"] == ses]
        ax.scatter(v, y + dy + np.random.default_rng(i).uniform(-0.07, 0.07, len(v)), s=6, color=col, linewidths=0,
                   label=None if i else ("caliper marbles (session main)" if ses == "main" else "random marbles (session test)"))
ax.set_yticks(range(8)); ax.set_yticklabels([SHORT[lb] for lb in labels[::-1]])
ax.set_xlabel("measured diameter (mm); grey = allowed range 0.90-1.10 x d_ref, line = d_ref")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, markerscale=2.5)
save(fig, "f5_diameters.png")

# F6: colour features, small multiples (hue angle vs saturation)
hue = {d["drop"] + d["session"]: np.degrees(np.arctan2(d["s"]["hue_sin"], d["s"]["hue_cos"])) % 360 for d in drops}
fig, axes = plt.subplots(2, 4, figsize=(9, 4.0), sharex=True, sharey=True)
allx = [hue[d["drop"] + d["session"]] for d in drops]; ally = [d["s"]["S"] for d in drops]
for ax, lb in zip(axes.ravel(), labels):
    ax.scatter(allx, ally, s=4, color=GREY, linewidths=0)
    mine = [d for d in drops if d["label"] == lb]
    ax.scatter([hue[d["drop"] + d["session"]] for d in mine], [d["s"]["S"] for d in mine], s=6, color=BLUE, linewidths=0)
    ax.set_title(SHORT[lb], fontsize=8.5, color=INK)
for ax in axes[1]:
    ax.set_xlabel("mean hue angle (deg, x2)")
for ax in axes[:, 0]:
    ax.set_ylabel("mean saturation")
save(fig, "f6_colour.png")

# ---------------------------------------------------------------- final model, replays, foreign distances
mdl = M.load("model_v2.json")
N["model"] = dict(foreign_dist=mdl["foreign_dist"], min_circ=mdl["min_circularity"], min_ratio=mdl["min_axis_ratio"],
                  px_per_mm={lb: t["px_per_mm"] for lb, t in mdl["types"].items()})
known_d = np.array([r["dist"] for r in cvs["knn"]])
syn = [r for r in csv.DictReader(open("runs/rehearsal/log.csv")) if r["ground_truth"] == "foreign"]
syn_d = np.array([float(r["distance"]) for r in syn])
fig, ax = plt.subplots(figsize=(6.5, 2.5))
b = np.logspace(-2.3, 0.6, 40)
ax.hist(known_d, bins=b, color=BLUE, label=f"known marbles, unseen (n={len(known_d)})")
ax.hist(syn_d, bins=b, color=ORANGE, label=f"simulated foreign objects (n={len(syn_d)})")
ax.axvline(mdl["foreign_dist"], color=INK, lw=1.5)
ax.text(mdl["foreign_dist"] * 1.05, ax.get_ylim()[1] * 0.85, f"foreign limit {mdl['foreign_dist']:.2f}", fontsize=8, color=INK)
ax.set_xscale("log"); ax.set_xlabel("distance to the nearest training marble (rms, in standard deviations)")
ax.set_ylabel("passages"); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, "f7_foreign.png")


def evaluation(run):
    rows = list(csv.DictReader(open(f"runs/{run}/log.csv")))
    n_drops = sum(len(json.load(open(f"runs/{run}/{p}"))["drops"]) for p in os.listdir(f"runs/{run}") if p.startswith("run_"))
    per = collections.defaultdict(collections.Counter)
    for r in rows:
        per[r["ground_truth"]][r["decision"]] += 1
        per[r["ground_truth"]]["n"] += 1
        per[r["ground_truth"]]["type_ok"] += r["pred_type"] == r["ground_truth"]
    ms = [float(r["processing_ms"]) for r in rows]
    return dict(n_drops=n_drops, n_results=len(rows), per={k: dict(v) for k, v in per.items()},
                ms_median=float(np.median(ms)), ms_max=float(max(ms)),
                text=open(f"runs/{run}/evaluation.txt").read())


N["rehearsal"] = evaluation("rehearsal")
N["replay_all"] = evaluation("replay_all")
N["build_report"] = open("results/build_report.txt").read()
with open(os.path.join(HERE, "numbers.json"), "w") as f:
    json.dump(N, f, indent=1, default=float)
print("figures in report/fig, numbers in report/numbers.json")
