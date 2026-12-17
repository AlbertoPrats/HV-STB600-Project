"""v2 model: from the measured frames of one passage to the inspection decision.

The model is a plain table, saved as JSON (readable by hand):
  per type   : d_ref_mm (mean caliper diameter) and px_per_mm (size calibration of that type)
  examples   : the colour features of every training passage + its type (for k-NN)
  scaling    : mean and standard deviation of every feature (to put them in the same units)
  limits     : foreign-object distance limit, minimum roundness

Type:    k-nearest neighbours (k = 3): the 3 training passages with the most similar colour
         vote. Distances are in standard deviations of each feature, so every feature counts
         equally. (The first version used the nearest type MEAN; see the report: one mean per
         type cannot describe a type whose marbles differ, e.g. blue marbles with and
         without a yellow swirl.)
Foreign: the nearest training passage is still far away (> foreign_dist), or not round.
Size:    diameter_mm = ellipse minor axis (px) / px_per_mm of the predicted type;
         in tolerance if 0.90 * d_ref <= diameter <= 1.10 * d_ref (limits inclusive).
"""
import collections
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FEATURES = ["hue_cos", "hue_sin", "S", "V", "B", "G", "R", "V_std", "S_std"]
K = 3
CENTRE_Y = 605          # middle of the measuring band


def caliper():
    """d_ref per type (mean of all readings of its approved marbles) and the mean of every marble."""
    per_type, per_marble = collections.defaultdict(list), {}
    with open(os.path.join(ROOT, "reference_measurements.csv")) as f:
        for r in csv.DictReader(f):
            if r["approved_standard(yes/no)"].strip() == "yes":     # only approved marbles (brief)
                v = [float(r[k]) for k in ("d1_mm", "d2_mm", "d3_mm")]
                per_type[r["item_label"]] += v
                per_marble[(r["item_label"], int(r["marble_no"]))] = float(np.mean(v))
    return {k: float(np.mean(v)) for k, v in per_type.items()}, per_marble


def summarise(frames):
    """Per-frame results of ONE passage -> one summary (diameter in px, colour, roundness).
    Uses the complete objects in the measuring band; if there is none, the complete
    object nearest to the band centre."""
    full = [f for f in frames if f["complete"]]
    use = [f for f in full if f["mid"]] or sorted(full, key=lambda f: abs(f["cy"] - CENTRE_Y))[:1]
    if not use:
        return None
    s = {k: float(np.mean([f[k] for f in use])) for k in FEATURES}
    s["diam_px"] = float(np.median([f["ell_minor"] for f in use]))
    s["circularity"] = float(np.median([f["circularity"] for f in use]))
    s["axis_ratio"] = float(np.median([f["ell_minor"] / f["ell_major"] for f in use]))
    s["n_used"] = len(use)
    return s


def fit(drops, method="knn"):
    """drops: list of (label, marble_no, summary); marble_no > 0 only for the caliper-measured
    marbles, which are the only ones used for the size calibration."""
    dref, per_marble = caliper()
    X = np.array([[s[k] for k in FEATURES] for _, _, s in drops])
    model = dict(version="v2", method=method, features=FEATURES, k=K,
                 mean=X.mean(0).tolist(), std=X.std(0).tolist(),
                 examples=X.round(5).tolist(), example_labels=[lb for lb, _, _ in drops], types={})
    for lb in sorted({d[0] for d in drops}):
        cal = [s["diam_px"] / per_marble[(lb, m)] for l, m, s in drops if l == lb and m > 0]
        Xt = X[[i for i, d in enumerate(drops) if d[0] == lb]]
        model["types"][lb] = dict(d_ref_mm=dref[lb], px_per_mm=float(np.median(cal)),
                                  mean=Xt.mean(0).tolist(), std=Xt.std(0).tolist())   # for the baseline method
    # roundness seen on real marbles (lab 5 shape features), with some room
    model["min_circularity"] = float(min(s["circularity"] for _, _, s in drops)) - 0.05
    model["min_axis_ratio"] = float(min(s["axis_ratio"] for _, _, s in drops)) - 0.05
    model["foreign_dist"] = None   # set by build.py from marbles NOT used for fitting
    return model


def classify(model, s):
    """-> (type, distance in sigma to the nearest example / type mean)."""
    x = np.array([s[k] for k in model["features"]])
    if model["method"] == "nearest_mean":   # baseline: nearest type mean, in sigmas of that type
        d = {lb: float(np.sqrt(np.mean(((x - np.array(t["mean"])) / (np.array(t["std"]) + 1e-6)) ** 2)))
             for lb, t in model["types"].items()}
        lb = min(d, key=d.get)
        return lb, d[lb]
    mu, sd = np.array(model["mean"]), np.array(model["std"])
    Z = (np.array(model["examples"]) - mu) / sd
    dist = np.sqrt((((x - mu) / sd - Z) ** 2).mean(1))      # rms difference in sigmas, to every example
    near = np.argsort(dist)[:model["k"]]
    votes = collections.Counter(model["example_labels"][i] for i in near)
    lb = votes.most_common(1)[0][0]
    return lb, float(dist[near[0]])


def decide(model, s):
    """One inspection result (dict) for one passage summary s (None = nothing measurable)."""
    if s is None:
        return dict(pred_type="unknown", best_match="", dist=float("nan"), diameter_mm=float("nan"),
                    size_min_mm=float("nan"), size_max_mm=float("nan"), size_result="not measured",
                    foreign_result="foreign: no complete object", decision="reject_foreign")
    lb, dist = classify(model, s)
    t = model["types"][lb]
    diam = s["diam_px"] / t["px_per_mm"]
    lo, hi = 0.90 * t["d_ref_mm"], 1.10 * t["d_ref_mm"]
    size = "in_tolerance" if lo <= diam <= hi else ("oversize" if diam > hi else "undersize")
    why = []
    if model["foreign_dist"] is not None and dist > model["foreign_dist"]:
        why.append(f"colour {dist:.2f} sigma from every known marble (limit {model['foreign_dist']:.2f})")
    if s["circularity"] < model["min_circularity"] or s["axis_ratio"] < model["min_axis_ratio"]:
        why.append(f"not round (circularity {s['circularity']:.2f}, axis ratio {s['axis_ratio']:.2f})")
    out = dict(best_match=lb, dist=dist, diameter_mm=diam, size_min_mm=lo, size_max_mm=hi, size_result=size)
    if why:
        out.update(pred_type="unknown", foreign_result="foreign: " + "; ".join(why), decision="reject_foreign")
    else:
        out.update(pred_type=lb, foreign_result="known type",
                   decision="accept" if size == "in_tolerance" else "reject_size")
    return out


def save(model, path):
    with open(path, "w") as f:
        json.dump(model, f)


def load(path):
    with open(path) as f:
        return json.load(f)
