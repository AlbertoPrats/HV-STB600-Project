"""Build (and evaluate) the frozen inspection model from the saved lab-day data.

Steps
  1. extract : run marble_vision.analyse_drop on every drop of dataset/drops.csv
               -> dataset/features.npz (drop width/height in px + features of every used frame)
  2. model   : - size calibration: one scale (px per mm) per marble type, from the
                 caliper-measured marbles of session main: median of (drop width in px /
                 caliper diameter of that marble). Per type, because the edge of a clear or
                 white marble is fainter than that of an opaque one, so the same marble size
                 gives a slightly smaller width in pixels.
               - type classifier: standardised features -> multinomial logistic regression
                 (a linear model: one weight per feature and type), applied to every used
                 frame; the probabilities of the frames of one drop are averaged.
               - foreign-object rule (no foreign objects were available to train on, so it is
                 an "open-set" rule: reject what does not look like ANY known type). Three scores:
                   z90  : 90th percentile over the features of |z|, where z = how many standard
                          deviations the feature is from the mean of the predicted type
                   knn  : mean distance to the 3 nearest training frames of the predicted type
                   1-p  : 1 - probability of the predicted type (unsure between types)
                 Each threshold = FOREIGN_MARGIN x the largest value seen on marbles that were
                 NOT in the training data (grouped cross-validation), so known marbles pass.
               - shape rule: height/width of the silhouette must be in the range seen on marbles.
  3. report  : grouped 5-fold cross-validation over all drops (all frames of one physical marble
               are always in the same fold, so every result is on unseen marbles), the
               3-marble-only protocol (train marbles 1-2, test on marble 3 + test session),
               and a leave-one-type-out test of the foreign rule.

    python train.py                # extract (if needed) + evaluate + fit and save the final model
    python train.py --extract      # force re-extraction of the features (after changing marble_vision.py)

Output: model/marble_model_v1.joblib (used by inspect_marbles.py), model/marble_model_v1_mainonly.joblib
(trained on session main only: for an honest replay of the test session), model/model_card.json
(readable: calibration table, thresholds, settings), results/train_report.txt.
"""
import argparse
import collections
import csv
import datetime
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import marble_vision as mv
from marble_io import read_json

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT_FILE = os.path.join(HERE, "dataset", "features.npz")
MODEL_VERSION = "marble_model_v1"
SETTINGS_VERSION = "camera_v1_final.pfs (764 us, 17 dB), ROI 192 124 408 1248, detector thresh 25"
KNN_K = 3             # neighbours averaged for the knn score
FOREIGN_MARGIN = 1.1  # foreign thresholds = this x the largest score of an unseen known marble
SCORES = ("z90", "knn", "unsure")


# ---------------------------------------------------------------- feature extraction
def _extract_one(row):
    meta = read_json(os.path.join(HERE, row["path"], "meta.json"))
    raws = [cv2.imread(os.path.join(HERE, row["path"], f["file"]), cv2.IMREAD_UNCHANGED) for f in meta["frames"]]
    res = mv.analyse_drop(raws, [f["bbox"] for f in meta["frames"]], [f["area"] == 0 for f in meta["frames"]],
                          meta.get("demosaic_as", "BayerRG8"))
    return dict(uid=row["uid"], width_px=res["width_px"], height_px=res["height_px"],
                n_used=len(res["used"]), note=res["note"],
                feats=np.array(res["feats"], np.float32).reshape(-1, len(mv.FEATURE_NAMES)))


def extract(drops):
    print(f"extracting features of {len(drops)} drops ...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as ex:
        res = list(ex.map(_extract_one, drops, chunksize=4))
    feats, fuid = [], []
    for r in res:
        feats.append(r["feats"])
        fuid += [r["uid"]] * len(r["feats"])
    np.savez_compressed(FEAT_FILE, uid=np.array([r["uid"] for r in res]),
                        width_px=np.array([r["width_px"] for r in res]),
                        height_px=np.array([r["height_px"] for r in res]),
                        n_used=np.array([r["n_used"] for r in res]),
                        note=np.array([r["note"] for r in res]),
                        feats=np.concatenate(feats), feat_uid=np.array(fuid))
    for r in res:
        if r["note"]:
            print(f"    {r['uid']}: {r['note']}")


def load_features():
    z = np.load(FEAT_FILE, allow_pickle=False)
    d = {str(u): dict(width_px=float(w), height_px=float(h), n_used=int(n), note=str(no))
         for u, w, h, n, no in zip(z["uid"], z["width_px"], z["height_px"], z["n_used"], z["note"])}
    fe = collections.defaultdict(list)
    for u, f in zip(z["feat_uid"], z["feats"]):
        fe[str(u)].append(f)
    for u in d:
        d[u]["feats"] = np.array(fe[u]).reshape(-1, len(mv.FEATURE_NAMES))
    return d


def caliper():
    """d_ref per type = mean of all caliper readings of its approved marbles; also per marble."""
    per_type, per_marble = collections.defaultdict(list), {}
    with open(os.path.join(HERE, "reference_measurements.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["approved_standard(yes/no)"].strip().lower() != "yes":
                continue  # only approved standard marbles define d_ref (brief)
            v = [float(r[k]) for k in ("d1_mm", "d2_mm", "d3_mm") if r[k]]
            per_type[r["item_label"]] += v
            per_marble[(r["item_label"], int(r["marble_no"]))] = float(np.mean(v))
    return {k: float(np.mean(v)) for k, v in per_type.items()}, per_marble


def marble_group(d):
    """Identity of the physical marble: main = type + caliper marble number, test = one marble per drop."""
    return d["label"] + "/m" + d["marble_no"] if d["session"] == "main" else d["uid"]


# ---------------------------------------------------------------- the model
class MarbleModel:
    """Everything that is frozen for the inspection: calibration, classifier and thresholds."""

    def fit(self, drops, F):
        self.version = MODEL_VERSION
        self.labels = sorted({d["label"] for d in drops})
        self.dref, per_marble = caliper()
        # size calibration (only drops of caliper-measured marbles, i.e. session main)
        self.px_per_mm = {}
        for lb in self.labels:
            r = [F[d["uid"]]["width_px"] / per_marble[(lb, int(d["marble_no"]))]
                 for d in drops if d["label"] == lb and d["session"] == "main"]
            self.px_per_mm[lb] = float(np.median(r))
        # classifier on single frames
        X = np.concatenate([F[d["uid"]]["feats"] for d in drops])
        y = np.concatenate([[self.labels.index(d["label"])] * len(F[d["uid"]]["feats"]) for d in drops])
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.clf = LogisticRegression(C=1.0, max_iter=5000).fit(Xs, y)
        # per-type statistics for the foreign-object scores
        K = len(self.labels)
        self.mu = np.array([Xs[y == k].mean(0) for k in range(K)])
        self.sd = np.array([Xs[y == k].std(0) + 0.05 for k in range(K)])  # +0.05: no division by ~0
        self.nn = [NearestNeighbors(n_neighbors=KNN_K).fit(Xs[y == k]) for k in range(K)]
        hw = [F[d["uid"]]["height_px"] / F[d["uid"]]["width_px"] for d in drops]
        self.hw_range = (float(np.min(hw)) - 0.10, float(np.max(hw)) + 0.15)
        self.thresholds = None  # set by set_thresholds()
        return self

    def scores(self, feats):
        """Type probabilities and the three foreign-object scores of one drop (its used frames)."""
        Xs = self.scaler.transform(np.asarray(feats, np.float32))
        p = self.clf.predict_proba(Xs).mean(0)  # average over the frames of the drop
        k = int(np.argmax(p))
        z = np.abs((Xs - self.mu[k]) / self.sd[k])
        return k, p, dict(z90=float(np.median(np.percentile(z, 90, axis=1))),
                          knn=float(np.median(self.nn[k].kneighbors(Xs)[0].mean(1))),
                          unsure=float(1 - p[k]))

    def predict(self, feats, width_px, height_px):
        """The inspection result of one drop (fields used by the inspection log)."""
        out = dict(pred_type="unknown", best_match="none", p_type=float("nan"), diameter_mm=float("nan"),
                   size_result="not measured", foreign_result="", decision="reject_foreign",
                   z90=float("nan"), knn=float("nan"), unsure=float("nan"), hw=float("nan"))
        if len(feats) == 0 or not width_px == width_px:
            out["foreign_result"] = "foreign: no complete object could be measured"
            return out
        k, p, sc = self.scores(feats)
        lb = self.labels[k]
        d_mm = width_px / self.px_per_mm[lb]
        hw = height_px / width_px
        out.update(best_match=lb, p_type=float(p[k]), diameter_mm=float(d_mm), hw=float(hw), **sc)
        lo, hi = 0.90 * self.dref[lb], 1.10 * self.dref[lb]  # tolerance limits are inclusive
        out["size_result"] = "in_tolerance" if lo <= d_mm <= hi else ("oversize" if d_mm > hi else "undersize")
        reasons = [f"{n} {sc[n]:.2f} > {self.thresholds[n]:.2f}" for n in SCORES
                   if self.thresholds and sc[n] > self.thresholds[n]]
        if not self.hw_range[0] <= hw <= self.hw_range[1]:
            reasons.append(f"shape h/w {hw:.2f} outside {self.hw_range[0]:.2f}..{self.hw_range[1]:.2f}")
        if reasons:
            out.update(foreign_result="foreign: " + "; ".join(reasons), decision="reject_foreign")
        else:
            out.update(foreign_result="known type", pred_type=lb,
                       decision="accept" if out["size_result"] == "in_tolerance" else "reject_size")
        return out

    def card(self):
        return dict(version=self.version, created=datetime.datetime.now().isoformat(timespec="seconds"),
                    settings=SETTINGS_VERSION, labels=self.labels,
                    calibration={lb: dict(d_ref_mm=round(self.dref[lb], 3), min_mm=round(0.9 * self.dref[lb], 3),
                                          max_mm=round(1.1 * self.dref[lb], 3),
                                          px_per_mm=round(self.px_per_mm[lb], 3)) for lb in self.labels},
                    classifier=f"StandardScaler + LogisticRegression (C=1), {len(mv.FEATURE_NAMES)} features "
                               "per frame, probabilities averaged over the used frames of a drop",
                    foreign_thresholds={k: round(v, 3) for k, v in self.thresholds.items()},
                    foreign_rule=f"reject if any score > threshold ({FOREIGN_MARGIN} x max on unseen known "
                                 f"marbles) or h/w outside {self.hw_range[0]:.2f}..{self.hw_range[1]:.2f}",
                    mid_band=list(mv.MID_BAND), diff_offset=mv.DIFF_OFFSET, features=mv.FEATURE_NAMES)


def out_of_fold(drops, F, folds=5, seed=0):
    """Grouped cross-validation: result for every drop from a model that never saw its marble."""
    y = [d["label"] for d in drops]
    g = [marble_group(d) for d in drops]
    res = {}
    for tri, tei in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g):
        m = MarbleModel().fit([drops[i] for i in tri], F)
        for i in tei:
            d = drops[i]
            res[d["uid"]] = m.predict(F[d["uid"]]["feats"], F[d["uid"]]["width_px"], F[d["uid"]]["height_px"])
    return res


def set_thresholds(model, oof):
    model.thresholds = {n: FOREIGN_MARGIN * max(r[n] for r in oof.values()) for n in SCORES}


def apply_thresholds(res, thresholds, hw_range):
    """Re-decide stored out-of-fold results with given thresholds (same rule as MarbleModel.predict)."""
    out = {}
    for u, r in res.items():
        r = dict(r)
        bad = any(r[n] > thresholds[n] for n in SCORES) or not hw_range[0] <= r["hw"] <= hw_range[1]
        r["decision"] = "reject_foreign" if bad else ("accept" if r["size_result"] == "in_tolerance" else "reject_size")
        r["pred_type"] = "unknown" if bad else r["best_match"]
        out[u] = r
    return out


# ---------------------------------------------------------------- reporting
def report_block(title, drops, res, labels, rep, marble_ref=None):
    dref = caliper()[0]
    conf = np.zeros((len(labels), len(labels) + 1), int)
    err, dec = collections.defaultdict(list), collections.Counter()
    for d in drops:
        r = res[d["uid"]]
        conf[labels.index(d["label"]), labels.index(r["best_match"]) if r["pred_type"] != "unknown" else -1] += 1
        ref = marble_ref[(d["label"], int(d["marble_no"]))] if (marble_ref and d["session"] == "main") else dref[d["label"]]
        err[d["label"]].append((r["diameter_mm"] / ref - 1) * 100)
        dec[(d["label"], r["decision"])] += 1
    n_ok = np.trace(conf[:, :-1])
    rep.append(f"\n=== {title}: {len(drops)} drops, correct type {n_ok}/{len(drops)} "
               f"({n_ok / len(drops) * 100:.1f} %), rejected as foreign {conf[:, -1].sum()}")
    rep.append("confusion (rows = true type, columns = predicted, last column = rejected as foreign)")
    rep.append("        " + " ".join(f"{lb[:3]:>4}" for lb in labels) + "  for")
    for i, lb in enumerate(labels):
        rep.append(f"  {lb[:3]}   " + " ".join(f"{v:4d}" for v in conf[i]))
    rep.append("diameter error % (main: vs that marble's caliper value, test: vs the type's d_ref)"
               if marble_ref else "diameter error % vs the type's d_ref")
    rep.append(f"  {'type':18s}  mean    sd     min     max   decisions")
    for lb in labels:
        e = np.array(err[lb])
        rep.append(f"  {lb:18s} {e.mean():+5.2f} {e.std():5.2f} {e.min():+7.2f} {e.max():+7.2f}   "
                   + ", ".join(f"{k[1]} {v}" for k, v in sorted(dec.items()) if k[0] == lb))


def leave_one_type_out(drops, F, rep):
    """Foreign-object test without foreign objects: for each type T, build the whole model
    (thresholds included) WITHOUT T, then count how many drops of T are rejected as foreign."""
    rep.append("\n=== leave-one-type-out test of the foreign rule (the left-out type plays an unknown object)")
    rates = []
    for lb in sorted({d["label"] for d in drops}):
        known = [d for d in drops if d["label"] != lb]
        unk = [d for d in drops if d["label"] == lb]
        m = MarbleModel().fit(known, F)
        set_thresholds(m, out_of_fold(known, F))
        res = [m.predict(F[d["uid"]]["feats"], F[d["uid"]]["width_px"], F[d["uid"]]["height_px"]) for d in unk]
        rej = sum(r["decision"] == "reject_foreign" for r in res)
        acc = collections.Counter(r["best_match"][:2] for r in res if r["decision"] != "reject_foreign")
        rates.append(rej / len(unk))
        rep.append(f"  {lb:18s} rejected {rej:3d}/{len(unk)} ({rej / len(unk) * 100:3.0f} %)   "
                   f"otherwise taken for: {dict(acc)}")
    rep.append(f"  mean rejection of a never-seen type: {np.mean(rates) * 100:.0f} % "
               "(a marble of a similar type is the hardest possible foreign object)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true", help="re-extract the features even if they exist")
    ap.add_argument("--no-loto", action="store_true", help="skip the slow leave-one-type-out test")
    args = ap.parse_args()
    with open(os.path.join(HERE, "dataset", "drops.csv")) as fh:
        drops = list(csv.DictReader(fh))
    if args.extract or not os.path.exists(FEAT_FILE):
        extract(drops)
    F = load_features()
    skipped = [d["uid"] for d in drops if F[d["uid"]]["n_used"] == 0]
    drops = [d for d in drops if F[d["uid"]]["n_used"] > 0]
    labels = sorted({d["label"] for d in drops})
    tr = [d for d in drops if d["split"] == "train"]
    va = [d for d in drops if d["split"] == "val"]
    te = [d for d in drops if d["split"] == "test"]
    marble_ref = caliper()[1]
    os.makedirs(os.path.join(HERE, "model"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    rep = [f"train.py report {datetime.datetime.now():%Y-%m-%d %H:%M}   model {MODEL_VERSION}",
           f"drops: {len(drops)} usable (main {len(tr) + len(va)}, test session {len(te)}); "
           f"without a measurable frame: {skipped or 'none'}"]

    # A) grouped 5-fold cross-validation over ALL drops, thresholds from the same out-of-fold scores
    oof = out_of_fold(drops, F)
    thr = {n: FOREIGN_MARGIN * max(r[n] for r in oof.values()) for n in SCORES}
    hw = [F[d["uid"]]["height_px"] / F[d["uid"]]["width_px"] for d in drops]
    oof_dec = apply_thresholds(oof, thr, (min(hw) - 0.10, max(hw) + 0.15))
    report_block("A. grouped 5-fold CV, all drops (every result on a marble the model never saw)",
                 drops, oof_dec, labels, rep, marble_ref)
    report_block("A'. the same, test-session drops only", te, oof_dec, labels, rep, marble_ref)
    # Stage 3 needs ZERO false rejects in 299 new marbles of one type: how far is each type from
    # its limits? (diameter vs the +-10 % limits, scores vs the foreign thresholds; unseen marbles)
    dref = caliper()[0]
    rep.append("\n=== margins per type for Stage 3 (grouped CV, unseen marbles; larger = safer)")
    rep.append(f"  {'type':18s} diam. dev. from d_ref %       worst z90 / thr   worst knn / thr   lowest p_type")
    for lb in labels:
        rr = [oof[d["uid"]] for d in drops if d["label"] == lb]
        dev = np.array([(r["diameter_mm"] / dref[lb] - 1) * 100 for r in rr])
        rep.append(f"  {lb:18s} sd {dev.std():4.2f}  range {dev.min():+6.2f} .. {dev.max():+6.2f}    "
                   f"{max(r['z90'] for r in rr):5.2f} / {thr['z90']:.2f}     {max(r['knn'] for r in rr):6.1f} / "
                   f"{thr['knn']:.1f}     {min(r['p_type'] for r in rr):.3f}")

    # B) only 2 marbles per type for training (the original split): marble 3 and the test session
    m = MarbleModel().fit(tr, F)
    set_thresholds(m, out_of_fold(tr, F))
    resB = {d["uid"]: m.predict(F[d["uid"]]["feats"], F[d["uid"]]["width_px"], F[d["uid"]]["height_px"])
            for d in va + te}
    report_block("B. trained on main marbles 1-2 only -> marble 3", va, resB, labels, rep, marble_ref)
    report_block("B. trained on main marbles 1-2 only -> test session", te, resB, labels, rep)

    if not args.no_loto:
        leave_one_type_out(drops, F, rep)

    # Model for an honest offline replay of the test session: trained on session main only
    mo = MarbleModel().fit(tr + va, F)
    mo.version = MODEL_VERSION + "_mainonly"
    set_thresholds(mo, out_of_fold(tr + va, F))
    joblib.dump(mo, os.path.join(HERE, "model", MODEL_VERSION + "_mainonly.joblib"))

    # Final frozen model: everything (main + test session), thresholds from the CV scores of A
    final = MarbleModel().fit(drops, F)
    final.thresholds = thr
    card = final.card()
    rep.append(f"\n[final model {MODEL_VERSION}: trained on all {len(drops)} drops; foreign thresholds "
               + ", ".join(f"{k} {v:.3f}" for k, v in thr.items())
               + f"; h/w range {final.hw_range[0]:.2f}..{final.hw_range[1]:.2f}]")
    rep.append("calibration table (d_ref = mean of the 9 caliper readings of the 3 approved marbles):")
    for lb, c in card["calibration"].items():
        rep.append(f"  {lb:18s} d_ref {c['d_ref_mm']:6.3f} mm   allowed {c['min_mm']:6.3f} .. {c['max_mm']:6.3f} mm"
                   f"   scale {c['px_per_mm']:6.3f} px/mm")
    joblib.dump(final, os.path.join(HERE, "model", MODEL_VERSION + ".joblib"))
    with open(os.path.join(HERE, "model", "model_card.json"), "w") as fh:
        json.dump(card, fh, indent=2)
    with open(os.path.join(HERE, "results", "train_report.txt"), "w") as fh:
        fh.write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nsaved model/{MODEL_VERSION}.joblib, model/model_card.json, results/train_report.txt")


if __name__ == "__main__":
    import train  # run as module "train", so the saved model refers to train.MarbleModel (loadable by inspect_marbles.py)
    train.main()
