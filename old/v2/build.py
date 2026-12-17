"""Evaluate the v2 method on the lab data, then build and save the frozen model.

Input: work/frames.csv (from extract.py). Every physical marble is kept together (never
the same marble in training and test), as the brief asks for "samples not used to tune".

For both type rules (baseline = nearest type mean, final = k-nearest neighbours):
  1. split test : fit on main marbles 1+2, test on marble 3 (main) and on the test session
  2. cross-val  : leave-one-marble-out over ALL marbles (24 caliper marbles + 114 test marbles):
                  every drop is judged by a model that never saw that marble
Then for the final rule:
  3. foreign test without foreign objects: leave one TYPE out; its marbles play unknown objects
  4. final model: fit on everything, foreign limit from the cross-validation distances,
                  save model_v2.json + results/build_report.txt

    python build.py
"""
import collections
import csv
import os

import numpy as np

import model as M

HERE = os.path.dirname(os.path.abspath(__file__))
FOREIGN_MARGIN = 1.5   # foreign limit = this x the largest distance of an unseen known marble


def load_drops(path=os.path.join(HERE, "work", "frames.csv")):
    """frames.csv -> list of dicts (session, label, drop, marble, summary)."""
    by = collections.defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k not in ("session", "label", "drop"):
                    r[k] = v == "True" if v in ("True", "False") else float(v)
            by[(r["session"], r["label"], r["drop"])].append(r)
    drops = []
    for (ses, lb, d), frames in sorted(by.items()):
        s = M.summarise(frames)
        if s is not None:
            drops.append(dict(session=ses, label=lb, drop=d, marble=int(frames[0]["marble"]), s=s,
                              group=f"{lb}/m{int(frames[0]['marble'])}" if ses == "main" else f"test/{d}"))
    return drops


def as_fit(ds):
    return [(d["label"], d["marble"] if d["session"] == "main" else 0, d["s"]) for d in ds]


def table(title, ds, results, rep, dref_of):
    labels = sorted({d["label"] for d in ds})
    rep.append(f"\n=== {title}: {len(ds)} drops")
    ok = sum(r["pred_type"] == d["label"] for d, r in zip(ds, results))
    rep.append(f"correct type {ok}/{len(ds)} ({100 * ok / len(ds):.1f} %)")
    rep.append(f"  {'type':18s}   n  correct  wrong(as)               foreign  size-rej   diameter error % (mean, sd, min, max)")
    for lb in labels:
        idx = [i for i, d in enumerate(ds) if d["label"] == lb]
        rs = [results[i] for i in idx]
        wrong = collections.Counter(r["pred_type"][:2] for r in rs if r["pred_type"] not in (lb, "unknown"))
        err = np.array([(results[i]["diameter_mm"] / dref_of(ds[i]) - 1) * 100 for i in idx])
        rep.append(f"  {lb:18s} {len(rs):3d}  {sum(r['pred_type'] == lb for r in rs):5d}    {str(dict(wrong)):22s}"
                   f" {sum(r['decision'] == 'reject_foreign' for r in rs):5d}  {sum(r['decision'] == 'reject_size' for r in rs):6d}"
                   f"     {err.mean():+5.2f} {err.std():5.2f} {err.min():+6.2f} {err.max():+6.2f}")
    return ok


def leave_one_marble_out(drops, method="knn"):
    """Result + distance for every drop from a model fitted without its marble."""
    res = [None] * len(drops)
    for g in sorted({d["group"] for d in drops}):
        train = [d for d in drops if d["group"] != g]
        m = M.fit(as_fit(train), method)
        for i, d in enumerate(drops):
            if d["group"] == g:
                res[i] = M.decide(m, d["s"])
    return res


def main():
    drops = load_drops()
    dref, per_marble = M.caliper()
    by_marble = lambda d: per_marble[(d["label"], d["marble"])] if d["session"] == "main" else dref[d["label"]]
    rep = [f"v2 build report: {len(drops)} drops "
           f"(main {sum(d['session'] == 'main' for d in drops)}, test {sum(d['session'] == 'test' for d in drops)})",
           "diameter error: main drops vs that marble's own caliper value, test drops vs the type's d_ref"]
    tr = [d for d in drops if d["session"] == "main" and d["marble"] in (1, 2)]
    m3 = [d for d in drops if d["session"] == "main" and d["marble"] == 3]
    te = [d for d in drops if d["session"] == "test"]
    for method in ("nearest_mean", "knn"):
        rep.append(f"\n################ type rule: {method}")
        m = M.fit(as_fit(tr), method)                    # no foreign limit: type and size only
        table("1a. marbles 1+2 -> marble 3", m3, [M.decide(m, d["s"]) for d in m3], rep, by_marble)
        table("1b. marbles 1+2 -> test session", te, [M.decide(m, d["s"]) for d in te], rep, by_marble)
        cv = leave_one_marble_out(drops, method)
        table("2. leave-one-marble-out, all drops", drops, cv, rep, by_marble)
    dist = np.array([r["dist"] for r in cv])            # knn: distance to the nearest unseen-marble example
    worst = int(np.argmax(dist))
    limit = float(FOREIGN_MARGIN * dist.max())
    rep.append(f"nearest-example distance of unseen marbles: median {np.median(dist):.2f}, 99 % "
               f"{np.percentile(dist, 99):.2f}, max {dist.max():.2f} ({drops[worst]['session']}/{drops[worst]['drop']})"
               f" -> foreign limit {FOREIGN_MARGIN} x max = {limit:.2f}")

    # margins for Stage 3 (299 marbles of ONE type, zero false rejects allowed): unseen marbles
    rep.append("\nStage 3 margins (leave-one-marble-out, diameter vs the type's d_ref; larger margins = safer)")
    rep.append(f"  {'type':18s} diameter %: sd   min     max    | worst distance / limit | type errors")
    for lb in sorted(dref):
        idx = [i for i, d in enumerate(drops) if d["label"] == lb]
        dev = np.array([(cv[i]["diameter_mm"] / dref[lb] - 1) * 100 for i in idx])
        rep.append(f"  {lb:18s}         {dev.std():4.2f} {dev.min():+6.2f} {dev.max():+6.2f}  |   {max(cv[i]['dist'] for i in idx):.2f} / {limit:.2f}"
                   f"        | {sum(cv[i]['pred_type'] != lb for i in idx)}")

    # 3. foreign rule tested with a never-seen type (the hardest kind of foreign object: a similar marble)
    rep.append("\n3. leave-one-type-out: the left-out type plays an unknown (foreign) object")
    rates = []
    for lb in sorted(dref):
        known = [d for d in drops if d["label"] != lb]
        cvk = leave_one_marble_out(known)
        mk = M.fit(as_fit(known))
        mk["foreign_dist"] = FOREIGN_MARGIN * max(r["dist"] for r in cvk)
        res = [M.decide(mk, d["s"]) for d in drops if d["label"] == lb]
        rej = sum(r["decision"] == "reject_foreign" for r in res)
        rates.append(rej / len(res))
        taken = collections.Counter(r["pred_type"][:2] for r in res if r["decision"] != "reject_foreign")
        rep.append(f"  {lb:18s} rejected as foreign {rej:3d}/{len(res)}   otherwise taken for {dict(taken)}")
    rep.append(f"  mean: {100 * np.mean(rates):.0f} % of a never-seen marble type rejected")

    # 4. final model
    final = M.fit(as_fit(drops))
    final["foreign_dist"] = limit
    rep.append(f"\n4. final model ({final['method']}, k={final['k']}): all {len(drops)} drops, foreign limit "
               f"{limit:.2f} sigma, min circularity {final['min_circularity']:.3f}, min axis ratio {final['min_axis_ratio']:.3f}")
    rep.append(f"  {'type':18s} d_ref mm   allowed mm        px/mm")
    for lb, t in final["types"].items():
        rep.append(f"  {lb:18s} {t['d_ref_mm']:7.3f}   {0.9 * t['d_ref_mm']:6.3f}-{1.1 * t['d_ref_mm']:6.3f}   {t['px_per_mm']:6.3f}")
    M.save(final, os.path.join(HERE, "model_v2.json"))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "build_report.txt"), "w") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
