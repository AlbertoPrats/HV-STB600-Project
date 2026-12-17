"""Compare an inspection log with its ground truth (the only place where they meet).

Expected decision: one of the 8 types -> accept with that type, oversize -> reject_size,
foreign -> reject_foreign. Errors are counted per kind (Stage 2 asks for them separately).

    python evaluate.py runs/rehearsal                 # replay: number of drops read from the run file
    python evaluate.py runs/stage1 --dropped 80       # live: how many objects were dropped
    python evaluate.py runs/stage3 --stage3 t8_orange_swirl
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--dropped", type=int, help="number of objects dropped (live runs)")
    ap.add_argument("--stage3", help="type used for the 299-marble test")
    a = ap.parse_args()
    with open(os.path.join(a.run, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    if a.dropped is None:                       # replay: the run file lists the replayed drops
        a.dropped = sum(len(json.load(open(p))["drops"] or []) for p in glob.glob(os.path.join(a.run, "run_*.json"))) or None
    out = [f"evaluation of {a.run}: {len(rows)} results"]
    if a.dropped:
        d = len(rows) - a.dropped
        out.append(f"objects dropped {a.dropped} -> results {len(rows)}: "
                   + ("one result per object, nothing missed, no duplicates" if d == 0 else
                      f"{-d} MISSED" if d < 0 else f"{d} DUPLICATES"))
    errors, per = collections.Counter(), collections.defaultdict(collections.Counter)
    for r in rows:
        gt, dec, pred = r["ground_truth"], r["decision"], r["pred_type"]
        if not gt:
            continue
        c = per[gt]
        c["n"] += 1
        c[dec] += 1
        if gt == "oversize":
            e = {"accept": "oversize accepted", "reject_foreign": "oversize rejected as foreign"}.get(dec)
        elif gt == "foreign":
            e = {"accept": "foreign accepted", "reject_size": "foreign rejected as out of size"}.get(dec)
        else:
            c["type_ok"] += pred == gt
            e = ("in-tolerance marble rejected as foreign" if dec == "reject_foreign" else
                 "in-tolerance marble rejected as out of size" if dec == "reject_size" else
                 f"wrong type ({gt[:2]} -> {pred[:2]})" if pred != gt else None)
        if e:
            errors[e] += 1
            c["errors"] += 1
    out.append(f"\n{'ground truth':18s}   n  type ok  accept  size-rej  foreign-rej  errors  diameter mm")
    for gt in sorted(per):
        c = per[gt]
        dm = [float(r["diameter_mm"]) for r in rows if r["ground_truth"] == gt and r["diameter_mm"] != "nan"]
        ok = f"{c['type_ok']:7d}" if gt not in ("oversize", "foreign") else "      -"
        out.append(f"{gt:18s} {c['n']:3d}  {ok}  {c['accept']:6d}  {c['reject_size']:8d}  {c['reject_foreign']:11d}"
                   f"  {c['errors']:6d}  {np.mean(dm):5.2f} +- {np.std(dm):4.2f}")
    out.append("\nerrors by kind:" + ("" if errors else " none"))
    out += [f"  {k}: {v}" for k, v in errors.most_common()]
    known = [r for r in rows if r["ground_truth"] not in ("", "oversize", "foreign")]
    counts_ok = not a.dropped or len(rows) == a.dropped
    n_ok = sum(r["pred_type"] == r["ground_truth"] for r in known)
    out.append(f"\nStage 1 (one result per drop, correct type): {n_ok}/{len(known)} "
               + ("PASS" if n_ok == len(known) and counts_ok else "FAIL"))
    hard = sum(v for k, v in errors.items() if k not in ("oversize rejected as foreign", "foreign rejected as out of size"))
    out.append(f"Stage 2 (every accept/reject right): {len(rows) - hard}/{len(rows)} "
               + ("PASS" if hard == 0 and counts_ok else "FAIL")
               + "   (a reject for the 'other' reason still counts as a correct reject)")
    ms = [float(r["processing_ms"]) for r in rows]
    out.append(f"processing time per object: median {np.median(ms):.0f} ms, max {max(ms):.0f} ms")
    if a.stage3:
        s3 = [r for r in rows if r["ground_truth"] == a.stage3]
        fr = sum(r["decision"] != "accept" for r in s3)
        out.append(f"Stage 3 ({a.stage3}): {len(s3)} items, {fr} false rejects"
                   + (f" -> 95 % upper bound of the false-reject rate {100 * (1 - 0.05 ** (1 / len(s3))):.2f} %"
                      if s3 and fr == 0 else ""))
    text = "\n".join(out)
    print(text)
    with open(os.path.join(a.run, "evaluation.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
