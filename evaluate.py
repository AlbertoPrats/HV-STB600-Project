"""Evaluate an inspection log (runs/<run>/inspection_log.csv) against its ground truth.

The ground truth column is written by inspect_marbles.py but never used by the analysis;
this script is the only place where it is compared with the results.

Expected decision per ground truth:
    one of the 8 types (approved, in tolerance) -> accept, with that type
    oversize                                    -> reject_size
    foreign                                     -> reject_foreign
Error types are counted separately (Stage 2): wrong type, false reject (size / foreign),
false accept (oversize / foreign accepted), foreign rejected only for size, and
missed / duplicate passages (number of trials vs the number of objects dropped).

    python evaluate.py runs/stage1                     # expected count from the replay list, if any
    python evaluate.py runs/stage1 --expected 80       # live: number of objects that were dropped
    python evaluate.py runs/stage3 --stage3 t5_teal_solid
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np


def expected_decision(gt):
    return {"oversize": "reject_size", "foreign": "reject_foreign"}.get(gt, "accept")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder (with inspection_log.csv)")
    ap.add_argument("--expected", type=int, default=None, help="objects dropped (for missed / duplicates)")
    ap.add_argument("--stage3", default=None, help="type used for the 299-item test")
    args = ap.parse_args()

    with open(os.path.join(args.run, "inspection_log.csv")) as fh:
        rows = list(csv.DictReader(fh))
    if args.expected is None:  # replay: the run file lists the replayed drops
        runs = sorted(glob.glob(os.path.join(args.run, "run_*.json")))
        n = 0
        for r in runs:
            with open(r) as fh:
                n += len(json.load(fh).get("replay_drops") or [])
        args.expected = n or None
    out = [f"evaluation of {args.run}: {len(rows)} trials"]

    # ---- one result per passage
    if args.expected is not None:
        diff = len(rows) - args.expected
        out.append(f"objects dropped {args.expected}, results {len(rows)}: "
                   + ("OK, exactly one result per object" if diff == 0 else
                      f"{-diff} MISSED" if diff < 0 else f"{diff} DUPLICATE/EXTRA results"))
        srcs = collections.Counter(r["source"] for r in rows if r["source"] not in ("", "live"))
        dups = {s: c for s, c in srcs.items() if c > 1}
        if dups:
            out.append(f"  replayed drops with more than one result: {dups}")
    no_gt = [r for r in rows if not r["ground_truth"]]
    if no_gt:
        out.append(f"trials without ground truth (not evaluated): {len(no_gt)}")
    rows = [r for r in rows if r["ground_truth"]]

    # ---- per ground-truth class
    errs = collections.Counter()
    per = collections.defaultdict(lambda: collections.Counter())
    examples = collections.defaultdict(list)
    for r in rows:
        gt, dec, pred = r["ground_truth"], r["decision"], r["pred_type"]
        exp = expected_decision(gt)
        c = per[gt]
        c["n"] += 1
        known = exp == "accept"
        if known:
            c["type_ok"] += pred == gt
            if dec == "accept" and pred != gt:
                e = "wrong type (accepted as another type)"
            elif dec == "reject_size":
                e = "false reject: out of size" + ("" if pred == gt else " (and wrong type)")
            elif dec == "reject_foreign":
                e = "false reject: foreign"
            else:
                e = None
        elif gt == "oversize":
            e = {"accept": "false accept: oversize accepted",
                 "reject_foreign": "oversize rejected as foreign (still rejected)"}.get(dec)
        else:
            e = {"accept": "false accept: foreign accepted",
                 "reject_size": "foreign rejected as out of size (still rejected)"}.get(dec)
        if e:
            errs[e] += 1
            c["errors"] += 1
            examples[e].append(f"{r['trial_id']} ({gt} -> {pred}, {r['diameter_mm']} mm, {r['decision']})")
        c[dec] += 1
    out.append("\nper ground truth:   n  type-correct  accept  reject_size  reject_foreign  errors   diameter mm (mean +- sd)")
    for gt in sorted(per):
        c = per[gt]
        d = [float(r["diameter_mm"]) for r in rows if r["ground_truth"] == gt and r["diameter_mm"] != "nan"]
        tc = f"{c['type_ok']:4d}" if expected_decision(gt) == "accept" else "   -"
        out.append(f"  {gt:18s} {c['n']:3d}     {tc}     {c['accept']:4d}     {c['reject_size']:4d}        "
                   f"{c['reject_foreign']:4d}       {c['errors']:3d}    "
                   + (f"{np.mean(d):6.2f} +- {np.std(d):4.2f}" if d else ""))
    out.append("\nerrors by type:" + ("  none" if not errs else ""))
    for e, n in errs.most_common():
        out.append(f"  {e}: {n}")
        for x in examples[e][:10]:
            out.append(f"      {x}")
    known = [r for r in rows if expected_decision(r["ground_truth"]) == "accept"]
    if known:
        ok = sum(r["pred_type"] == r["ground_truth"] for r in known)
        out.append(f"\nStage 1 criterion (correct type for every known marble): {ok}/{len(known)} "
                   + ("PASS" if ok == len(known) and (args.expected is None or args.expected == len(rows)) else "FAIL"))
    stage2_bad = sum(n for e, n in errs.items() if "still rejected" not in e)
    out.append(f"Stage 2 criterion (every decision right): {len(rows) - stage2_bad}/{len(rows)} "
               + ("PASS" if stage2_bad == 0 else "FAIL"))
    ms = [float(r["processing_ms"]) for r in rows]
    if ms:
        out.append(f"processing time per object: median {np.median(ms):.0f} ms, max {np.max(ms):.0f} ms")
    if args.stage3:
        s3 = [r for r in rows if r["ground_truth"] == args.stage3]
        fr = sum(r["decision"] != "accept" for r in s3)
        n = len(s3)
        bound = 1 - 0.05 ** (1 / n) if n and fr == 0 else float("nan")
        out.append(f"\nStage 3 ({args.stage3}): {n} trials, false rejects {fr}"
                   + (f" -> one-sided 95 % upper bound of the false-reject rate {bound * 100:.2f} %"
                      if fr == 0 and n else "") + ("  PASS" if fr == 0 and n >= 299 else "  (needs 299 and 0 false rejects)"))
    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.run, "evaluation.txt"), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
