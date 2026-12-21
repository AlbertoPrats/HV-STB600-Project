"""Fictional marbles: modified versions of the 8 real types, to test the foreign check.

Every fictional marble is made from the crops of a real TEST-split drop (the
crops demo.py would use), so the classifier has never seen the source drop.
Only the marble is modified: a feathered disk mask (the marble is 0.40 x the
crop, scale-normalised) blends the modified marble into the untouched
background. Size is not changed, so each decision is ACCEPT (taken for a known
type) or REJECT_FOREIGN.

Families (variant names in the results)
    original          unmodified (control: should all be accepted)
    hue+N             hue rotated by N degrees (20 = slight shade change,
                      180 = opposite colour)
    grey, sat x0.5, sat x1.6        saturation: greyscale / washed out / vivid
    dark x0.6, light x1.35          brightness of the marble
    swap BRG, swap GBR              colour channels swapped
    half A|B          two-tone: left half of type A, right half of type B
    blend A+B         50/50 mix of type A and type B

Output: data/fictional/
    results.csv       one row per fictional item (family, variant, source type,
                      predicted type, confidence, CNN score, colour distance,
                      decision, reasons)
    summary.txt       acceptance rate per variant and source type
    examples_*.png    what the fictional marbles look like

Usage
    ~/uni/STB600/STB600/bin/python dataset_tools/fictional_marbles.py [--examples-only]
"""

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inspection"))
DATASET = ROOT / "data/dataset"
OUT = ROOT / "data/fictional"
SIZE = 224
HYBRID_DROPS = 4                  # drops per type pair for the hybrids

# feathered disk = the marble (radius 0.40 x crop), soft 4-px edge
_yy, _xx = np.mgrid[:SIZE, :SIZE]
_r = np.sqrt((_xx - (SIZE - 1) / 2) ** 2 + (_yy - (SIZE - 1) / 2) ** 2)
ALPHA = np.clip((0.40 * SIZE + 2 - _r) / 4, 0, 1)[..., None].astype(np.float32)


def in_marble(orig, modified):
    """Put the modified marble back on the original background."""
    return (ALPHA * modified.astype(np.float32) + (1 - ALPHA) * orig.astype(np.float32)).astype(np.uint8)


def hsv_edit(bgr, dh=0, s_mul=1.0, v_mul=1.0):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + dh) % 180                     # OpenCV hue: 0-180 = 0-360 deg
    hsv[..., 1] = np.clip(hsv[..., 1] * s_mul, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * v_mul, 0, 255)
    return in_marble(bgr, cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR))


SINGLE = {"original": lambda c: c}
for deg in (20, 40, 60, 90, 120, 180, 240, 270, 300, 320, 340):
    SINGLE[f"hue+{deg}"] = (lambda d: lambda c: hsv_edit(c, dh=d / 2))(deg)
SINGLE.update({
    "grey": lambda c: hsv_edit(c, s_mul=0.0),
    "sat x0.5": lambda c: hsv_edit(c, s_mul=0.5),
    "sat x1.6": lambda c: hsv_edit(c, s_mul=1.6),
    "dark x0.6": lambda c: hsv_edit(c, v_mul=0.6),
    "light x1.35": lambda c: hsv_edit(c, v_mul=1.35),
    "swap BRG": lambda c: in_marble(c, c[..., [1, 2, 0]]),
    "swap GBR": lambda c: in_marble(c, c[..., [2, 0, 1]]),
})


def family(variant):
    return variant.split()[0].split("+")[0] if not variant.startswith(("half", "blend")) else variant.split()[0]


def half(a, b):
    m = a.copy()
    m[:, SIZE // 2:] = b[:, SIZE // 2:]
    return in_marble(a, m)


def blend(a, b):
    return in_marble(a, ((a.astype(np.float32) + b.astype(np.float32)) / 2).astype(np.uint8))


def test_drops():
    g = defaultdict(list)
    for r in csv.DictReader(open(DATASET / "manifest.csv")):
        if r["split"] == "test" and r["demo_frame"] == "1":
            g[(r["label"], r["session"], r["event"])].append(DATASET / r["file"])
    drops = defaultdict(list)                                   # type -> list of crop lists
    for (label, _, _), files in sorted(g.items()):
        drops[label].append([cv2.imread(str(f)) for f in files])
    return drops


def short(label):
    return label.split("_")[0]


def examples(drops):
    OUT.mkdir(parents=True, exist_ok=True)
    types = sorted(drops)
    rows = []
    for t in types:
        c = drops[t][0][0]
        rows.append(np.hstack([cv2.resize(f(c), (96, 96)) for f in SINGLE.values()]))
    img = np.vstack(rows)
    head = np.full((22, img.shape[1], 3), 30, np.uint8)
    for i, name in enumerate(SINGLE):
        cv2.putText(head, name, (i * 96 + 3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "examples_single.png"), np.vstack([head, img]))
    pairs = list(itertools.combinations(types, 2))[:14]
    tiles = []
    for a, b in pairs:
        ca, cb = drops[a][0][0], drops[b][0][0]
        tiles.append(np.hstack([cv2.resize(x, (96, 96)) for x in (ca, cb, half(ca, cb), blend(ca, cb))]))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(OUT / "examples_hybrids.png"), grid)
    print(f"examples -> {OUT}/examples_single.png, examples_hybrids.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples-only", action="store_true")
    args = ap.parse_args()
    drops = test_drops()
    examples(drops)
    if args.examples_only:
        return
    import cnn
    clf = cnn.load()
    rows = []

    def run(variant, src, crops):
        r = clf.classify(crops)
        rows.append(dict(family=family(variant), variant=variant, source=src, predicted=r["type"],
                         confidence=round(r["confidence"], 4), cnn_score=round(r["ood_score"], 3),
                         cnn_threshold=r["foreign_rel_threshold"],
                         colour_distance=round(r["colour_distance"], 3),
                         colour_threshold=round(r["colour_threshold"], 3),
                         decision="REJECT_FOREIGN" if r["foreign"] else "ACCEPT", reasons=r["reason"]))

    for i, (variant, f) in enumerate(SINGLE.items()):
        for t, ds in drops.items():
            for crops in ds:
                run(variant, t, [f(c) for c in crops])
        print(f"  {variant:12} done ({i + 1}/{len(SINGLE)})", flush=True)
    for a, b in itertools.combinations(sorted(drops), 2):
        for da, db in list(zip(drops[a], drops[b]))[:HYBRID_DROPS]:
            n = min(len(da), len(db))
            run(f"half {short(a)}|{short(b)}", f"{short(a)}+{short(b)}", [half(x, y) for x, y in zip(da[:n], db[:n])])
            run(f"blend {short(a)}+{short(b)}", f"{short(a)}+{short(b)}", [blend(x, y) for x, y in zip(da[:n], db[:n])])
    print("  hybrids done", flush=True)

    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- summary: % accepted per variant x source type
    types = sorted(drops)
    L = [f"Fictional marbles vs model {clf.version}",
         f"CNN threshold {clf.foreign_rel_threshold}, colour thresholds per type (cnn.py), test-split drops",
         "", "% ACCEPTED (lower = better, except 'original' which should be 100 %)", "",
         f"{'variant':13}" + "".join(f"{short(t):>6}" for t in types) + f"{'all':>7}   caught by (CNN / colour / both)"]
    for variant in SINGLE:
        rs = [r for r in rows if r["variant"] == variant]
        cells = []
        for t in types:
            x = [r for r in rs if r["source"] == t]
            cells.append(f"{100 * sum(r['decision'] == 'ACCEPT' for r in x) / len(x):6.0f}")
        rej = [r for r in rs if r["decision"] == "REJECT_FOREIGN"]
        by = (sum("CNN" in r["reasons"] and "colour" not in r["reasons"] for r in rej),
              sum("colour" in r["reasons"] and "CNN" not in r["reasons"] for r in rej),
              sum("CNN" in r["reasons"] and "colour" in r["reasons"] for r in rej))
        L.append(f"{variant:13}" + "".join(cells)
                 + f"{100 * sum(r['decision'] == 'ACCEPT' for r in rs) / len(rs):7.0f}   {by[0]} / {by[1]} / {by[2]}")
    L += ["", "HYBRIDS (all 28 type pairs, %d drops each)" % HYBRID_DROPS]
    for kind in ("half", "blend"):
        rs = [r for r in rows if r["family"] == kind]
        acc = [r for r in rs if r["decision"] == "ACCEPT"]
        L.append(f"{kind:13} accepted {len(acc)}/{len(rs)} ({100 * len(acc) / len(rs):.0f} %)"
                 + (": " + ", ".join(sorted({r['variant'].split()[1] + '->' + short(r['predicted'])
                                             for r in acc})) if acc else ""))
    fict = [r for r in rows if r["variant"] != "original"]
    L += ["", f"ALL fictional: {len(fict)} items, accepted {sum(r['decision'] == 'ACCEPT' for r in fict)} "
              f"({100 * sum(r['decision'] == 'ACCEPT' for r in fict) / len(fict):.1f} %)"]
    (OUT / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
