# Free-fall marble inspection: version 2

A rewrite of the inspection system from scratch. It uses only methods from the course labs and keeps each step
simple enough to explain at the demo. The lab-day data (`../data`, `../reference_measurements.csv`,
`../marbles_main.csv`, `../camera_v1_final.pfs`) are **only read**. Everything v2 writes stays in this folder.

Report: [`report/STB600_marble_inspection_report.pdf`](report/STB600_marble_inspection_report.pdf)

## Run

```bash
PY=~/uni/STB600/STB600/bin/python            # project venv (OpenCV, numpy, pypylon)
cd v2

# live demo (camera with the frozen settings file; the scene must be empty when it starts)
$PY inspection.py --run stage1               # keys: 1-8 truth type, 9 oversize, 0 foreign, - none,
                                             #       b new background, q twice = quit
$PY evaluate.py runs/stage1 --dropped 80     # Stage 1/2 check against the typed ground truth
$PY evaluate.py runs/stage3 --dropped 299 --stage3

# replay recorded drops through the same live code (dry run without the camera)
$PY inspection.py --run rehearsal --replay ../data/test/drops work/synthetic/drops --shuffle
$PY evaluate.py runs/rehearsal

# rebuild everything from the recordings
$PY extract.py                 # vision.py on every recorded drop -> work/frames.csv, work/crops/
$PY build.py                   # evaluation + final model -> model_v2.json, results/build_report.txt
$PY make_test_objects.py       # simulated oversize / foreign objects -> work/synthetic/ (edited copies)
$PY report/figures.py          # report figures + numbers
<python with reportlab> report/make_pdf.py
```

## Files

| File | What it does |
|---|---|
| `vision.py` | One passage: background median, max-channel difference, Gaussian 15×15, threshold 30, open (disk 9) and close (disk 31), largest contour, convex hull, fitEllipse (minor axis = diameter), 9 colour features |
| `model.py` | Per-type px/mm calibration from the caliper marbles, 3-nearest-neighbour type rule, foreign rule (colour distance + roundness), decision; the model is plain JSON |
| `build.py` | Baseline vs k-NN, marble-3 / test-session / leave-one-marble-out tests, leave-one-type-out foreign test, Stage-3 margins, final model |
| `inspection.py` | Live program (pypylon) and replay: motion-gated trigger, one passage → one result, worker thread, `runs/<run>/log.csv` + images |
| `evaluate.py` | Compares a log with its ground truth: per-type table, error kinds, stage pass/fail, timing |
| `extract.py` | Runs `vision.py` on all recordings once (parallel) |
| `make_test_objects.py` | Oversize (×1.25 / ×1.35) and foreign (recoloured, oval) copies of real test drops |
| `report/` | `figures.py`, `make_pdf.py`, figures, `numbers.json`, the PDF |
| `results/source_code.txt` | All v2 code in one text file (for Canvas) |

## Results (leave-one-marble-out = every passage judged by a model that never saw that marble)

- Type: **594/597** (99.5 %). Baseline nearest-type-mean 583/597. The 3 errors are pale t4 ↔ t6.
- Diameter: all passages within −6.1 … +7.8 % of d_ref, **0 false rejects** (tolerance ±10 %).
- Rehearsal replay (114 test marbles + 38 simulated objects): 152 objects → 152 results. Oversize 16/16
  rejected. Foreign: 19 rejected as foreign, 2 as out of size, 1 pale grey ball accepted as t7.
- Replay of everything (635 objects): 635 results, median 208 ms analysis per object.
- Stage 3 type: **t5_teal_solid** (diameter −2.9 … +3.4 %, colour far from the foreign limit, never confused).

## v1 vs v2

| | v1 (repo root) | v2 (this folder) |
|---|---|---|
| Code | 1307 lines + 946 in shared `capture.py` / `marble_io.py` | 1024 lines, self-contained |
| Dependencies | OpenCV, numpy, scikit-learn, joblib, pypylon | OpenCV, numpy, pypylon |
| Features | 64 (Lab statistics, 6×6 a/b histogram, gradients, …) | 9 (mean BGR, HSV S/V and their sd, hue as cos/sin) |
| Classifier | StandardScaler + logistic regression | 3-nearest neighbours (table of 597 examples) |
| Foreign rule | 3 scores (z90, k-NN distance, 1 − p) + shape | 1 colour distance + roundness |
| Model file | joblib (binary) | JSON (readable) |
| Type, unseen marbles (same protocols) | 597/597 leave-one-marble-out; 596–597 grouped 5-fold | 594/597 leave-one-marble-out; 593–595 grouped 5-fold |
| Diameter repeatability (per marble) | 1.32 % | 0.83 % |
| Simulated foreign objects, other version's set | 1 of 22 accepted | 3 of 21 accepted |
| False rejects (real marbles) | 0 | 0 |
| Never-seen marble type rejected | 35 % | 32 % |
| Analysis time per object | 130–150 ms | ~210 ms |
| Stage 3 suggestion | t8 | t5 |

v2 gives up 2–4 of 597 type decisions (all pale t4/t6 marbles) and some foreign-object rejection,
and it is slower per object. In return it measures the diameter about 40 % more repeatably.
It also has about half the code, no machine-learning library and a model you can read, and every
step is a lab method. Same-protocol comparison: `work/compare/`.
