# STB600 – Free-fall marble inspection

Python + OpenCV system that sees marbles falling through the inspection pipe and,
for each one, reports its type (8 known types), its diameter and accept / reject
(out of size ±10 %, foreign object). Brief: `STB600 final project 2026.docx`.

Use the course venv for everything: `PY=~/uni/STB600/STB600/bin/python`
(it has opencv, numpy, scikit-learn, matplotlib, tensorflow and pypylon 26.10).

## Inspection system: quick start

```bash
$PY inspect_marbles.py --run stage1                   # LIVE demo (camera at the frozen v1 settings)
$PY evaluate.py runs/stage1 --expected 80             # after the test: errors per type, stage criteria
$PY inspect_marbles.py --replay data/test data/synthetic --shuffle --run rehearsal   # offline, no camera
$PY train.py                                          # rebuild the model + results/train_report.txt
```

Live keys: `1`–`8` ground truth = type 1–8, `9` oversize, `0` foreign, `-` none (written to the log
only, never given to the analysis) · `b` new background (empty scene) · `p` pause · `q` twice = quit.
The scene must be empty when the program starts (it takes its background from the first 15 frames).

## Files

| File | What it does |
|---|---|
| `inspect_marbles.py` | **The inspection program**: live camera or offline replay → one result per passing object, inspection log `runs/<run>/inspection_log.csv` + images per trial |
| `marble_vision.py` | Image analysis of one passage: segmentation, diameter in px, colour/texture features (shared by training and inspection) |
| `train.py` | Builds the frozen model (`model/marble_model_v1.joblib`): per-type size calibration, classifier, foreign-object thresholds; evaluation report `results/train_report.txt` |
| `evaluate.py` | Compares an inspection log with its ground truth: errors per type, missed/duplicates, Stage 1/2/3 criteria |
| `make_synthetic.py` | Simulated oversize (enlarged) and foreign (recoloured) drops in `data/synthetic` to rehearse Stage 2 |
| `capture.py` | Camera acquisition: detects each falling marble and saves it as one *drop* (raw frames + `meta.json`) |
| `make_dataset.py` | Builds the training dataset: `dataset/drops.csv`, `dataset/frames.csv` and colour crops in `data/dataset/crops/` |
| `check_session.py` | Quality check of a whole session: flags bad drops, measures widths, makes crop sheets per type |
| `review.py` | Quick contact sheets + `drops.csv` + width-in-pixels table for a session |
| `view.py` | Colour viewer / exporter for the raw (Bayer) drop frames |
| `marble_io.py` | Shared helpers: load a drop, demosaic, contact sheets, text overlay |
| `labels.txt` | The labels (= folder names = ground truth); keys 1..9, 0 select them in `capture.py` |
| `reference_measurements.csv` | Caliper sheet: 3 marbles per type, 3 readings each → d_ref and the calibration |
| `marbles_main.csv` | Which caliper-measured marble (1/2/3) each drop of session `main` is |
| `dataset/` | The dataset index (in git): one row per drop and one row per frame, with splits |
| `camera_v1_final.pfs` | The frozen camera settings used for all data (load with `--load-pfs`) |
| `model/` | `marble_model_v1.joblib` (final, frozen), `marble_model_v1_mainonly.joblib` (trained on session main only, for honest replays of the test session), `model_card.json` (readable calibration table + thresholds) |
| `runs/` | One folder per inspection run: `inspection_log.csv`, `evaluation.txt`, `run_*.json`, `trials/<id>/` (images, not in git) |
| `results/` | `train_report.txt`, `source_code.txt` (all code in one file for Canvas) |

## Data (not in git: ~12 GB, `data/` is ignored)

Captured on the lab day, 2026-12-15, all with the same frozen settings:

| Session | Content |
|---|---|
| `data/main` | 8 types × 3 caliper-measured marbles × 20 drops = 483 drops (calibration + training) |
| `data/test` | 114 drops of other, random marbles (1 drop each, 12–16 per type): independent test set |
| `data/lab` | Setting experiments (v1–v4 test drops, comparison figures in `review/`), sim rehearsal |
| `data/dataset/crops` | 288×288 colour crops made by `make_dataset.py` (rebuildable) |
| `data/_backup` | Copy of `main/drops` from before the t6/t8 rename (old names: do not use for training) |

Each drop folder holds 13–14 raw BayerRG8 PNG frames (`f000.png` …), `meta.json` (timestamps, frame ids,
bounding boxes, exposure, gain, ROI, thresholds) and `preview.jpg`. Load with `marble_io.load_drop()`.
No oversize or foreign objects were available in the lab, so none were captured.

### Camera setup (v1, frozen)
Basler a2A2448-75ucPRO (IMX547 colour), AOI 800 × 1440 at offset (764, 448) → 104 fps, BayerRG8,
exposure 764 µs, gain 17 dB, white balance R 1.0515 / G 1.0 / B 0.9827, focus on the back disc,
detection ROI [192, 124, 408, 1248], threshold 25. Fall speed ≈ 42.5 px/ms → ≈ 32 px vertical motion
blur, so the diameter is measured **horizontally**, and only on frames in the middle band of the image
(the bottom of the disc is darker and gives widths up to 15 % too small).

## Dataset for training (`make_dataset.py`)

```bash
$PY make_dataset.py            # ~10 min; --no-crops for the CSVs only
```

- `dataset/drops.csv`: one row per drop. Key `uid` = `session/drop_id` (drop ids repeat between sessions).
  Columns: label, `type_id` (1–8), path, n_frames, segments, `n_mid_frames`, `marble_no` + `d_ref_mm`
  (main only, from `marbles_main.csv` + `reference_measurements.csv`), `fold`, `split`, QC width and flags.
- `dataset/frames.csv`: one row per frame: object bbox (x, y, w, h) and centre (cx, cy) in AOI pixels,
  `complete` (not cut by the image edge), `mid_band` (centre y in 205–1005: use these for the diameter),
  `crop` (path under `data/dataset/crops/`).
- Splits are **by marble**, never by drop: `main` marbles 1–2 = train (320 drops, 640 crops),
  marble 3 = val (163 drops, 317 crops), `fold` = marble_no for leave-one-marble-out CV;
  `test` = independent random marbles (114 drops, 224 crops). Every drop has ≥ 1 middle-band crop.

## Capture (`capture.py`)

```bash
$PY capture.py --sim                 # rehearse without a camera (simulated falling balls)
$PY capture.py --info                # real camera: model, pixel formats, frame rate, then exit
$PY capture.py --session main --load-pfs camera_v1_final.pfs --roi 192 124 408 1248
```

- Grabs every frame (all camera automatics off) and detects a passing object by colour
  background subtraction inside the ROI. Each passage (5 frames before → 5 quiet frames after)
  is saved as one **drop** folder under the selected label (folder name = ground truth).
- A re-trigger within 0.6 s (bounce, roll-back) goes into the *same* drop, counted as an extra
  "segment": the data tells us how often this happens, which matters for "no duplicate detections".
- Frames are saved **raw** (Bayer mosaic, lossless PNG): image viewers show them grey; use `view.py`.
- Keys: `1..9,0` / `[ ]` label · `SPACE` arm · `u` undo last drop · `b` background · `o` ROI ·
  `s` still · `r` continuous recording · `e`/`d` exposure up/down · `g`/`v` gain up/down ·
  `i`/`k` threshold up/down · `a`/`z` min area up/down · `w` white balance once · `c` Bayer pattern ·
  `f` 1:1 zoom for focusing · `h` help · `q` quit. (No Shift keys: the window does not see Shift.)
- `session.json` + `camera.pfs` in the session folder store the full camera setup.

## Checking and viewing data

```bash
$PY check_session.py data/main          # -> data/main/review/check.csv + sheet_<label>.jpg
$PY review.py data/main                 # contact sheets + drops.csv
$PY view.py data/main/drops/t1_clear_catseye/t1_clear_catseye_0000           # n/p/s/q
$PY view.py data/main/drops/t1_clear_catseye/t1_clear_catseye_0000 --export  # colour PNGs
```

## Linux camera access (one-time, needs sudo)
Installing Basler **pylon** (.deb from baslerweb.com) sets this up. Minimal alternative:
```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="2676", MODE="0666"' | sudo tee /etc/udev/rules.d/69-basler-usb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'   # high frame rates; resets at reboot
```
Only one program can open the camera: close pylon Viewer before running `capture.py`.

## Method (marble_vision.py + train.py)

1. **Passage detection** (`inspect_marbles.py`): shrunken colour image vs background inside the ROI,
   and the pixel must also differ from the previous frame (a falling marble moves ~400 px/frame; a
   static change of the scene such as a light change does not, so it cannot trigger or merge passages).
   5 frames before the trigger are kept; the passage ends after 5 quiet frames + 0.6 s (a bounce
   within 0.6 s belongs to the same passage) → exactly one result per object.
2. **Segmentation**: per-drop background = median of the empty frames before the trigger;
   max-channel colour difference, Gaussian σ 4, threshold noise + 25, opening 7×7, closing 21×21,
   convex hull of all blobs (fills clear glass, re-joins a white marble split in two).
3. **Diameter**: only complete objects whose centre is in the middle band (y 205–1005, the bottom
   of the disc is darker); horizontal width (the 32 px motion blur is vertical) = median row width
   within ±30 rows of the centre, median over the used frames (≈ 2 per drop).
4. **Calibration**: per type, px/mm = median(drop width / caliper diameter of that marble) over the
   3 caliper-measured marbles (60 drops). Per type because clear/white marbles have fainter edges
   (13.1–13.4 px/mm) than opaque ones (13.8–14.1). d_ref = mean of the 9 caliper readings of the type;
   in tolerance = 0.90–1.10 × d_ref, inclusive.
5. **Type**: 64 features per frame (Lab mean/std/percentiles, a/b colour histogram, dark/bright
   fractions, colour relative to the background, fine-detail texture) → standardised → logistic
   regression; frame probabilities averaged per drop.
6. **Foreign object** (none were available, so open-set): reject if the object is unlike every known
   type: z90 (90th percentile of the feature z-scores vs the predicted type), mean distance to the 3
   nearest training frames, or 1 − p, above 1.1 × the largest value seen on unseen known marbles;
   or the silhouette height/width is outside the marble range.
7. **Decision**: foreign → `reject_foreign`; else out of tolerance → `reject_size`; else `accept`.

## Results (results/train_report.txt)

- Grouped 5-fold cross-validation over all 597 drops (each physical marble only in one fold, so every
  result is on a marble the model never saw): **597/597 correct type, 0 false rejects**.
- Diameter of the 114 random test marbles vs their type's d_ref: within −7.2 … +6.4 % (sd 1–2.5 %).
- Trained on only 2 marbles per type: marble 3 163/163, test session 111/114 → more marbles help;
  the final model uses all 117 marbles (main + test).
- Replay of all 597 real + 37 synthetic drops through the live pipeline: 634 objects → 634 results,
  all decisions right; analysis ≈ 130–150 ms per object; detector 0.9 ms per frame (budget 9.6 ms).
- Foreign rule: rejects all 21 synthetic recoloured balls; a never-seen *marble type* is rejected
  only 35 % of the time on average (leave-one-type-out), so a foreign marble that looks like a known
  type can pass. Oversize: synthetic ×1.25/×1.35 enlargements all rejected.
- Stage 3 type: **t8_orange_swirl** has the largest margins (size within ±4.4 %, all scores far
  from the thresholds); t3_blue_speckled second.

Code for Canvas: `results/source_code.txt` (all `.py` files, made with
`for f in *.py; do echo "=== $f ==="; cat "$f"; done > results/source_code.txt`).
