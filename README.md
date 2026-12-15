# STB600 – Free-fall marble inspection

Python + OpenCV system that sees marbles falling through the inspection pipe and,
for each one, reports its type (8 known types), its diameter and accept / reject
(out of size ±10 %, foreign object). Brief: `STB600 final project 2026.docx`.

Use the course venv for everything: `PY=~/uni/STB600/STB600/bin/python`
(it has opencv, numpy, matplotlib, tensorflow and pypylon 26.10).

## Files

| File | What it does |
|---|---|
| `capture.py` | Camera acquisition: detects each falling marble and saves it as one *drop* (raw frames + `meta.json`) |
| `check_session.py` | Quality check of a whole session: flags bad drops, measures widths, makes crop sheets per type |
| `review.py` | Quick contact sheets + `drops.csv` + width-in-pixels table for a session |
| `view.py` | Colour viewer / exporter for the raw (Bayer) drop frames |
| `marble_io.py` | Shared helpers: load a drop, demosaic, contact sheets, text overlay |
| `labels.txt` | The labels (= folder names = ground truth); keys 1..9, 0 select them in `capture.py` |
| `reference_measurements.csv` | Caliper sheet: 3 marbles per type, 3 readings each → d_ref and the calibration |
| `marbles_main.csv` | Which caliper-measured marble (1/2/3) each drop of session `main` is |
| `camera_v1_final.pfs` | The frozen camera settings used for all data (load with `--load-pfs`) |

## Data (not in git: ~12 GB, `data/` is ignored)

Captured on the lab day, 2026-12-15, all with the same frozen settings:

| Session | Content |
|---|---|
| `data/main` | 8 types × 3 caliper-measured marbles × 20 drops = 483 drops (calibration + training) |
| `data/test` | 114 drops of other, random marbles (1 drop each, 12–16 per type): independent test set |
| `data/lab` | Setting experiments (v1–v4 test drops, comparison figures in `review/`) |

Each drop folder holds 13–14 raw BayerRG8 PNG frames (`f000.png` …), `meta.json` (timestamps, frame ids,
bounding boxes, exposure, gain, ROI, thresholds) and `preview.jpg`. Load with `marble_io.load_drop()`.
No oversize or foreign objects were available in the lab, so none were captured.

### Camera setup (v1, frozen)
Basler a2A2448-75ucPRO (IMX547 colour), AOI 800 × 1440 at offset (764, 448) → 104 fps, BayerRG8,
exposure 764 µs, gain 17 dB, white balance R 1.0515 / G 1.0 / B 0.9827, focus on the back disc,
detection ROI [192, 124, 408, 1248], threshold 25. Fall speed ≈ 42.5 px/ms → ≈ 32 px vertical motion
blur, so the diameter is measured **horizontally**, and only on frames in the middle band of the image
(the bottom of the disc is darker and gives widths up to 15 % too small).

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
