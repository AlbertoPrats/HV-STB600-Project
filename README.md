# STB600 – Free-fall marble inspection

Python + OpenCV system that sees marbles falling through the inspection pipe and,
for each one, reports its type (8 known types), its diameter and accept / reject
(out of size, foreign object). Brief: `STB600 final project 2026.docx`.

Use the course venv for everything: `PY=~/uni/STB600/STB600/bin/python`
(it has opencv, numpy, matplotlib, tensorflow and pypylon 26.10).

## Stage 0: image acquisition (`capture.py`)

```bash
$PY capture.py --sim                 # rehearse without a camera (simulated falling balls)
$PY capture.py --info                # real camera: model, pixel formats, frame rate, then exit
$PY capture.py --session lab1        # real camera, data goes to data/lab1/
$PY capture.py --session lab1 --exposure 60 --gain 6 --height 600   # typical tweaks
$PY capture.py --session lab1 --load-pfs data/lab1/camera.pfs       # restore a saved camera setup
```

- Grabs every frame (all camera automatics off) and detects a passing object by colour
  background subtraction inside the ROI. Each passage (5 frames before → 5 quiet frames after)
  is saved as one **drop** folder under the selected label (folder name = ground truth).
- A re-trigger within 0.6 s (bounce, roll-back) goes into the *same* drop, counted as an extra
  "segment": the data tells us how often this happens, which matters for "no duplicate detections".
- Frames are saved **raw** (Bayer mosaic, lossless PNG). Read them with `marble_io.load_drop()`.
- Keys: `1..9,0` / `[ ]` label · `SPACE` arm · `u` undo last drop · `b` background · `o` ROI ·
  `s` still · `r` continuous recording · `e/E` exposure · `g/G` gain · `t/T` threshold ·
  `a/A` min area · `w` white balance once · `f` 1:1 zoom for focusing · `h` help · `q` quit.
- Every drop's `meta.json` stores timestamps, frame ids, exposure, gain, ROI and thresholds;
  `session.json` + `camera.pfs` store the full camera setup.

Labels come from `labels.txt` (edit before the first drop of a type, never after).

## Quick check: `review.py`

```bash
$PY review.py data/lab1     # contact sheet per label + drops.csv + width-in-pixels table
```

## Other files
- `reference_measurements.csv`: caliper sheet (3 readings per marble) → d_ref, the ±10 % range **and the
  image calibration**: mm/px = d_ref ÷ mean horizontal width in px of that type's drops.
- `marble_io.py`: shared load / demosaic / contact-sheet helpers.

## Linux camera access (one-time, needs sudo)
Installing Basler **pylon** (.deb from baslerweb.com) sets this up. Minimal alternative:
```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="2676", MODE="0666"' | sudo tee /etc/udev/rules.d/69-basler-usb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'   # high frame rates; resets at reboot
```
Only one program can open the camera: close pylon Viewer before running `capture.py`.
