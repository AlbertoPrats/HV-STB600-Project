# vf: new capture (lab session 2026-12-16) and final version

The capture tool is a copy of `../capture.py` with three changes:
- **Own data folder:** drops go to `vf/data/<session>/`. It refuses any path inside the original `../data/`, which stays untouched.
- **Fresh camera:** at start the camera is reset to its **factory defaults** (Basler UserSet "Default"), so no setting from the first lab day is left over. `--load-pfs file.pfs` instead reproduces a saved setup; `--keep-camera-state` skips the reset.
- **Marble number per drop:** keys `m` / `n` set the caliper-marble number (0 = random, unmeasured marble). It is shown on screen and stored as `marble_no` in every drop's `meta.json`, so no drop-order mapping is needed afterwards.

## Before starting (once per boot, needs sudo in a normal terminal)
```bash
sudo sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'   # 16 MB default breaks the stream
cat /sys/module/usbcore/parameters/usbfs_memory_mb                         # must print 1000
```
Plug the camera into a blue USB 3 port, and close pylon Viewer (only one program can open the camera).

## Lab procedure
```bash
cd ~/uni/STB600/STB600/HV-STB600-Project/vf
PY=~/uni/STB600/STB600/bin/python
$PY capture.py --info                          # factory reset + settings + measured fps (no files written)
$PY capture.py --session tuning --height 1440 --width 800 --offset-x 764 --offset-y 448
                                               # tune: f = 1:1 zoom for focus, e/d exposure, g/v gain,
                                               # w white balance on the empty white disc, o = draw ROI
# when the settings are final: q (saves vf/data/tuning/camera.pfs), then copy it so it never changes:
cp data/tuning/camera.pfs camera_vf_final.pfs
$PY capture.py --session main --load-pfs camera_vf_final.pfs     # caliper marbles: m/n = marble number
$PY capture.py --session test --load-pfs camera_vf_final.pfs     # random marbles: marble 0
```
The AOI above is the one used on the first lab day (800 × 1440 at 764, 448: 104 fps). Leave out `--width/--height/...` to start from the full frame.

Keys: 1–9, 0 label · SPACE arm · m/n marble number · u undo last drop · b background · o ROI · s still · r record · e/d exposure · g/v gain · i/k trigger threshold · a/z min area · w white balance · f focus zoom · h help · q quit.

## Lessons from the first lab day
- Focus and zoom **must not change** after the calibration drops (refocusing changed the scale by 5 %).
- Higher gain = noisier edges; longer exposure = more motion blur (≈ 42 px/ms fall speed). 764 µs / 17 dB was best last time.
- The bottom of the disc is darker: keep the ROI away from the marble pile at the bottom.
- Check that the t6/t8 names match the marbles (`labels.txt`) before the first drop.
- Bring oversize marbles and foreign objects if you can: last time there were none, so they had to be simulated.
- Fill in `reference_measurements.csv` (caliper: 3 readings per approved marble, same columns as the original).
