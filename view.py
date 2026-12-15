"""Look at raw drop frames in colour (raw Bayer PNGs look grey in normal image viewers).

    ~/uni/STB600/STB600/bin/python view.py data/lab/drops/t1_clear_catseye/t1_clear_catseye_0000
    ~/uni/STB600/STB600/bin/python view.py data/lab/drops/t1_clear_catseye/t1_clear_catseye_0000/f007.png
    ~/uni/STB600/STB600/bin/python view.py data/lab/drops/t1_clear_catseye/t1_clear_catseye_0000 --export

Keys: n or SPACE = next frame, p = previous, s = save this frame as colour PNG
(next to it, as fNNN_color.png), q / ESC = quit.
--export writes colour copies of all frames of the drop into <drop>/color/ and exits.
"""

import argparse
import os

import cv2

from marble_io import draw_text, read_json, to_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="a drop folder, or one frame PNG inside a drop folder")
    ap.add_argument("--export", action="store_true", help="write colour PNGs of all frames to <drop>/color/")
    args = ap.parse_args()

    path = args.path.rstrip("/")
    drop = path if os.path.isdir(path) else os.path.dirname(path)
    meta = read_json(os.path.join(drop, "meta.json"))
    pix = meta.get("demosaic_as") or meta["pixel_format"]
    files = [f["file"] for f in meta["frames"]]
    i = files.index(os.path.basename(path)) if path.endswith(".png") else 0

    def load(k):
        return to_bgr(cv2.imread(os.path.join(drop, files[k]), cv2.IMREAD_UNCHANGED), pix)

    if args.export:
        out = os.path.join(drop, "color")
        os.makedirs(out, exist_ok=True)
        for k, f in enumerate(files):
            cv2.imwrite(os.path.join(out, f), load(k))
        print(f"{len(files)} colour frames written to {out}")
        return

    win = "view (n/SPACE next, p previous, s save colour PNG, q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        img = load(i)
        disp = img.copy()
        fr = meta["frames"][i]
        draw_text(disp, [f"{meta['drop_id']}  {files[i]}  ({i + 1}/{len(files)})   detected area {fr['area']}"])
        cv2.imshow(win, disp)
        k = cv2.waitKey(0) & 0xFF
        if k in (27, ord("q")) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif k in (ord("n"), ord(" ")):
            i = (i + 1) % len(files)
        elif k == ord("p"):
            i = (i - 1) % len(files)
        elif k == ord("s"):
            p = os.path.join(drop, files[i].replace(".png", "_color.png"))
            cv2.imwrite(p, img)
            print("saved", p)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
