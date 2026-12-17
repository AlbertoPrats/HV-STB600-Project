"""Builds report/STB600_marble_inspection_report.pdf from report/numbers.json and report/fig/*.png.

Needs reportlab (any Python that has it):   python make_pdf.py
Run report/figures.py first (with the project venv) to refresh the numbers and figures.
"""
import json
import os
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(HERE, "numbers.json")))
FONT_DIR = "/usr/share/fonts/truetype/liberation"
for name, f in (("Sans", "LiberationSans-Regular.ttf"), ("Sans-Bold", "LiberationSans-Bold.ttf"),
                ("Sans-Italic", "LiberationSans-Italic.ttf"), ("Mono", "LiberationMono-Regular.ttf")):
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONT_DIR, f)))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic", boldItalic="Sans-Bold")

INK, INK2, RULE = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#d0d0d0")
body = ParagraphStyle("body", fontName="Sans", fontSize=9.6, leading=13.2, textColor=INK, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=10.5, textColor=INK2)
cap = ParagraphStyle("cap", parent=small, spaceBefore=2, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=6, textColor=INK)
h2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=10.8, leading=14, spaceBefore=8, spaceAfter=4, textColor=INK)
title = ParagraphStyle("title", fontName="Sans-Bold", fontSize=20, leading=25, alignment=TA_CENTER, textColor=INK)
sub = ParagraphStyle("sub", fontName="Sans", fontSize=11, leading=15, alignment=TA_CENTER, textColor=INK2)
cell = ParagraphStyle("cell", fontName="Sans", fontSize=8.2, leading=10.2, textColor=INK)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold")
story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
fig_no = [0]
tab_no = [0]


def figure(name, width_mm, caption):
    fig_no[0] += 1
    path = os.path.join(HERE, "fig", name)
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    w = width_mm * mm
    story.append(KeepTogether([Image(path, width=w, height=w * ih / iw),
                               Paragraph(f"<b>Figure {fig_no[0]}.</b> {caption}", cap)]))


def table(rows, widths_mm, caption, bold_last=False, align_right_from=1):
    tab_no[0] += 1
    data = [[Paragraph(str(c), cellb if i == 0 or (bold_last and i == len(rows) - 1) else cell) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths_mm], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f6f6")])]))
    story.append(KeepTogether([Paragraph(f"<b>Table {tab_no[0]}.</b> {caption}", cap), t, Spacer(1, 8)]))


SHORT = {"t1_clear_catseye": "t1 clear catseye", "t2_blue_solid": "t2 blue solid", "t3_blue_speckled": "t3 blue speckled",
         "t4_red_speckled": "t4 red speckled", "t5_teal_solid": "t5 teal solid", "t6_clear_orange": "t6 clear orange",
         "t7_white_line": "t7 white line", "t8_orange_swirl": "t8 orange swirl"}
LABELS = sorted(N["caliper"])
BR = N["build_report"]
pct = lambda a, b: f"{100 * a / b:.1f} %"

# ================================================================ title
story += [Spacer(1, 30 * mm), Paragraph("Free-fall marble inspection", title), Spacer(1, 4 * mm),
          Paragraph("STB600 Sensor Technology and Image Analysis: final project report", sub), Spacer(1, 2 * mm),
          Paragraph("University West, 2026", sub), Spacer(1, 8 * mm),
          Paragraph("Group members: ______________________________", sub), Spacer(1, 16 * mm)]
P(f"<b>Summary.</b> A Python and OpenCV program watches marbles falling through an inspection pipe with a Basler "
  f"colour camera at 104 frames per second. For every passing object it reports the marble type (one of eight), "
  f"the diameter in millimetres, whether the size is within ±10 % of the type's reference diameter, and the "
  f"decision accept / reject (out of size) / reject (foreign object); every result is written to an inspection log. "
  f"The image processing uses only methods from the course labs: background subtraction, Gaussian smoothing, "
  f"thresholding, morphological opening and closing, contours, convex hull, ellipse fitting and simple colour "
  f"features, and a k-nearest-neighbour rule decides the type. On {N['n_drops']} recorded passages of "
  f"{N['n_marbles']} different marbles, evaluated so that the tested marble was never used for training, the "
  f"type was correct in {N['lomo']['knn']} cases ({pct(N['lomo']['knn'], N['n_drops'])}), no in-tolerance marble "
  f"was rejected, and the measured diameters of all marbles lay within ±8 % of their reference. Replaying all "
  f"recordings through the real-time program gave exactly one result per object "
  f"({N['replay_all']['n_drops']} objects → {N['replay_all']['n_results']} results) in about "
  f"{N['replay_all']['ms_median']:.0f} ms each.")
story.append(PageBreak())

# ================================================================ 1
P("1  Task", h1)
P("Marbles of eight known types fall through a pipe past a camera. For each object the system must report the type, "
  "the diameter and whether it is inside the allowed range, and the inspection result: accept, reject as out of "
  "size, or reject as a foreign object. Exactly one result per passing object is required (no missed objects, no "
  "duplicates), the program must run through the whole live demonstration without a restart, and an inspection log "
  "with one record per item must be kept. The allowed range of each type is 0.90 to 1.10 times its reference "
  "diameter d_ref (limits included), where d_ref is measured on approved standard marbles with an independent "
  "instrument. Stage 1 asks for the correct type in 80 drops, Stage 2 adds correct size and foreign-object "
  "decisions, and Stage 3 asks for zero false rejects on 299 different in-tolerance marbles of one type.")
P("The design goal was a <b>simple, explainable</b> solution: every step is a method from the labs (lab 2 "
  "filtering, lab 3 morphology and measurement, lab 4 segmentation, lab 5 contour and colour features, lab 6 CNN as "
  "a comparison), and every choice was tested on recorded data before it was kept.")

# ================================================================ 2
P("2  Equipment, camera settings and recorded data", h1)
P("The camera is a Basler ace 2 a2A2448-75ucPRO (Sony IMX547 colour sensor, USB 3, Python access with pypylon). It "
  "looks along a horizontal tube at its brightly lit white end disc; the marbles fall in front of the disc, so they "
  "are seen against a bright background. All automatic functions were switched off and the settings in Table 1 were "
  "frozen in a pylon feature file (camera_v1_final.pfs) before any data were recorded.")
table([["Setting", "Value", "Reason"],
       ["Image area (AOI)", "800 × 1440 px", "covers the fall path only; full frame gave stream errors and ≤ 75 fps"],
       ["Frame rate", "104 fps", "about 3 frames with the whole marble in view per passage"],
       ["Pixel format", "BayerRG8, stored raw (lossless PNG)", "full colour at 1 byte per pixel; converted with cv2.cvtColor"],
       ["Exposure / gain", "764 µs / 17 dB", "best size repeatability of four tested settings (1.3 % spread)"],
       ["White balance", "R 1.05, G 1.00, B 0.98", "one-shot on the white disc"],
       ["Focus", "on the back disc, never changed", "refocusing changed the scale by 5 %"],
       ["Detection region", "x 192-600, y 124-1372", "where the marbles fall; excludes the pile at the bottom"]],
      [32, 52, 86], "Frozen camera settings (all recordings and the live program).")
P("Four exposure/gain/focus settings were compared on test drops of one marble: higher gain gave more noise and a "
  "less repeatable edge, longer exposure more motion blur. The chosen setting (764 µs, 17 dB) gave a size spread of "
  "1.3 %. A marble falls at about 42.5 px/ms (≈ 3.6 m/s), so it is smeared by about 32 px <i>vertically</i> during "
  "the exposure; the diameter is therefore measured across the fall direction (Section 4.3).")
P(f"Two data sets were recorded on the lab day (Figure 1). <b>main</b>: the 3 caliper-measured marbles of every type, "
  f"each dropped 20 times ({N['n_main']} passages). <b>test</b>: {N['n_test']} other, randomly taken marbles, one drop "
  f"each (12-16 per type), never measured with the caliper. Each passage is stored as 13-14 raw frames: 5 frames "
  f"before the marble appears (empty scene), the frames with the marble, and 5 after it. No oversize marbles or "
  f"foreign objects were available, so Stage 2 objects were simulated from real recordings (Section 5.5).")
figure("f1_types.png", 165, "The eight marble types as seen by the camera (crops of one frame each). Top: one of "
       "the caliper-measured marbles; bottom: a random marble of the test set. t2 marbles with and without a yellow "
       "swirl, and pale vs. strongly coloured t4 marbles, show the variation inside a type.")

# ================================================================ 3
P("3  Reference diameters", h1)
rows = [["Type", "Marble 1 (mm)", "Marble 2 (mm)", "Marble 3 (mm)", "d_ref (mm)", "Allowed range (mm)"]]
for lb in LABELS:
    c = N["caliper"][lb]
    rows.append([SHORT[lb]] + [f"{v:.2f}" for v in c["marbles"]] + [f"{c['d_ref']:.3f}",
                                                                      f"{0.9 * c['d_ref']:.2f} - {1.1 * c['d_ref']:.2f}"])
table(rows, [32, 24, 24, 24, 22, 34], "Caliper measurements (mean of 3 readings per marble) and the reference "
      "diameter d_ref = mean of all 9 readings of the type's approved marbles. Allowed range = 0.90-1.10 × d_ref, "
      "limits included.")
P("Three approved marbles per type were measured with a digital caliper (0.1 mm resolution), three readings each in "
  "different orientations. Only these approved marbles were used for d_ref and for the size calibration. The "
  "readings of one marble differ by up to 1 mm for some marbles (t4 marble 1: 15.6-16.6 mm): marbles are not "
  "perfectly round, which also limits how exactly any camera measurement can agree with the caliper.")

# ================================================================ 4
P("4  Method", h1)
P("4.1  One result per passing object", h2)
P("Every camera frame is shrunk 8 times and compared with an image of the empty scene inside the detection region. "
  "A small pixel counts as <i>object</i> if it differs by more than 25 grey levels from the background <b>and</b> from "
  "the previous frame, and a passage starts when at least 15 such pixels are found. The second condition is a motion "
  "test: a falling marble moves about 400 px from one frame to the next, while a change of the scene (a light "
  "switched on, a shadow) does not move, so it cannot start or lengthen a passage. While the scene is empty the "
  "background slowly follows light changes. A passage keeps the 5 frames before the trigger and ends after 5 frames "
  "without object plus 0.6 s; if the object re-appears within these 0.6 s (a bounce) it belongs to the same passage. "
  "Each passage is handed to a worker thread for analysis, so the grabbing loop never waits for the image processing "
  "and no frame is lost. A passage in which the analysis finds no object at all is not counted as a trial (it is "
  "noted in a separate file).")
P("4.2  Finding the marble (labs 2, 3 and 4)", h2)
P("The marble is segmented in every frame of the passage with the pipeline of Figure 2. The background is the "
  "per-pixel median of the first frames of the passage, recorded just before the marble arrived, so it has exactly "
  "the same light. The absolute difference to the background is taken in all three colour channels and the largest "
  "is kept, because some marbles differ from the disc mainly in colour. A 15 × 15 Gaussian filter (lab 2) removes "
  "noise and the fine texture of the disc, a threshold of 30 grey levels gives a binary image, an opening with a "
  "9 px disk removes small specks and a closing with a 31 px disk joins parts of one marble (a white marble against "
  "the white disc can split into two blobs). The largest contour is kept and replaced by its convex hull (lab 3), "
  "which fills the see-through parts of clear marbles. To save time the full-resolution steps only run inside a box "
  "found first on a 4× smaller difference image.")
figure("f2_segmentation.png", 170, f"Segmentation of one frame of a clear orange marble (t6). The difference image (3) "
       f"is weak in the transparent middle; the closing and the convex hull give a solid region. The fitted ellipse "
       f"has a minor axis of {N['seg_example']['ell_minor']:.0f} px and a major axis of {N['seg_example']['ell_major']:.0f} px "
       f"(stretched by the vertical motion blur).")
P("4.3  Measuring the diameter (labs 3, 4 and 5)", h2)
P("Three lab 5 size measures were compared: the bounding-box width, the equivalent diameter (circle with the same "
  "area) and the minor axis of a fitted ellipse (cv2.fitEllipse). Because the motion blur only stretches the marble "
  "vertically, the <b>ellipse minor axis</b> is the natural diameter. Following the lab 3 question <i>how much do the "
  "numbers depend on my choices</i>, the threshold was also varied: Otsu's automatic threshold (lab 4) and fixed "
  "thresholds of 20, 30 and 45. Table 3 shows the error of the random test marbles against their type's d_ref after "
  "a calibration fitted on caliper marbles 1 and 2.")
ts = N["threshold_study"]
rows = [["Threshold", "Bounding-box width", "Equivalent diameter", "Ellipse minor axis", "Minor axis, one global scale"]]
for t in ("Otsu", "fixed 20", "fixed 30", "fixed 45"):
    f = lambda m: f"{ts[t][m]['type']['sd']:.2f} ({ts[t][m]['type']['lo']:+.1f} .. {ts[t][m]['type']['hi']:+.1f})"
    g = ts[t]["ell_minor"]["global"]
    rows.append([t, f("width"), f("eq_diam"), f("ell_minor"), f"{g['sd']:.2f} ({g['lo']:+.1f} .. {g['hi']:+.1f})"])
table(rows, [22, 36, 36, 36, 40], "Diameter error of the 114 random test marbles in % of the type's d_ref: standard "
      "deviation (min .. max). Columns 2-4: one scale per type; last column: one scale for all types.")
P("Otsu's threshold is chosen separately for every image from its histogram, so a strongly coloured marble and a "
  "faint clear one are cut at different heights of their soft edge; this gives a type-dependent size error up to "
  "+10.6 %. A fixed threshold cuts every edge at the same grey level. 20 is too close to the noise, 45 loses parts of "
  "pale marbles; <b>30 with the ellipse minor axis</b> gave the smallest error (sd 1.75 %) and was kept.")
P("The size also depends slightly on where the marble is in the image (Figure 3): the lower part of the disc is "
  "darker, which lowers the edge contrast. Only complete objects whose centre lies in the band y = 205-1005 px are "
  "measured (on average 2 frames per passage) and the median of their minor axes is the diameter in pixels.")
figure("f3_position.png", 130, "Measured size (ellipse minor axis relative to the median of its type) against the "
       "vertical position of the marble centre, all recorded frames. Outside the grey band the scatter grows and the "
       "size drops.")
P("4.4  Calibration: pixels to millimetres", h2)
pm = N["model"]["px_per_mm"]
P("The scale is fitted on the caliper-measured marbles only: for each type, px_per_mm = median over its 60 drops of "
  "(diameter in px / caliper diameter of that marble). One common scale does not work (last column of Table 3, "
  "errors up to ±12 %): the soft edge of a clear or white marble reaches the threshold later than the edge of an "
  f"opaque one, so the same size gives fewer pixels (clear t6: {pm['t6_clear_orange']:.2f} px/mm, opaque t8: "
  f"{pm['t8_orange_swirl']:.2f} px/mm). Since the type is known before the size is checked, one scale per type is "
  "both simple and exact enough.")
rows = [["Type"] + [SHORT[lb].split(" ")[0] for lb in LABELS], ["px per mm"] + [f"{pm[lb]:.2f}" for lb in LABELS]]
table(rows, [24] + [18] * 8, "Size calibration per type (final model, all 60 drops of the 3 caliper marbles).")
P("4.5  Type (lab 5 colour features)", h2)
P("Following lab 5 (mean intensity inside the contour, class separability), each frame is described by nine colour "
  "numbers measured inside the marble mask, shrunk by 20 px so that the blurred edge does not count: the mean blue, "
  "green and red, the mean saturation and brightness (HSV), their standard deviations (speckles, lines and coloured "
  "stripes raise them) and the mean hue. Hue is an angle, so it is averaged as a direction (cosine and sine, weighted "
  "by saturation). The numbers of the measured frames of a passage are averaged. Figure 6 shows that hue and "
  "saturation alone already separate most types; blue solid/speckled and the orange types overlap.")
figure("f6_colour.png", 160, "Mean hue and saturation of every recorded passage; each panel highlights one type (blue) "
       "against all others (grey).")
P("The first rule was the simplest one: the <b>nearest type mean</b>, with each feature measured in standard "
  "deviations of that type. Its evaluation (Section 5.2) showed that one mean per type cannot describe a type whose "
  "marbles differ (blue marbles with and without a yellow swirl). The final rule is <b>k-nearest neighbours</b> "
  "(k = 3): the features are scaled to zero mean and unit standard deviation, the three recorded passages with the "
  "smallest distance vote, and the majority gives the type. The model is simply the table of the "
  f"{N['n_drops']} training passages with their types, stored as a readable JSON file.")
P("4.6  Foreign objects and decision", h2)
P(f"No foreign objects were available for training, so a foreign object is recognised as something that does not "
  f"look like any known marble: the distance to the nearest training passage (root-mean-square difference over the "
  f"nine scaled features) must not exceed {N['model']['foreign_dist']:.2f}. This limit is 1.5 times the largest "
  f"distance that a known marble <i>not in the training data</i> ever had. The object must also be round (lab 5 "
  f"shape features): circularity ≥ {N['model']['min_circ']:.2f} and ellipse axis ratio ≥ {N['model']['min_ratio']:.2f}, "
  f"slightly below the lowest values of real marbles (the ratio is below 1 because of the motion blur). The "
  f"decision is then: foreign → <b>reject_foreign</b>; else diameter = minor axis / px_per_mm of the predicted type, "
  f"outside 0.90-1.10 d_ref → <b>reject_size</b>; else <b>accept</b>.")
P("Every result is appended to the inspection log at once (Appendix A): trial ID, time stamp, ground truth, "
  "predicted type, diameter, allowed range, size result, foreign result, decision, processing time, model and "
  "settings version and the folder with the saved images (all raw frames of the passage and a picture of the "
  "measured object). The ground truth is typed by the operator before each drop (or taken from the folder name in "
  "replay) and is only written to the log; the analysis never sees it, and evaluate.py is the only place where the "
  "two are compared.")

# ================================================================ 5
P("5  Evaluation", h1)
P("5.1  Test protocol", h2)
P(f"All frames of one physical marble are kept together, because drops of the same marble are much more alike than "
  f"drops of different marbles. Two protocols were used: (a) training on caliper marbles 1 and 2 of every type, "
  f"testing on marble 3 ({N['n_m3']} drops) and on the {N['n_test']} random test marbles; (b) leave-one-marble-out "
  f"over all {N['n_marbles']} marbles: every passage is judged by a model built without that marble. The final "
  f"model is trained on all passages, so (b) estimates its performance on new marbles.")
P("5.2  Baseline and improvements", h2)
s, lo = N["split"], N["lomo"]
table([["Type rule", "Marble 3 (trained on 1+2)", "Test marbles (trained on 1+2)", "Leave-one-marble-out"],
       ["Nearest type mean (baseline)", f"{s['nearest_mean']['m3']}/{N['n_m3']}", f"{s['nearest_mean']['test']}/{N['n_test']}",
        f"{lo['nearest_mean']}/{N['n_drops']} ({pct(lo['nearest_mean'], N['n_drops'])})"],
       ["3-nearest neighbours (final)", f"{s['knn']['m3']}/{N['n_m3']}", f"{s['knn']['test']}/{N['n_test']}",
        f"{lo['knn']}/{N['n_drops']} ({pct(lo['knn'], N['n_drops'])})"]],
      [48, 38, 42, 42], "Passages with the correct type.")
P("The baseline confused the pairs that also look alike to a person: blue solid / blue speckled, white with line / "
  "clear catseye and red speckled / clear orange (Figure 4). The following changes were tried, one at a time, and "
  "kept only if they helped on unseen marbles:")
P("• <b>More features</b> (lab 2 Laplacian texture, fraction of dark pixels, of strongly coloured pixels, of grey "
  "pixels, and an <i>opacity</i> value = mean difference to the background inside the marble): although they "
  "separate the confused pairs on average, the nearest-mean rule did not improve (582-583 of 597). Not kept.<br/>"
  "• <b>k-nearest neighbours</b> instead of one mean per type: 594 of 597, the same for k = 1 to 9. Kept (k = 3).<br/>"
  "• <b>Lab 6 CNN</b> (3 convolution + pooling layers as in lab 6, 96 × 96 crops of every measured frame, random flips "
  "and rotations, 25 epochs) in a grouped 5-fold test: 574 of 597, against 593 for k-NN on the same folds, with "
  "minutes of training per fold and no simple explanation. Not kept.<br/>"
  "• <b>Frame votes</b> (every frame as a k-NN example, frames of a passage vote): 595 instead of 594, not stable "
  "for other k. Not kept.", body)
errs = ", ".join(f"{e[0].split('/')[1]} taken for {e[1][:2]}" for e in N["lomo_errors"]["knn"])
P(f"The remaining errors ({errs}) are pale red-speckled marbles with an orange flame and an almost clear t6 marble, "
  f"which are hard to tell apart also by eye.")
figure("f4_confusion.png", 160, "Confusion matrices, leave-one-marble-out over all passages (rows: true type, columns: "
       "predicted). Only the off-diagonal cells are shaded.")
P("5.3  Diameter", h2)
P("Figure 5 shows the diameters measured by the leave-one-marble-out models. All passages lie inside the allowed "
  "range, so no in-tolerance marble was rejected for size. For the caliper marbles the camera and the caliper "
  "disagree by up to 5 % for single marbles (t4 marble 3, t7 marbles 1 and 3), visible as separate clusters; repeated "
  "drops of one marble agree within about 1.3 %, so this is mainly the caliper's view of a not perfectly round "
  "marble, not measurement noise.")
figure("f5_diameters.png", 150, "Measured diameter of every passage (leave-one-marble-out) against the allowed range "
       "of its type.")
m = re.search(r"Stage 3 margins.*?\n(.*?)\n\n", BR, re.S)
rows = [["Type", "Diameter error sd (%)", "Min (%)", "Max (%)", "Worst distance / limit", "Type errors"]]
for line in m.group(1).splitlines()[1:]:
    p = line.split()
    rows.append([SHORT[p[0]], p[1], p[2], p[3], f"{p[5]} / {p[7]}", p[9]])
table(rows, [32, 30, 18, 18, 36, 22], "Margins per type on unseen marbles (leave-one-marble-out; diameter error against "
      "the type's d_ref). Stage 3 needs zero false rejects in 299 new marbles of one type, so the type with the largest "
      "margins to the ±10 % limits and to the foreign limit is the safest choice.")
P("For Stage 3 we choose <b>t5 teal solid</b>: its diameters stay within -2.9 % .. +3.4 % (6.6 % from the nearest "
  "limit), its colour distance is far below the foreign limit, it was never confused, and no other type has a "
  "similar colour. With 299 trials and zero false rejects the one-sided 95 % upper confidence bound of the "
  "false-reject rate is 1 - 0.05^(1/299) = 0.997 %.")
P("5.4  Foreign objects", h2)
lt = re.findall(r"  (t\d_\w+)\s+rejected as foreign\s+(\d+)/(\d+)", BR)
mean_loto = re.search(r"mean: (\d+) % of a never-seen", BR).group(1)
P(f"Two tests were made without real foreign objects. First, each type in turn was left out completely and its "
  f"marbles were shown to a model of the other seven types, i.e. a foreign object that looks like a marble. Only "
  f"{mean_loto} % were rejected on average. Types with a unique colour were always rejected (" +
  ", ".join(f"{SHORT[a].split(' ')[0]} {int(b) * 100 // int(c)} %" for a, b, c in lt if int(b) * 10 >= int(c) * 9) +
  "), blue solid t2 about half of the time (" +
  ", ".join(f"{int(b) * 100 // int(c)} %" for a, b, c in lt if a.startswith("t2")) +
  "), while the others were taken for a similar-looking type (e.g. clear t1 for blue speckled t3, red speckled t4 "
  "for clear orange t6). Second, simulated foreign "
  "objects (Section 5.5) were compared with the known marbles (Figure 7): recoloured balls are far from every known "
  "marble, oval objects are caught by the shape test, but a plain pale grey ball falls inside the white t7 cloud.")
figure("f7_foreign.png", 130, "Distance to the nearest training passage: known marbles judged by models that never saw "
       "them, and the simulated foreign objects. Simulated objects left of the limit are the ovals (rejected by the "
       "shape test) and pale grey balls.")
P("5.5  Real-time program and Stage 1/2 rehearsal", h2)
r, a = N["rehearsal"], N["replay_all"]
P("The live program can also replay recorded passages as if they came from the camera, frame by frame, through "
  "exactly the same detection, analysis and logging code. For Stage 2, oversize marbles were simulated by enlarging "
  "the marble in every frame of a real test passage by 1.25 or 1.35 around its centre (2 per type), and foreign "
  "objects by recolouring solid blue/teal marbles to yellow, green, red, violet, pale grey or dark (18) or squeezing "
  "a marble to an oval (4). All are edited copies; the original recordings were never changed.")
pr = r["per"]
known = [k for k in pr if k.startswith("t")]
P(f"Replaying the {N['n_test']} test marbles and the 38 simulated objects in random order gave {r['n_results']} "
  f"results for {r['n_drops']} objects (none missed, none duplicated). All known marbles were accepted "
  f"({sum(pr[k].get('accept', 0) for k in known)}/{sum(pr[k]['n'] for k in known)}, "
  f"{sum(pr[k]['type_ok'] for k in known)} with the correct type); all {pr['oversize']['n']} oversize marbles were "
  f"rejected for size; {pr['foreign'].get('reject_foreign', 0)} of {pr['foreign']['n']} foreign objects were rejected as "
  f"foreign, {pr['foreign'].get('reject_size', 0)} as out of size and {pr['foreign'].get('accept', 0)} pale grey ball was "
  f"accepted as t7. (The final model includes the test marbles, so these type results are optimistic; the honest "
  f"figure is Section 5.2.) Replaying all {a['n_drops']} recordings mixed gave {a['n_results']} results. The analysis "
  f"took {a['ms_median']:.0f} ms per object (median; max {a['ms_max']:.0f} ms) in a separate thread, while the "
  f"detection needs about 1 ms per frame of the 9.6 ms available at 104 fps.")
P("The replay also found three faults that were then fixed: frames of the 0.6 s bounce window were added to every "
  "passage (80 instead of 14 frames, 2 s analysis), the ground truth of a replayed drop was looked up one drop too "
  "early, and a sudden change of the empty scene merged it into the next passage, which spoilt its background. "
  "The last one led to the motion test in Section 4.1 and to ignoring passages without an object.")

# ================================================================ 6/7
P("6  Limitations", h1)
P("• The live program could not be tested with the camera after the lab day (the lab was closed); it uses the same "
  "pypylon calls and settings file as the recording program, but a live dry run is needed before the demonstration.<br/>"
  "• Foreign objects that look like a known marble (another marble design, a white ball) are not reliably "
  "rejected; only colour and shape are checked, and no real foreign objects were available to tune on.<br/>"
  "• Pale red-speckled and almost clear orange marbles can be confused (3 of 597 passages).<br/>"
  "• Oversize marbles and foreign objects were simulated; real ones may look different (e.g. a much larger marble "
  "might be cut by the image edge in more frames).<br/>"
  "• The calibration is only valid for the frozen camera position, focus and settings.", body)
P("7  Conclusion", h1)
P(f"A short chain of lab methods (background difference, Gaussian filter, fixed threshold, opening and closing, "
  f"convex hull, ellipse fit, mean colours) and a nearest-neighbour vote are enough to inspect falling marbles in "
  f"real time: {pct(N['lomo']['knn'], N['n_drops'])} correct types on marbles never seen in training, diameters "
  f"within ±8 % of d_ref with a ±10 % tolerance, no false rejects, and one log record per object. The evaluation "
  f"steps were as important as the methods: testing the threshold choice showed that Otsu biases the size by type, "
  f"testing the classifier showed that one mean per type is too coarse, and replaying the recordings through the "
  f"live program found three faults before the demonstration.")

# ================================================================ appendix
story.append(PageBreak())
P("Appendix A  Inspection log fields", h1)
table([["Field", "Content"],
       ["trial_id", "run name + running number, e.g. stage1-0007"], ["timestamp", "date and time of the result"],
       ["ground_truth", "label typed by the operator (not used by the analysis)"],
       ["pred_type", "predicted type, or unknown"], ["diameter_mm", "measured diameter"],
       ["size_min_mm, size_max_mm", "allowed range of the predicted type"],
       ["size_result", "in_tolerance / oversize / undersize"], ["foreign_result", "known type, or the reason for foreign"],
       ["decision", "accept / reject_size / reject_foreign"], ["processing_ms", "analysis time of the passage"],
       ["best_match, distance", "nearest type and colour distance (also for rejected objects)"],
       ["n_frames, n_used", "frames in the passage / frames measured"],
       ["model_version, settings_version", "model file version and camera/trigger settings"],
       ["images", "folder with all raw frames and a picture of the measured object"]], [48, 122],
      "Columns of runs/&lt;run&gt;/log.csv (one row per object).")
P("Appendix B  Programs", h1)
table([["File", "Purpose"],
       ["vision.py", "segmentation, measurement and colour features of one passage (labs 2-5)"],
       ["model.py", "calibration, k-NN type rule, foreign rule and decision; model stored as JSON"],
       ["extract.py", "runs vision.py on all recordings once (work/frames.csv)"],
       ["build.py", "evaluation (Section 5) and the final model model_v2.json"],
       ["inspection.py", "the live program (camera) and the replay of recordings; writes the log"],
       ["evaluate.py", "compares a log with its ground truth; stage criteria and error kinds"],
       ["make_test_objects.py", "simulated oversize and foreign objects (edited copies)"],
       ["report/figures.py, make_pdf.py", "figures, numbers and this report"]], [48, 122],
      "Program files (folder v2).")
P("Live demonstration: <font name='Mono'>python inspection.py --run stage1</font> (scene empty at the start; keys 1-8 "
  "ground truth type, 9 oversize, 0 foreign; b new background; q twice to quit), afterwards "
  "<font name='Mono'>python evaluate.py runs/stage1 --dropped 80</font>.")


def page(canvas, doc):
    if doc.page > 1:
        canvas.setFont("Sans", 7.5)
        canvas.setFillColor(INK2)
        canvas.drawString(20 * mm, 12 * mm, "STB600 free-fall marble inspection")
        canvas.drawRightString(190 * mm, 12 * mm, str(doc.page))


out = os.path.join(HERE, "STB600_marble_inspection_report.pdf")
SimpleDocTemplate(out, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
                  title="Free-fall marble inspection", author="STB600 group").build(story, onFirstPage=page, onLaterPages=page)
print("written", out)
