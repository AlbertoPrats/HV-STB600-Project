"""Builds the STB600 project report PDF (reportlab)."""
import sys
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

FIG = Path(sys.argv[1])
OUT = Path(sys.argv[2])
F = "/usr/share/fonts/truetype/liberation/"
pdfmetrics.registerFont(TTFont("Sans", F + "LiberationSans-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", F + "LiberationSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Italic", F + "LiberationSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Sans-BoldItalic", F + "LiberationSans-BoldItalic.ttf"))
pdfmetrics.registerFont(TTFont("Mono", F + "LiberationMono-Regular.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic", boldItalic="Sans-BoldItalic")

ACCENT = colors.HexColor("#1F4E79")
LIGHT = colors.HexColor("#EAF0F6")
GRID = colors.HexColor("#B8C4D0")

body = ParagraphStyle("body", fontName="Sans", fontSize=9.6, leading=13.2, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=8.4, leading=10.8, spaceAfter=0)
cell = ParagraphStyle("cell", parent=body, fontSize=8.2, leading=10.4, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold", textColor=colors.white)
code = ParagraphStyle("code", parent=body, fontName="Mono", fontSize=8.2, leading=10.6, leftIndent=8,
                      backColor=colors.HexColor("#F3F3F3"), borderPadding=(4, 4, 4, 4), spaceBefore=4, spaceAfter=8)
h1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=14.5, leading=18, textColor=ACCENT, spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=11.2, leading=14, textColor=ACCENT, spaceBefore=9, spaceAfter=4)
caption = ParagraphStyle("cap", parent=body, fontName="Sans-Italic", fontSize=8.3, leading=10.5,
                         textColor=colors.HexColor("#444444"), spaceBefore=3, spaceAfter=9)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
title = ParagraphStyle("title", fontName="Sans-Bold", fontSize=22, leading=27, textColor=ACCENT, alignment=TA_CENTER)
subtitle = ParagraphStyle("subtitle", fontName="Sans", fontSize=12, leading=16, alignment=TA_CENTER,
                          textColor=colors.HexColor("#333333"))

W = A4[0] - 40 * mm          # text width
story = []
pending = []          # headings waiting for the next block (kept on the same page)


def add(f):
    if pending:
        inner = list(f._content) if isinstance(f, KeepTogether) else [f]   # no nested KeepTogether
        story.append(KeepTogether(pending + inner))
        pending.clear()
    else:
        story.append(f)


fig_no = [0]
tab_no = [0]


def P(t, st=body):
    add(Paragraph(t, st))


def B(items):
    for t in items:
        add(Paragraph(t, bullet, bulletText="•"))
    story.append(Spacer(1, 4))


def H1(t):
    pending.append(Paragraph(t, h1))


def H2(t):
    pending.append(Paragraph(t, h2))


def fig(path, width, text):
    from PIL import Image as PI
    w, h = PI.open(path).size
    fig_no[0] += 1
    img = Image(str(path), width=width, height=width * h / w)
    add(KeepTogether([img, Paragraph(f"<b>Figure {fig_no[0]}.</b> {text}", caption)]))


def table(rows, widths, text=None, header=True, zebra=True, fs=None):
    st = cell if fs is None else ParagraphStyle("c2", parent=cell, fontSize=fs, leading=fs * 1.27)
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(str(c), cellb if (header and i == 0) else st) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), ACCENT))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(style))
    items = [t]
    if text:
        tab_no[0] += 1
        items.append(Paragraph(f"<b>Table {tab_no[0]}.</b> {text}", caption))
    else:
        items.append(Spacer(1, 8))
    add(KeepTogether(items) if len(rows) < 25 else t)
    if len(rows) >= 25 and text:
        story.append(items[1])


def pipeline_diagram():
    d = Drawing(W, 150)
    boxes = [
        ("Camera", "Basler a2A2448-75ucPRO\n1000 x 384 px, 310 fps", 0, 95),
        ("Grabber", "drop detector\n(capture.py)", 1, 95),
        ("Inspector", "object frames, bounce\nsuppression (demo.py)", 2, 95),
        ("Segmentation", "mask, circle fit, crops\n(marble_vision.py)", 3, 95),
        ("Size", "diameter px -> mm\n(calibration.json)", 3, 15),
        ("Type + foreign", "CNN, CNN check,\ncolour check (cnn.py)", 2, 15),
        ("Decision", "ACCEPT / REJECT_SIZE /\nREJECT_FOREIGN", 1, 15),
        ("Output", "screen + inspection log\n+ evidence images", 0, 15),
    ]
    bw, bh, gap = (W - 3 * 14) / 4, 48, 14
    pos = {}
    for name, sub, col, y in boxes:
        x = col * (bw + gap)
        pos[name] = (x, y)
        d.add(Rect(x, y, bw, bh, fillColor=LIGHT, strokeColor=ACCENT, strokeWidth=1, rx=4, ry=4))
        d.add(String(x + bw / 2, y + bh - 14, name, fontName="Sans-Bold", fontSize=9.5,
                     fillColor=ACCENT, textAnchor="middle"))
        for k, line in enumerate(sub.split("\n")):
            d.add(String(x + bw / 2, y + bh - 27 - 10 * k, line, fontName="Sans", fontSize=7.6,
                         textAnchor="middle"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=ACCENT, strokeWidth=1.3))
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        L = 6
        d.add(Polygon([x2, y2, x2 - L * math.cos(a - 0.4), y2 - L * math.sin(a - 0.4),
                       x2 - L * math.cos(a + 0.4), y2 - L * math.sin(a + 0.4)],
                      fillColor=ACCENT, strokeColor=ACCENT))
    for a, b in (("Camera", "Grabber"), ("Grabber", "Inspector"), ("Inspector", "Segmentation")):
        arrow(pos[a][0] + bw, 95 + bh / 2, pos[b][0], 95 + bh / 2)
    sx = pos["Segmentation"][0] + bw / 2
    arrow(sx, 95, sx, 15 + bh)                       # segmentation -> size
    arrow(pos["Segmentation"][0] + 6, 95, pos["Type + foreign"][0] + bw - 6, 15 + bh)   # -> type
    arrow(pos["Size"][0], 15 + bh / 2, pos["Type + foreign"][0] + bw, 15 + bh / 2)
    arrow(pos["Type + foreign"][0], 15 + bh / 2, pos["Decision"][0] + bw, 15 + bh / 2)
    arrow(pos["Decision"][0], 15 + bh / 2, pos["Output"][0] + bw, 15 + bh / 2)
    d.add(String(sx + 4, 78, "", fontName="Sans", fontSize=7))
    fig_no[0] += 1
    add(KeepTogether([d, Paragraph(
        f"<b>Figure {fig_no[0]}.</b> Processing chain of the inspection program. The grabber, the inspector "
        "and the display run in separate threads, so the analysis never slows down the image acquisition.",
        caption)]))


def on_page(c, doc):
    c.saveState()
    c.setFont("Sans", 7.8)
    c.setFillColor(colors.HexColor("#666666"))
    c.drawString(20 * mm, 12 * mm, "STB600 final project: free-fall marble inspection")
    c.drawRightString(A4[0] - 20 * mm, 12 * mm, f"page {doc.page}")
    c.restoreState()


# =====================================================================================
story.append(Spacer(1, 55 * mm))
P("Free-fall marble inspection", title)
story.append(Spacer(1, 6))
P("STB600 Sensor Technology and Image Analysis: final project report", subtitle)
story.append(Spacer(1, 4))
P("University West, December 2026", subtitle)
story.append(Spacer(1, 16 * mm))
P("This report describes the machine-vision system built for the project: how the images are acquired, "
  "how each falling object is measured, classified and accepted or rejected, how the system was tested, "
  "and what every file of the code does. All code, the trained model and the test logs are in the "
  "project repository.", ParagraphStyle("abs", parent=body, alignment=TA_CENTER, leftIndent=18 * mm,
                                        rightIndent=18 * mm, fontSize=10, leading=14))
story.append(Spacer(1, 12 * mm))
table([["Summary", ""],
       ["Task", "Inspect marbles falling through a pipe: type (8 types), diameter, size tolerance (±10 %), "
                "foreign objects, accept/reject, one result per item, inspection log"],
       ["Camera", "Basler a2A2448-75ucPRO (IMX547, global shutter), 1000 x 384 px ROI at 310 fps"],
       ["Size", "Robust circle fit on the segmented outline; per-type pixel-to-mm calibration from caliper "
                "measurements; 223/223 validation and test drops within ±10 % (max error 6.96 %)"],
       ["Type", "MobileNetV2 (ImageNet, frozen) + softmax layer: 111/111 test drops correct"],
       ["Foreign objects", "CNN feature distance (Mahalanobis + k-NN), confidence and a colour check"],
       ["Tests", "Replay of all 738 recorded drops: 738/738 single, correct results; 5 live dry runs in the "
                 "lab (152 items): no crashes, all foreign objects rejected"],
       ["Processing time", "~270-300 ms per item (median); items arrive ~2 s apart"]],
      [32 * mm, W - 32 * mm], header=True)
story.append(PageBreak())

# =====================================================================================
H1("1. Task and requirements")
P("Marbles of eight known types are dropped one at a time through a pipe and pass in front of the camera. "
  "For every item that passes, the system must report exactly one result: the predicted marble type, the "
  "measured diameter, whether the diameter is within ±10 % of the reference diameter d<sub>ref</sub> of "
  "that type, whether the item is a foreign object (an unknown marble or something else), and the final "
  "accept/reject decision. Every result is written to an inspection log, with a reference to the saved "
  "images. The program runs for the whole demonstration without being restarted.")
P("The eight marble types (Figure 1) and their reference diameters are given in Table 2 (Section 5). "
  "The rig (pipe, light and camera mount) could not be modified, and no calibration object was available, "
  "so the scale had to be calibrated from the marbles themselves.")
fig(FIG / "types.jpg", W, "The eight marble types, as the classifier sees them (scale-normalised crops from "
    "the camera).")

H1("2. Image acquisition")
H2("2.1 Camera and settings")
P("The camera is a Basler a2A2448-75ucPRO (Sony IMX547 colour sensor, global shutter, USB3), read with "
  "<i>pypylon</i>. It is mounted sideways, so the falling marbles move from right to left in the image. "
  "The sensor's frame rate depends only on the number of rows read out, so a wide, short region of "
  "interest (ROI) covering the pipe is used: 1000 x 384 px, which gives 310 frames per second. At this "
  "rate a marble falling at about 130 px per frame is seen whole in 4-6 consecutive frames (Figure 2).")
B(["<b>Exposure 50 µs</b>: short enough that a falling marble shows no motion blur.",
   "<b>Gain 12 dB</b>: compensates for the short exposure.",
   "<b>BayerRG8</b> raw format (1 byte per pixel, a third of the USB load of RGB); frames are converted to "
   "colour on the computer with OpenCV (<font face='Mono'>cv2.COLOR_BayerBG2BGR</font>).",
   "A one-shot white balance on the empty pipe; all settings are stored in "
   "<font face='Mono'>acquisition/camera_settings.json</font> and loaded unchanged by every program."])
fig(FIG / "sequence.jpg", W * 0.92, "One drop (type T3 Blue speckled) recorded at 310 fps: consecutive frames "
    "of the ROI, the marble moving from right to left. The frames before and after the passage are also "
    "kept (pre/post frames).")
H2("2.2 Drop detection")
P("Every frame is compared with a running background of the empty pipe. To keep this cheap (about 0.1 ms "
  "per frame), the raw frame is shrunk 4 times; the detector counts the pixels that differ from the "
  "background by more than 25 grey levels. When at least 640 pixels differ, the frame is <i>active</i>. "
  "The frames from 4 frames before the first active frame to 4 frames after the last one form one "
  "<i>event</i>, which is passed on for analysis. The background is updated only while the pipe is empty, "
  "so it follows slow light changes but never learns a marble.")
P("Not every event is a new item: a marble can bounce back into view after landing, and the impact shakes "
  "the rig. These events are filtered out later by the inspector (Section 3.3).")

H1("3. Image analysis of one item")
pipeline_diagram()
H2("3.1 Segmentation")
P("All programs (dataset builder, calibration, training and the demo) use the same functions in "
  "<font face='Mono'>inspection/marble_vision.py</font>, so the images the classifier was trained on are "
  "produced exactly like the ones it sees in the demo. For each frame of an event (Figure 4):")
B(["<b>Shake compensation</b>: when a marble lands, the rig shakes and the image shifts by up to ~5 px. "
   "The shift between frame and background is measured with phase correlation and the background is "
   "shifted to match, so the shake does not appear as an object.",
   "<b>Colour difference</b>: for every pixel the largest of the three |frame - background| channel "
   "differences. Using colour instead of brightness makes light but coloured marbles (e.g. red speckled) "
   "stand out against the light background.",
   "<b>Mask</b>: difference &gt; 30, then a small opening (noise), a closing with a 15 px disk (bridges "
   "the broken rim of clear marbles), hole filling and a final opening. The largest blob is the object.",
   "<b>Whole object test</b>: solidity (area / convex hull area) ≥ 0.90, equivalent diameter ≥ 60 px "
   "(~4.5 mm) and not cut by the left/right image edge, i.e. the object is entirely in view. Touching the "
   "top/bottom edge is allowed, because marbles sometimes fall along the pipe wall.",
   "<b>Circle fit</b>: a robust least-squares (Kasa) circle fit on the outline, ignoring points on the "
   "image edge and outliers such as the shadow, gives the centre and the diameter in pixels.",
   "<b>Crop</b>: a square crop centred on the circle with side 1.25 x the diameter, resized to 224 x 224 px. "
   "The crop is <i>scale-normalised</i>: the classifier judges only the appearance, while the size is "
   "judged by the measured diameter."])
fig(FIG / "segmentation.jpg", W, "Segmentation of one frame: (a) empty-pipe background, (b) frame, "
    "(c) colour difference, (d) mask after morphology, (e) outline (yellow) and fitted circle (red), "
    "(f) scale-normalised crop given to the classifier.")
H2("3.2 Frames used per item")
P("An event can contain the passage and, later, a bounce back into view. Only the <b>first passage</b> "
  "(the first run of consecutive whole-object frames) is used. Within it, frames where the outline is cut "
  "by the top or bottom edge are used only if there is no uncut frame. The diameter of the item is the "
  "median of the per-frame circle diameters; the type is decided from the crops of these frames together.")
H2("3.3 Bounces and noise")
P("Events without a whole object (rig shake, noise) are ignored. An event with an object is ignored as a "
  "bounce if it starts less than 0.6 s after the end of the previous event, or less than 2.0 s after it "
  "while the object is not falling fast (falling = moving right to left faster than 60 px per frame; real "
  "drops move at 97-136 px per frame, bounces roll, hop or move upwards). Each ignored event is written to "
  "<font face='Mono'>suppressed.csv</font> with the reason. Tested on all 883 recorded events, these rules "
  "gave every one of the 738 drops exactly one result. Items must therefore be dropped at least ~2 s apart.")

H1("4. Dataset")
P("The training data were recorded with the same rig and camera settings as the demo, in three capture "
  "sessions, using all marbles of every type. <font face='Mono'>acquisition/capture.py</font> saved each "
  "detected event (raw frames + timestamps); <font face='Mono'>acquisition/flag_events.py</font> then "
  "labelled every event automatically:")
table([["Category", "Events", "Meaning", "Used"],
       ["clean", "615", "single right-to-left passage", "yes"],
       ["shake_tail", "123", "clean passage, then the event runs on because the rig shakes", "yes"],
       ["bounce", "95", "marble back in view shortly after a drop (same drop)", "no"],
       ["no_marble", "50", "no marble in any frame (rig shake)", "no"],
       ["total", "883", "738 usable drops of the 8 types (77-98 per type)", ""]],
      [24 * mm, 16 * mm, W - 56 * mm, 16 * mm], "Recorded events by category.")
P("<font face='Mono'>dataset_tools/build_dataset.py</font> turns the 738 drops into 4202 crops (every "
  "whole-object frame of the first passage) with the functions of Section 3. The data are split <b>by "
  "drop</b>, never by frame (the frames of one drop are near-duplicates), stratified per type, about "
  "70/15/15 % with a fixed random seed:")
table([["Split", "Drops", "Crops", "Used for"],
       ["train", "515", "2942", "classifier, calibration, colour references"],
       ["validation", "112", "636", "early stopping, foreign-object thresholds"],
       ["test", "111", "624", "final evaluation only"]],
      [26 * mm, 18 * mm, 18 * mm, W - 62 * mm], "Train / validation / test split.")

H1("5. Size measurement and calibration")
P("No calibration object was available, so the standard marbles themselves were used as calibration "
  "objects. Three marbles of each type were measured three times with a caliper "
  "(<font face='Mono'>data/reference_measurements.csv</font>); d<sub>ref</sub> is the mean of the nine "
  "readings and the allowed range is 0.90-1.10 x d<sub>ref</sub>.")
P("<font face='Mono'>inspection/calibrate.py</font> measures every training drop exactly as the demo does "
  "and computes the scale (pixels per mm) <b>per type</b> = median drop diameter in pixels / d<sub>ref</sub>. "
  "A per-type scale corrects a small type-dependent bias of the segmentation: clear marbles have a weaker "
  "rim and measure about 4 % smaller than opaque ones. For foreign objects, which have no type, the global "
  "scale (median of the per-type values, 13.34 px/mm) is used. The validation and test drops, never used "
  "for the scale, were all measured within tolerance (mean error +0.3 %, standard deviation 2.1 %, "
  "largest error 6.96 %).")
table([["Type", "d<sub>ref</sub> (mm)", "Allowed range (mm)", "Scale (px/mm)", "Largest val/test error"],
       ["T1 Clear catseye", "16.01", "14.41 - 17.61", "13.22", "4.21 %"],
       ["T2 Blue solid", "16.46", "14.81 - 18.10", "13.58", "4.41 %"],
       ["T3 Blue speckled", "15.83", "14.25 - 17.42", "13.45", "3.58 %"],
       ["T4 Red speckled", "15.97", "14.37 - 17.56", "13.17", "5.78 %"],
       ["T5 Teal solid", "15.81", "14.23 - 17.39", "13.47", "5.02 %"],
       ["T6 Clear orange", "15.96", "14.36 - 17.55", "12.85", "3.07 %"],
       ["T7 White swirl", "16.31", "14.68 - 17.94", "13.22", "5.12 %"],
       ["T8 Orange swirl", "15.64", "14.08 - 17.21", "13.59", "6.96 %"]],
      [34 * mm, 22 * mm, 34 * mm, 26 * mm, W - 116 * mm],
      "Reference diameters (caliper), allowed ranges, image scale per type and the largest diameter error "
      "on the validation and test drops (223 drops, all within ±10 %).")
P("At inspection time the diameter in pixels is converted with the scale of the <i>predicted</i> type and "
  "compared with that type's allowed range: outside it, the item is rejected as out of tolerance.")

H1("6. Type classification")
P("The type is decided by a convolutional neural network (<font face='Mono'>inspection/cnn.py</font>). "
  "A MobileNetV2 pretrained on ImageNet turns each 224 x 224 crop into a vector of 1280 features (the "
  "<i>embedding</i>); a softmax layer trained on our crops turns the embedding into the probabilities of "
  "the 8 types. The pretrained network is kept frozen: with ~500 training drops, fine-tuning it gains "
  "little, and fixed features make the foreign-object tests below honest.")
B(["<b>Augmentation</b>: every training crop plus 6 modified copies (random rotation 0-360°, flips, scale "
   "±8 %, shift ±4 %, brightness, contrast and colour gains, sensor noise, and in 35 % of the copies a cut "
   "at the top or bottom edge, like a marble falling along the pipe wall).",
   "<b>Training</b>: dropout + L2 regularisation, early stopping on the validation loss.",
   "<b>Per item</b>: the probabilities of the item's crops are averaged; the type is the most probable "
   "one, the confidence is its probability."])
P("Result: <b>111 of 111 test drops</b> and 112 of 112 validation drops classified correctly (99.84 % of "
  "the single test crops). The lowest confidence of a test drop was 0.905.")

H1("7. Foreign-object detection")
P("A softmax classifier always answers with one of the known types, even for a screw. Foreign objects are "
  "therefore detected separately. An item is rejected as foreign if <b>any</b> of three checks fails:")
B(["<b>CNN check</b> (is it near the known marbles?): the Mahalanobis distance of the item's embedding to "
   "the mean embedding of the predicted type (shared Ledoit-Wolf covariance), and the k-nearest-neighbour "
   "distance (1 - mean cosine similarity to the 5 nearest training embeddings). Each has a threshold of "
   "1.25 x the largest score of a validation drop; the item's score is the larger of the two ratios. "
   "Foreign if the score is above <b>1.15</b>.",
   "<b>Confidence</b>: foreign if the type probability is below <b>0.60</b> (the item looks like no type "
   "in particular).",
   "<b>Colour check</b> (does the colour match the predicted type?): the network recognises pattern more "
   "than colour, so every item is also compared with the colours of its predicted type. The colour "
   "fingerprint is a 16 x 16 histogram of the a* and b* channels of the Lab colour space (lightness L* is "
   "ignored, so brightness changes do not matter) of the pixels inside the marble. The distance to the "
   "type's mean training fingerprint is the Hellinger distance (0 = same colours, 1 = no overlap). "
   "Threshold per type = 1.5 x the largest distance of a real training/validation drop of that type, "
   "at least 0.30."])
P("The thresholds were set from the validation data only, with margins for the change of conditions "
  "between recording and demonstration. The screen and the log show every score together with its "
  "threshold.")
H2("7.1 Tests of the foreign-object detection")
table([["Test", "Result"],
       ["Images that are not marbles: 200 empty-pipe crops, 200 CIFAR-10 images", "400 / 400 rejected"],
       ["Real test marbles of the 8 types", "0 / 111 rejected (largest score 0.85 of its threshold, "
                                            "largest colour distance 0.67 of its threshold)"],
       ["Unknown marble type: the CNN refitted on 7 types, the 8th type unseen (repeated for each type); "
        "CNN check only", "32 / 111 unseen drops rejected, 0 known drops rejected. Misses are look-alike "
                          "pairs: blue/teal solid, the two clear types, the two speckled types"],
       ["T3 Blue speckled recoloured digitally to green, yellow, red, purple and cyan (93 drops each)",
        "CNN check alone: up to 100 % accepted (green). With the colour check: 0 % accepted"],
       ["2222 fictional marbles: the 8 types digitally modified in hue, saturation, brightness, colour "
        "channels, or combined from two types", "68 % rejected; hue changes of 40° or more almost all "
                                                  "rejected for 6 of 8 types; greyscale versions all rejected"]],
      [W * 0.52, W * 0.48], "Tests of the foreign-object detection on recorded data.")
fig(FIG / "fictional.png", W, "Examples of fictional marbles used as test items (rows: the 8 types; "
    "columns: original, hue shifts, greyscale, saturation and brightness changes, channel swaps). Only the "
    "marble is modified, the background is untouched.")
P("Known limits: (1) T1 Clear catseye is mostly clear glass with a small coloured insert, so a recoloured "
  "T1 changes its colour fingerprint little and was still accepted in most cases; (2) brightness and "
  "saturation changes are accepted on purpose, because the colour check ignores lightness to be robust to "
  "lighting; (3) a grey metal object scored 1.12 in a dry run, close to the CNN threshold of 1.15, and "
  "grey passes the colour check of the white type T7.")

H1("8. Decision and inspection program")
P("<font face='Mono'>inspection/demo.py</font> is the program used in the demonstration. It starts the "
  "camera with the saved settings, loads the model and the calibration, and then runs without any "
  "operator input except <b>Space</b> (arm/disarm; arming also takes a fresh image of the empty pipe). "
  "Each item goes through these rules, in order:")
table([["Condition", "Result"],
       ["no whole object in any frame", "ignored (rig shake, noise)"],
       ["object too soon after the previous event (Section 3.3)", "ignored (bounce)"],
       ["CNN check, confidence or colour check fails", "REJECT_FOREIGN"],
       ["diameter outside 0.9-1.1 x d<sub>ref</sub> of the predicted type", "REJECT_SIZE"],
       ["otherwise", "ACCEPT"]],
      [W * 0.62, W * 0.38], "Decision rules.")
fig(FIG / "screen_accept.png", W * 0.86, "The demo screen: live camera view (red frame = drop in view), "
    "status line, the last item in large (two of its crops, type, confidence, diameter against the "
    "allowed range, tolerance verdict, both foreign checks with their thresholds, decision) and the last 8 "
    "results. Rebuilt from the logged items of dry run 5 in the lab.")
fig(FIG / "screen_foreign.png", W * 0.86, "The same screen after a foreign object (a crumpled piece of blue "
    "paper of marble size): both the CNN check (1.77 &gt; 1.15) and the colour check (0.69 &gt; 0.30) fail, "
    "so the item is rejected as foreign; its size is not judged.")
H2("8.1 Inspection log")
P("Each session writes a folder <font face='Mono'>data/inspection_logs/live_&lt;date_time&gt;/</font>. "
  "The exported log <font face='Mono'>inspection_log_export.csv</font> has one record per item:")
table([["Column(s)", "Content"],
       ["trial_id, timestamp", "item number (T0001, ...) and time"],
       ["gt_label", "ground-truth label, merged from the separate ground_truth.csv"],
       ["predicted_type, confidence", "type and its probability"],
       ["diameter_mm, diameter_px, nominal_mm, allowed_min_mm, allowed_max_mm", "measurement and range"],
       ["size_result", "in_tolerance / undersize / oversize"],
       ["foreign_result, foreign_score, foreign_threshold, colour_distance, colour_threshold",
        "known_type / foreign, with both checks and their thresholds"],
       ["decision", "ACCEPT / REJECT_SIZE / REJECT_FOREIGN"],
       ["processing_ms, latency_ms", "analysis time; time from the end of the drop to the result"],
       ["n_frames_used, partial_view", "frames used for the item; item seen only cut by the edge"],
       ["model_version, settings_version", "model and settings identifiers (a hash of camera settings, "
                                           "calibration and thresholds)"],
       ["image_ref", "folder items/&lt;trial_id&gt;/ with the evidence image and the raw frames"]],
      [W * 0.45, W * 0.55], "Columns of the exported inspection log.")
P("<b>Ground truth is kept separate from the model input.</b> The program's own log "
  "(<font face='Mono'>inspection_log.csv</font>) contains no ground truth; the labels are in "
  "<font face='Mono'>ground_truth.csv</font>, which is filled in after the demonstration from the trial "
  "list (no labels can be entered during the run). The command below then merges both into the export and "
  "counts each error type separately (wrong type, false rejection for size or as foreign, false "
  "acceptance, rejection for the wrong reason) in <font face='Mono'>evaluation.txt</font>:")
P("python inspection/demo.py --export data/inspection_logs/live_&lt;date_time&gt;", code)
fig(FIG / "evidence_T0008.jpg", W * 0.8, "Evidence image saved with every item (here an accepted T3): the "
    "crops used and a summary line with all values.")

H1("9. Results")
H2("9.1 Offline replay of the recorded drops")
P("Besides the live mode, <font face='Mono'>demo.py --replay</font> feeds recorded events through the "
  "<i>same</i> program (grabber, detector, inspector, decision) instead of the camera, including the "
  "bounces and shake events that followed each drop, at their real timestamps. This was used to test the "
  "complete program before the lab sessions.")
table([["Replay", "Items", "Result"],
       ["all 738 drops (+145 bounce/shake events)", "738", "738 results, 0 missed, 0 duplicates, all "
        "ACCEPT with the correct type; 132 bounce/shake events correctly ignored; diameters 738/738 within "
        "±10 %; processing time median 269 ms"],
       ["test split, final model with colour check", "111", "111/111 ACCEPT with the correct type, 0 errors; "
        "processing time median 304 ms"]],
      [W * 0.34, 14 * mm, W * 0.66 - 14 * mm], "Replay results.")
H2("9.2 Live dry runs in the lab")
P("The complete system was tested live in the lab with the real camera, dropping marbles of all types and "
  "various foreign objects (paper balls, a screw, a pipe fitting, a crumpled object of marble size):")
table([["Run", "Settings", "Items", "Accepted", "Rejected as foreign"],
       ["1", "CNN threshold 1.00, no colour check", "3", "3", "0"],
       ["2", "CNN threshold 1.00, no colour check", "42", "30", "12 (paper balls, pipe fitting)"],
       ["3", "final settings", "43", "38 (all 8 types)", "5 (paper balls, screw, crumpled object)"],
       ["4", "final settings", "49", "42", "7 (paper balls, screw)"],
       ["5", "final settings", "15", "13 (all 8 types)", "2 (paper balls)"]],
      [11 * mm, 52 * mm, 14 * mm, 30 * mm, W - 107 * mm],
      "Live dry runs. Every foreign object was rejected and every marble was accepted with a plausible type "
      "and size, judged from the evidence images.")
P("In the runs with the final settings, real marbles reached at most 0.68 of the CNN threshold and, except "
  "for one teal marble (0.94), at most 0.90 of the colour threshold. The program never stopped or "
  "crashed in runs 2-5. The processing time was 280-300 ms per item (median), so each result is on "
  "the screen well before the next item arrives.")

H1("10. Files of the project")
P("The repository is organised in folders by function. All programs run in a Python 3 environment with "
  "OpenCV, NumPy, TensorFlow/Keras, scikit-learn and pypylon.")
H2("10.1 acquisition/: camera and recording")
table([["File", "What it does"],
       ["cam_config.py", "Interactive camera setup, run once at the rig: draw the ROI with the mouse, set "
        "exposure, gain and white balance and tune the drop detector with the keyboard while watching the "
        "live image. Saves camera_settings.json. Also contains the DropDetector used by all programs."],
       ["camera_settings.json / .pfs", "The saved camera settings (ROI, exposure, gain, white balance, "
        "pixel format) and detector parameters; .pfs is the same in Basler's own format. Loaded unchanged "
        "by capture.py and demo.py."],
       ["capture.py", "Records the dataset: detects every drop and saves its frames and timestamps under "
        "data/raw/&lt;label&gt;/. Also provides the Grabber thread (frame grabbing + event assembly) that "
        "demo.py uses."],
       ["flag_events.py", "Labels every recorded event as clean, shake_tail, bounce or no_marble and lists "
        "the frames that contain the whole marble (data/raw/flags.csv). Read-only on the data."]],
      [36 * mm, W - 36 * mm])
H2("10.2 dataset_tools/")
table([["File", "What it does"],
       ["build_dataset.py", "Builds the training dataset data/dataset/: the scale-normalised crops of every "
        "drop (made with marble_vision.py, exactly as in the demo), the split by drop "
        "(train/val/test), manifest.csv (one row per crop) and splits.csv (one row per drop)."],
       ["fictional_marbles.py", "Test tool: makes the 2222 fictional marbles of Section 7.1 by modifying "
        "test crops (hue, saturation, brightness, channel swaps, two-type hybrids) and runs them through the "
        "classifier. Results in data/fictional/."]],
      [36 * mm, W - 36 * mm])
H2("10.3 inspection/: the inspection system")
table([["File", "What it does"],
       ["demo.py", "The inspection program (Section 8): live mode with the camera, replay mode for offline "
        "tests, and --export to evaluate a finished session. Contains the inspector thread, the bounce "
        "rules, the decision, the display and the inspection log."],
       ["marble_vision.py", "Shared image analysis (Section 3): background, shake compensation, "
        "segmentation, whole-object test, circle fit, first passage, crops. Used by every other program."],
       ["calibrate.py", "Computes the reference diameters and the pixel-to-mm scales from the caliper "
        "measurements and the training drops, validates them on the validation and test drops, and writes "
        "calibration.json."],
       ["calibration.json", "Calibration used by the demo: d<sub>ref</sub>, allowed ranges, caliper "
        "readings, scales per type and global, validation statistics."],
       ["cnn.py", "Classifier and foreign-object detection (Sections 6-7): training "
        "(<font face='Mono'>cnn.py train</font>), colour references (<font face='Mono'>cnn.py colour</font>), "
        "and the classify() function used by the demo."]],
      [36 * mm, W - 36 * mm])
H2("10.4 inspection/models/: the trained model")
table([["File", "What it does"],
       ["marble_cnn.keras", "The trained network (MobileNetV2 + softmax layer): crop -> type probabilities "
        "and embedding."],
       ["ood_stats.npz", "Statistics of the CNN check: mean embedding per type, covariance (precision "
        "matrix), and the training embeddings for the k-NN distance."],
       ["colour_ref.npz", "Colour fingerprint of each type for the colour check."],
       ["model_info.json", "Type names, model version, all thresholds, training settings and metrics."],
       ["report.txt", "Training and test report (accuracy, confusion matrix, foreign-object tests)."],
       ["embeddings_cache.npz, keras_home/", "Only for retraining: cached embeddings and the ImageNet weights "
        "(not needed to run the model; not in the repository)."]],
      [36 * mm, W - 36 * mm])
H2("10.5 data/ and results/")
table([["Folder / file", "What it is"],
       ["data/raw/", "All recorded events (raw Bayer frames + meta.json), empty-pipe backgrounds, events.csv, "
        "flags.csv, the settings of each session (4.5 GB, not in the repository)."],
       ["data/reference_measurements.csv", "Caliper measurements: 3 marbles x 3 readings per type."],
       ["data/dataset/", "The training dataset made by build_dataset.py (crops, manifest.csv, splits.csv)."],
       ["data/fictional/", "Results and example images of the fictional marble test."],
       ["data/inspection_logs/", "The log folders written by demo.py (one per session)."],
       ["results/", "Copies of the logs of all test sessions: results/replay/ (offline replays) and "
        "results/live/ (dry runs in the lab, with the evidence image of every item); index in "
        "results/README.md."]],
      [54 * mm, W - 54 * mm])
H2("10.6 How to run")
P("# demonstration (camera connected; Space = arm)<br/>"
  "python inspection/demo.py<br/>"
  "# after the demonstration: fill in ground_truth.csv, then<br/>"
  "python inspection/demo.py --export data/inspection_logs/live_&lt;date_time&gt;<br/>"
  "# offline test on recorded drops<br/>"
  "python inspection/demo.py --replay --split test --gui<br/>"
  "# rebuild everything from the recorded data<br/>"
  "python acquisition/flag_events.py<br/>"
  "python dataset_tools/build_dataset.py<br/>"
  "python inspection/calibrate.py<br/>"
  "python inspection/cnn.py train<br/>"
  "python inspection/cnn.py colour", code)

doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                      bottomMargin=20 * mm, title="Free-fall marble inspection - STB600 final project",
                      author="STB600 project group", subject="STB600 final project report")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])
doc.build(story)
print("written", OUT)
