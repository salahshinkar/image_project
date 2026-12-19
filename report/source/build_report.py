"""Build the IEEE-style technical report (two columns, Times) with ReportLab."""

import os
import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(sys.argv[1])  # image_project
OUT = Path(sys.argv[2])  # PDF path
DIAGRAM = Path(sys.argv[3])  # block diagram PNG
EXP = ROOT / "experiments"
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"  # Times New Roman

for name, file in (
    ("Times", "times"),
    ("Times-B", "timesbd"),
    ("Times-I", "timesi"),
    ("Times-BI", "timesbi"),
):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{file}.ttf")))
pdfmetrics.registerFontFamily(
    "Times", normal="Times", bold="Times-B", italic="Times-I", boldItalic="Times-BI"
)

PAGE_W, PAGE_H = letter
MARGIN_X, TOP, BOTTOM = 0.625 * inch, 0.75 * inch, 0.8 * inch
GAP = 0.25 * inch
COL_W = (PAGE_W - 2 * MARGIN_X - GAP) / 2
FULL_W = PAGE_W - 2 * MARGIN_X
BODY_H = PAGE_H - TOP - BOTTOM

body = ParagraphStyle(
    "body",
    fontName="Times",
    fontSize=10,
    leading=11.6,
    alignment=TA_JUSTIFY,
    firstLineIndent=10,
    spaceAfter=0,
)
body_first = ParagraphStyle("body_first", parent=body, firstLineIndent=0)
bullet = ParagraphStyle(
    "bullet", parent=body, firstLineIndent=0, leftIndent=12, bulletIndent=3, spaceAfter=1
)
h1 = ParagraphStyle(
    "h1",
    fontName="Times",
    fontSize=10,
    leading=12,
    alignment=TA_CENTER,
    spaceBefore=8,
    spaceAfter=4,
)
h2 = ParagraphStyle(
    "h2",
    fontName="Times-I",
    fontSize=10,
    leading=12,
    alignment=TA_LEFT,
    spaceBefore=5,
    spaceAfter=2,
)
caption = ParagraphStyle(
    "caption",
    fontName="Times",
    fontSize=8,
    leading=9.4,
    alignment=TA_JUSTIFY,
    spaceBefore=3,
    spaceAfter=8,
)
table_title = ParagraphStyle(
    "ttitle",
    fontName="Times",
    fontSize=8,
    leading=9.6,
    alignment=TA_CENTER,
    spaceBefore=6,
    spaceAfter=3,
)
cell = ParagraphStyle("cell", fontName="Times", fontSize=7.6, leading=8.8, alignment=TA_LEFT)
cell_c = ParagraphStyle("cell_c", parent=cell, alignment=TA_CENTER)
title = ParagraphStyle(
    "title", fontName="Times", fontSize=22, leading=26, alignment=TA_CENTER, spaceAfter=10
)
authors = ParagraphStyle(
    "authors", fontName="Times", fontSize=10, leading=12.5, alignment=TA_CENTER
)
abstract = ParagraphStyle(
    "abstract", fontName="Times-B", fontSize=9, leading=10.6, alignment=TA_JUSTIFY
)
refs = ParagraphStyle(
    "refs",
    fontName="Times",
    fontSize=8,
    leading=9.4,
    leftIndent=16,
    firstLineIndent=-16,
    alignment=TA_JUSTIFY,
    spaceAfter=1.5,
)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
state = {"section": 0, "sub": 0, "fig": 0, "table": 0}
story = []


def P(text, style=body):
    story.append(Paragraph(text, style))


def section(name):
    state["sub"] = 0
    label = ROMAN[state["section"]]
    state["section"] += 1
    big, small = name[0], name[1:].upper()
    story.append(Paragraph(f"{label}. {big}<font size=8>{small}</font>", h1))


def sub(name):
    letter_ = "ABCDEFGHIJ"[state["sub"]]
    state["sub"] += 1
    story.append(Paragraph(f"{letter_}. {name}", h2))


def bullets(items):
    for item in items:
        story.append(Paragraph(item, bullet, bulletText="\u2022"))


def next_fig():
    state["fig"] += 1
    return state["fig"]


def figure(path, text, width=COL_W):
    number = next_fig()
    w, h = PILImage.open(path).size
    image = Image(str(path), width=width, height=width * h / w)
    story.append(
        KeepTogether([Spacer(1, 3), image, Paragraph(f"Fig. {number}. {text}", caption)])
    )
    return number


def table(title_text, rows, widths, header=True, align_numbers=True, size=None):
    state["table"] += 1
    number = ROMAN[state["table"] - 1]
    data = []
    for r, row in enumerate(rows):
        line = []
        for c, value in enumerate(row):
            style = cell_c if (c > 0 and align_numbers) else cell
            if r == 0 and header:
                value = f"<b>{value}</b>"
            line.append(Paragraph(str(value), style))
        data.append(line)
    t = Table(data, colWidths=widths, hAlign="CENTER")
    t.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 1.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    f"TABLE {number}<br/><font size=7.6>{title_text.upper()}</font>",
                    table_title,
                ),
                t,
                Spacer(1, 6),
            ]
        )
    )
    return number


# Full-width figures are drawn at the top of a page by its template --------------------

WIDE = {}  # template name -> list of (path, caption text, height)


def wide(name, items):
    """Reserve full-width figures for the top of the next page that uses template name."""
    placed = []
    for path, text, scale in items:
        number = next_fig()
        w, h = PILImage.open(path).size
        width = FULL_W * scale
        placed.append((path, f"Fig. {number}. {text}", width, width * h / w))
    WIDE[name] = placed
    return [int(p[1].split(".")[1]) for p in placed]


def draw_wide(canvas, items):
    y = PAGE_H - TOP
    for path, text, width, height in items:
        x = MARGIN_X + (FULL_W - width) / 2
        y -= height
        canvas.drawImage(str(path), x, y, width, height)
        para = Paragraph(text, caption)
        _, ph = para.wrap(FULL_W, 200)
        y -= 3
        para.drawOn(canvas, MARGIN_X, y - ph)
        y -= ph + 8
    return PAGE_H - TOP - y


def wide_height(items):
    total = 0
    for _, text, _, height in items:
        _, ph = Paragraph(text, caption).wrap(FULL_W, 200)
        total += height + 3 + ph + 8
    return total


def footer(canvas, doc):
    canvas.setFont("Times", 8)
    canvas.drawCentredString(PAGE_W / 2, 0.45 * inch, str(doc.page))


# ======================================================================================
# Content
# ======================================================================================

story.append(
    Paragraph(
        "Polyp Segmentation in Colonoscopy Images: Classical "
        "Image-Processing Pipelines Compared with Learned Models",
        title,
    )
)
story.append(
    Paragraph(
        "Salah Saber (24102100), Firas Mazen Abdelwahab (23101873), Omar Hany (24100597),<br/>"
        "Omar Ehab (24100589), Abdullah Salah (24100580)<br/>"
        "<i>CSE281 Digital Image Processing, Course Project</i>",
        authors,
    )
)
story.append(FrameBreak())

P(
    "<i>Abstract</i>\u2014We segment polyps in colonoscopy images of the Kvasir-SEG dataset "
    "(1000 images) and compare two baselines, three classical pipelines (A: Otsu threshold "
    "on the red channel; B: A with median filtering; C: B with highlight removal and "
    "morphological refinement) and two learned pipelines (D: per-pixel logistic regression; "
    "F: a small U-Net). Every parameter was chosen on a 700-image development set by "
    "one-factor-at-a-time studies and ablations; the 300-image test set was used once. "
    "On the test set the mean IoU is 0.240 for the Otsu baseline, 0.280 for C, 0.362 for D "
    "and 0.756 for F, and each step is supported by a paired bootstrap interval. The "
    "classical pipelines are limited by the overlap of polyp and tissue colours, not by "
    "noise. F, the final pipeline, keeps a mean IoU of 0.613 on 612 images of a second "
    "dataset (CVC-ClinicDB). We analyse the 20 worst images of every pipeline, test two "
    "fixes for F on validation images, and deploy F as a command-line tool and a local "
    "demo page.",
    abstract,
)
P(
    "<i>Index Terms</i>\u2014polyp segmentation, Otsu thresholding, morphology, "
    "frequency-domain filtering, U-Net, Kvasir-SEG.",
    abstract,
)

section("Introduction and Problem")
P(
    "Colorectal polyps are precursors of colorectal cancer, and a missed polyp during "
    "colonoscopy is a missed chance of prevention. The users of our system are "
    "gastroenterologists and endoscopists. The input is one RGB colonoscopy frame (8 bits per "
    "channel, any size); the output is a binary mask of the same size (1 = polyp), the "
    "number, area and bounding box of the detected objects, and the decision "
    "\u201cpolyp detected\u201d when at least one object remains.",
    body_first,
)
P(
    "Both errors have a cost. A false negative hides part or all of a polyp from the "
    "physician; a false positive draws attention to normal tissue. The primary metric is "
    "therefore the intersection over union (IoU), which penalises both. Dice, precision and "
    "recall are reported to show which error dominates, and the processing time per image "
    "is measured because the tool should keep up with an examination."
)
P(
    "Our contributions are: (1) an analysis of the images that explains every design "
    "decision; (2) three classical pipelines with NumPy implementations of the core "
    "operations, checked against OpenCV and against hand-worked examples; (3) a logged "
    "study of more than 100 runs (parameters, ablations, noise, restoration); (4) two learned "
    "pipelines trained without data leakage, used with the permission of the instructors; "
    "(5) a failure analysis with two tested fixes; and (6) a single entry point and a demo "
    "page for deployment."
)

section("Dataset and Image Analysis")
sub("Data and split")
P(
    "Kvasir-SEG [1] contains 1000 RGB images from 332\u00d7352 to 1920\u00d71072 pixels with "
    "one mask each. All images are resized to 512\u00d7512 (area interpolation for images, "
    "nearest neighbour for masks, masks binarised with value &gt; 0). A fixed split (seed 42) "
    "gives 700 development and 300 test images. Pipelines A\u2013C were designed on the "
    "development set only. For D and F the development set is divided again into 558 "
    "training and 140 validation images; two development images that are near-copies of "
    "test images (fingerprint similarity &gt; 0.98) are removed. The test set was evaluated "
    "once, after every decision was frozen in <font face='Courier' size=8.5>configs/final.json"
    "</font>.",
    body_first,
)
sub("Findings and design decisions")
P(
    "All statistics were computed on the development set (Table I). The decisive finding is "
    "that the gray-level histograms of polyp and surrounding tissue overlap strongly even in "
    "a typical image, so a single global threshold cannot reach a high IoU. Noise is low "
    "(\u03c3 \u2248 3.3 gray levels), while illumination is uneven in most images.",
    body_first,
)
table(
    "Image analysis findings and the decisions they caused",
    [
        ["Finding (development set)", "Decision"],
        [
            "Sizes 332\u00d7352 to 1920\u00d71072, RGB uint8, range 0\u2013255",
            "Resize to 512\u00d7512; every function takes RGB uint8",
        ],
        [
            "About 16 % of each image is a black border; some images have text and an inset "
            "box",
            "Region of interest (ROI): gray &gt; 20, eroded by a 15-px ellipse",
        ],
        [
            "Red channel separates polyp and tissue best (separation 1.01 vs. 0.94 for gray)",
            "Channel = red in A, B and C",
        ],
        [
            "Specular highlights cover 1.8 % of the image (up to 14 %)",
            "C excludes gray \u2265 230 and fills the holes",
        ],
        [
            "Low noise: \u03c3 \u2248 3.3; &lt; 3 % of spectral energy beyond D<sub>0</sub> "
            "= 10",
            "Denoising can change little; median 5\u00d75 kept for robustness",
        ],
        [
            "72 % of images have \u2265 45 gray levels of brightness spread between quarters",
            "Expected main failure: uneven illumination",
        ],
        [
            "Polyp area 0.6 % to 82 % of the image (median 11 %)",
            "No fixed size prior; only objects &lt; 500 px removed",
        ],
        [
            "Mask limit IoU 0.90 at 64\u00d764; C stable down to 32\u00d732 and 8 gray levels",
            "512\u00d7512 for A\u2013C, 256\u00d7256 as model input for D and F",
        ],
    ],
    [COL_W * 0.52, COL_W * 0.48],
    align_numbers=False,
)
sub("Spatial and gray-level resolution")
P(
    "Every image was reduced to N\u00d7N and enlarged again. The IoU of the reduced ground "
    "truth with the original, the best any method could reach, is 0.90 at 64\u00d764 and "
    "0.95 at 256\u00d7256; Pipeline C keeps its IoU down to 32\u00d732 and down to 8 gray "
    "levels and drops at 4. Visually, the polyp is still recognisable at 1/8 of the "
    "resolution and 16 gray levels. The lowest usable setting is therefore about "
    "64\u00d764 pixels and 8\u201316 gray levels; we keep 512\u00d7512 and 256 levels because "
    "the cost is small."
)
sub("Second dataset")
P(
    "CVC-ClinicDB [2] (612 frames of 384\u00d7288 from another hospital and camera) is used "
    "for evaluation only. Its images are resized like Kvasir-SEG and its masks are "
    "thresholded at 127 before resizing. Nothing was trained or tuned on it, and a "
    "fingerprint test confirms that it shares no image with Kvasir-SEG."
)

diagram_figs = wide(
    "wide_diagram",
    [
        (
            DIAGRAM,
            "Block diagram of the baselines and pipelines. The data type and range after "
            "every stage are written in italics; blue: input, gray: classical stages, orange: "
            "learned stages. All pipelines end with the same measurement and decision.",
            0.93,
        )
    ],
)

section("Methodology")
sub("Baselines")
P(
    f"The trivial baseline thresholds the gray image at 127; the simple baseline applies "
    f"Otsu\u2019s threshold [4] and a 3\u00d73 opening. Both have no ROI, so the black "
    f"border and the reflections are part of their histogram (Fig. {diagram_figs[0]}).",
    body_first,
)
sub("Classical pipelines A, B and C")
P(
    "<b>A</b> builds the ROI, takes the red channel, stretches its contrast between the 1st "
    "and 99th percentile and applies Otsu\u2019s threshold computed only on ROI pixels. "
    "Ignoring the border is essential: without the ROI the threshold separates the black "
    "border from the image instead of the polyp from the tissue. <b>B</b> adds a 5\u00d75 "
    "median filter before the enhancement, so that the stretch does not amplify noise; the "
    "median preserves edges and removes impulse noise. <b>C</b> also removes specular "
    "highlights from the ROI and refines the mask: closing then opening with a 9\u00d79 "
    "ellipse (closing first joins the polyp parts split by reflections), hole filling, "
    "removal of objects below 500 px and selection of the largest object, because most "
    "images contain one polyp. Each choice is supported by a study in Section IV."
)
sub("Verification and hand-worked examples")
verify_figs = [state["fig"] + 1]     # the two figures after Table II
hand_fig = state["fig"] + 2
P(
    f"The core operations have NumPy implementations next to the OpenCV versions used in "
    f"the pipelines. Every work package has at least two of them. Unit tests (41 in total) "
    f"and the notebook <font face='Courier' size=8.5>03_numpy_verification</font> check that "
    f"both versions agree with <font face='Courier' size=8.5>np.array_equal</font> and that "
    f"they reproduce examples worked by hand (Table II, Fig. {hand_fig}). On a full "
    f"development image 20 of 23 comparisons are exactly equal; the DFT and convolutions "
    f"with real-valued kernels differ by less than 10<super>\u221210</super>, which is "
    f"float64 rounding (Fig. {verify_figs[0]}). Border handling is stated in every "
    f"function: replicate for the median and order-statistic filters, reflect-101 for the "
    f"mean and Gaussian filters, convolution, Sobel and sharpening, a circular border for "
    f"the DFT (no padding); as in "
    f"OpenCV, the outside of the image counts as foreground for erosion and as background "
    f"for dilation, so that objects touching the border survive."
)
table(
    "Examples worked by hand, reproduced by the code",
    [
        ["Operation", "Input", "Result by hand"],
        [
            "Histogram equalisation",
            "3\u00d73: 50 (\u00d74), 100 (\u00d74), 200",
            "CDF\u2212min = 0, 4, 5 \u2192 0, 204, 255",
        ],
        [
            "Laplacian sharpening",
            "centre 60, neighbours 50",
            "60 + (4\u00b760 \u2212 4\u00b750) = 100",
        ],
        [
            "Median / mean / midpoint",
            "10 20 30 40 255 60 70 80 90",
            "60 / 655/9 = 73 / 265/2 \u2192 132",
        ],
        ["Alpha-trimmed mean (d = 2)", "same window", "390 / 7 = 56"],
        ["DFT", "4\u00d74 constant 10", "F(0,0) = 160, other 0"],
        [
            "Transfer at D = D<sub>0</sub>",
            "ideal / Butterworth / Gaussian",
            "1 / 0.5 / e<super>\u22120.5</super>",
        ],
        ["Sobel", "vertical step of 100", "G<sub>x</sub> = (1+2+1)\u00b7100 = 400"],
        ["Otsu", "columns 20, 20, 200, 200", "mask 0, 0, 1, 1"],
        ["Erosion 3\u00d73", "3\u00d73 block in 5\u00d75", "only the centre remains"],
        ["Opening", "block + 1 isolated pixel", "isolated pixel removed"],
        ["IoU / Dice", "TP = 2, FP = 2, FN = 1", "2/5 = 0.40 / 4/7 = 0.57"],
        [
            "Convolution, 3\u00d73 ones",
            "5\u00d75 patch 1\u202625, S = 1",
            "size (5\u22123+2P)/1+1 = 5 (P=1), 3 (P=0); centre 117, corner 45",
        ],
        [
            "Gradient sharpening",
            "vertical step of 100",
            "0 + 0.5\u00b7400/4 = 50",
        ],
        ["Global threshold 127", "127 / 128", "0 / 1"],
        [
            "MSE / PSNR",
            "0 10 20 30 vs. 0 12 23 34",
            "7.25 / 10 log<sub>10</sub>(255<super>2</super>/7.25) = 39.53 dB = cv2.PSNR",
        ],
    ],
    [COL_W * 0.33, COL_W * 0.33, COL_W * 0.34],
    align_numbers=False,
)

verify_figs = wide(
    "wide_verify",
    [
        (
            EXP / "figures" / "numpy_vs_opencv.png",
            "NumPy implementations against OpenCV on one development image (from notebook "
            "03): result of NumPy (top), of OpenCV (middle) and their absolute difference "
            "amplified 50 times (bottom). Every difference is exactly 0.",
            0.82,
        )
    ],
)

figure(
    EXP / "figures" / "hand_convolution.png",
    "Convolution worked by hand: 5\u00d75 input, 3\u00d73 kernel of ones, padding P = 1 "
    "(reflect 101). The two marked outputs (117 at the centre, 45 at the corner) are the "
    "values computed in Table II; the code prints the same.",
)
freq_figs = wide(
    "wide_freq",
    [
        (
            EXP / "figures" / "enhancement.png",
            "Enhancement methods on one development image "
            "(top) and the gray-level histograms of the results (bottom, cut above the "
            "tissue so "
            "that the black-border bar at 0 does not hide it). Equalisation flattens the "
            "histogram "
            "and CLAHE raises local contrast, but neither separates polyp from tissue.",
            0.98,
        ),
        (
            EXP / "figures" / "frequency.png",
            "Frequency-domain low-pass filtering of the same "
            "image. Row 1: the ideal filter (D<sub>0</sub> = 30) rings, the Butterworth "
            "filter "
            "(order 2) does not, and D<sub>0</sub> = 60 keeps more detail. Row 2: log spectra "
            "before and after filtering with the share of energy beyond D<sub>0</sub>. Row "
            "3: the "
            "Gaussian low-pass equals a spatial Gaussian with \u03c3 = "
            "N/(2\u03c0D<sub>0</sub>) = "
            "2.72 up to rounding (mean difference 0.03) except at the borders, where the DFT "
            "is "
            "circular; the profile shows the ringing of the ideal filter.",
            0.62,
        ),
    ],
)

sub("Enhancement and frequency-domain filtering")
P(
    f"Fig. {freq_figs[0]} compares the enhancement methods. Contrast stretching was kept "
    "because it is monotonic: it improves the separation for Otsu without changing which "
    "pixels are brighter, while equalisation and CLAHE amplify tissue texture. In the "
    f"frequency domain (Fig. {freq_figs[1]}) the image spectrum is concentrated at low "
    "frequencies; the ideal filter produces visible ringing at the border edge, which the "
    "smooth Butterworth transfer function avoids. Because the images contain little noise, "
    "spatial and frequency smoothing give the same IoU (Section IV).",
    body_first,
)
sub("Learned pipelines D and F")
P(
    "Learned models are outside the default scope of the course; the instructors allowed "
    "them for this project, and they are reported next to, not instead of, the classical "
    "pipelines. <b>D</b> classifies every pixel of the 256\u00d7256 image with L2-regularised "
    "logistic regression on 21 features: colour (RGB, Lab, saturation, stretched red), "
    "context (two Gaussian blurs and the difference to the large one), texture (local "
    "standard deviation, Sobel magnitude), colour relative to the image and position. "
    "<b>F</b> is a U-Net [5] with four levels, 16 base channels and 1.9 M weights, trained "
    "for 60 epochs with AdamW [10], warm-up and cosine decay, a cross-entropy plus Dice loss "
    "[11] and augmentation (flip, rotation, zoom, shift, contrast, brightness, tint) on "
    "training "
    "images only. Validation images chose the L2 strength of D, the epoch of F (56), the "
    "probability threshold (0.65 for D, 0.45 for F) and whether C\u2019s morphology is "
    "applied (yes for both). F was selected as the final pipeline because it has the "
    "highest validation IoU (0.7285 vs. 0.358 for D and 0.282 for C)."
)
sub("Measurement and decision")
P(
    "Every mask is measured with 8-connected components: object count, total and largest "
    "area in pixels and the bounding box. The decision rule reports \u201cpolyp "
    "detected\u201d if at least one object remains after refinement."
)

section("Experiments")
sub("Protocol")
P(
    "All studies of A\u2013C use the 700 development images and change one factor at a time "
    "around Pipeline C. Every run is a row of <font face='Courier' size=8.5>experiments/"
    "experiment_log.csv</font> (date, author, pipeline, stage, method, parameters, seed, "
    "time, "
    "metric). The studies of the final pipeline use the 140 validation images, because F "
    "learned from the other development images.",
    body_first,
)
sub("Parameter studies")
table(
    "Parameter studies of Pipeline C (development mean IoU)",
    [
        ["Stage", "Values tried (IoU)", "Kept"],
        [
            "Enhancement",
            "none .282, negative .045, log .264, gamma .276, stretch .282, "
            "hist. eq. .270, CLAHE .264, Laplacian .280, gradient .282, unsharp .282",
            "stretch",
        ],
        [
            "Denoising",
            "none .281, mean .281, Gaussian .281, median .282, alpha-trimmed .281, "
            "Butterworth .281",
            "median",
        ],
        ["Kernel size", "3: .282, 5: .282, 7: .282", "5"],
        ["Cutoff D<sub>0</sub>", "30: .281, 60: .281, 90: .281", "60"],
        ["Threshold", "global .243, Otsu .282, adaptive .152", "Otsu"],
        [
            "Edge detector",
            "Roberts, Prewitt, Sobel, Laplacian, LoG, Canny: all &lt; .002",
            "none",
        ],
        ["SE size", "5: .280, 9: .282, 15: .281", "9"],
        ["SE shape", "ellipse .282, rectangle .282", "ellipse"],
        [
            "Operation order",
            "none .279, open .279, close .280, open-close .280, " "close-open .282",
            "close-open",
        ],
    ],
    [COL_W * 0.2, COL_W * 0.62, COL_W * 0.18],
    align_numbers=False,
)
P(
    "Table III lists the parameter studies. Most factors change the IoU by less than "
    "0.005, which confirms the image analysis: "
    "the images are clean, and the limit is the colour overlap. Large effects come from "
    "the threshold method (adaptive thresholding fragments the tissue) and from edge-based "
    "segmentation, whose filled outer contour almost never matches the polyp because the "
    "tissue folds produce stronger edges than the polyp boundary. Among enhancement "
    "methods, the negative inverts the order Otsu relies on and fails."
)
sub("Ablations")
table(
    "Ablation studies (development mean IoU, reference C = 0.2815)",
    [
        ["Question", "IoU", "\u0394"],
        ["Without enhancement", "0.2817", "+0.0002"],
        [
            "Frequency (Butterworth) instead of spatial (median) smoothing",
            "0.2814",
            "\u22120.0001",
        ],
        ["Without morphology", "0.2691", "\u22120.0124"],
        ["Opening then closing instead of closing then opening", "0.2804", "\u22120.0011"],
        ["Without ROI (black border used)", "0.2377", "\u22120.0438"],
        ["Gray instead of red channel", "0.2802", "\u22120.0013"],
    ],
    [COL_W * 0.66, COL_W * 0.15, COL_W * 0.19],
)
P(
    "Table IV answers one question per row. The ROI is the most important component, "
    "followed by morphology. Enhancement is "
    "kept although its effect is neutral on average, because it helps dark images and "
    "costs 4 ms."
)
resto_fig_number = state["fig"] + 2     # after the training figure
sub("Restoration study")
P(
    f"Ten development images were degraded with four noise types and three levels (three "
    "seeds each) and filtered by 21 filters; Table V lists the mean PSNR at the medium "
    "level. The median filter is best for salt-and-pepper noise (+19.2 dB); the Gaussian "
    "and low-pass filters are best for Gaussian, Poisson and speckle noise, where the "
    "order-statistic filters (max, min, contraharmonic) are harmful. The ideal low-pass "
    "filter is always below the Butterworth filter of the same D<sub>0</sub>, a consequence "
    f"of its ringing (Fig. {resto_fig_number}). For blur, the Wiener filter improves the PSNR "
    "at the medium and strong "
    "levels (34.4 \u2192 35.6 dB at medium) but not at the weak level."
)
table(
    "Mean PSNR (dB) at the medium noise level",
    [
        ["Filter", "Gauss.", "S&amp;P", "Speckle", "Poisson"],
        ["unprocessed", "20.8", "17.6", "27.2", "25.7"],
        ["median 3\u00d73", "27.6", "<b>36.9</b>", "32.4", "31.4"],
        ["arithmetic mean", "28.3", "26.1", "32.6", "32.0"],
        ["Gaussian 3\u00d73", "28.0", "25.5", "<b>33.1</b>", "<b>32.3</b>"],
        ["alpha-trimmed (d = 2)", "28.6", "32.1", "33.0", "<b>32.3</b>"],
        ["contraharmonic Q = 1.5", "22.4", "13.0", "29.5", "28.8"],
        ["ideal low-pass D<sub>0</sub> = 60", "27.2", "26.4", "28.5", "28.4"],
        ["Butterworth D<sub>0</sub> = 90", "<b>28.9</b>", "27.1", "32.2", "31.9"],
        ["Gaussian low-pass D<sub>0</sub> = 90", "28.6", "26.5", "32.6", "32.1"],
    ],
    [COL_W * 0.4, COL_W * 0.15, COL_W * 0.15, COL_W * 0.15, COL_W * 0.15],
)
sub("Training of D and F")
P(
    f"Fig. {state['fig'] + 1} shows the training of F. The validation loss falls together "
    "with the training loss for all 60 epochs, and the validation IoU of the network output "
    "rises from 0.28 after the first epoch to 0.72 at the saved epoch 56, so the augmented "
    "training did not over-fit. D has no epochs: its only choice, the L2 strength, was "
    "made on the validation images."
)
figure(
    EXP / "training" / "unet_training.png",
    "U-Net training: loss on augmented training "
    "images and on validation images (left) and validation IoU (right). The saved "
    "epoch is the one with the best validation IoU.",
)
resto_figs = wide(
    "wide_resto",
    [
        (
            EXP / "figures" / "restoration.png",
            "Restoration of one development image degraded "
            "with Gaussian noise (top) and salt-and-pepper noise (bottom), with the PSNR of "
            "every "
            "result. The median filter removes impulse noise almost completely; for Gaussian "
            "noise "
            "the mean filter is slightly better.",
            0.98,
        )
    ],
)

results_figs = wide(
    "wide_results",
    [
        (
            EXP / "test" / "metrics.png",
            "Test set (300 images): mean IoU, Dice, precision and "
            "recall of every baseline and pipeline.",
            0.98,
        ),
        (
            EXP / "test" / "examples.png",
            "Test images at the 5th, 25th, 50th, 75th and 95th "
            "percentile of the IoU averaged over the pipelines, with the mask of every "
            "pipeline "
            "and the ground truth.",
            0.5,
        ),
    ],
)

section("Results")
sub("Test set")
P(
    f"Table VI and Fig. {results_figs[0]} give the results on the 300 test images. F reaches "
    "a mean IoU of 0.756, twice the IoU of D and 2.7 times the IoU of C; Fig. "
    f"{results_figs[1]} shows the masks of every pipeline on typical test images. The ranking "
    "is the same on the development and validation sets (Table VII), so the classical "
    "settings were not "
    "over-fitted. A paired bootstrap on the per-image IoU differences gives 95 % intervals "
    "that exclude zero for every step: A \u2212 Otsu baseline +0.027 [0.019, 0.035], "
    "B \u2212 A +0.002 [0.002, 0.003], C \u2212 B +0.010 [0.003, 0.017], D \u2212 C +0.082 "
    "[0.059, 0.105] and F \u2212 D +0.394 [0.363, 0.425]; F beats D on 93 % of the images.",
    body_first,
)
table(
    "Test results (300 images, mean; IoU with standard deviation)",
    [
        ["Pipeline", "IoU", "Dice", "Prec.", "Rec.", "ms"],
        ["Trivial (127)", "0.238 \u00b1 0.181", "0.353", "0.310", "0.611", "0.1"],
        ["Otsu + opening", "0.241 \u00b1 0.184", "0.356", "0.259", "0.887", "0.8"],
        ["A: Otsu", "0.268 \u00b1 0.190", "0.390", "0.304", "0.817", "4.5"],
        ["B: A + median", "0.270 \u00b1 0.192", "0.392", "0.306", "0.820", "4.8"],
        ["C: B + morphology", "0.280 \u00b1 0.214", "0.396", "0.320", "0.801", "8.0"],
        ["D: Logistic regr.", "0.362 \u00b1 0.230", "0.488", "0.532", "0.596", "20.4"],
        [
            "<b>F: U-Net</b>",
            "<b>0.756 \u00b1 0.230</b>",
            "<b>0.834</b>",
            "<b>0.885</b>",
            "<b>0.841</b>",
            "38.9",
        ],
    ],
    [COL_W * 0.28, COL_W * 0.24, COL_W * 0.12, COL_W * 0.12, COL_W * 0.12, COL_W * 0.12],
)
table(
    "Mean IoU on every split (dev: 700, val: 140, test: 300 images)",
    [
        ["Pipeline", "Dev", "Val", "Test"],
        ["Trivial (127)", "0.248", "0.252", "0.238"],
        ["Otsu + opening", "0.244", "0.241", "0.241"],
        ["A", "0.272", "0.268", "0.268"],
        ["B", "0.273", "0.269", "0.270"],
        ["C", "0.282", "0.282", "0.280"],
        ["D", "\u2013", "0.358", "0.362"],
        ["F", "\u2013", "0.728", "0.756"],
    ],
    [COL_W * 0.34, COL_W * 0.22, COL_W * 0.22, COL_W * 0.22],
)
P(
    "The classical pipelines have a high recall and a low precision: Otsu separates bright "
    "from dark tissue, and the polyp is only part of the bright class. D doubles the "
    "precision by using colour context and position. F learns the shape and texture of "
    "polyps. For F the best test image reaches IoU 0.965, the median 0.852 and the worst "
    "0; 32 of 300 images are below 0.5 and 7 are missed completely. Per-image tables with "
    "the object count, area, bounding box and decision are in <font face='Courier' "
    "size=8.5>experiments/test/per_image.csv</font>."
)
sub("Robustness to noise")
noise_fig = state["fig"] + 2     # after the CVC-ClinicDB figure
P(
    "The final pipeline was run at three Gaussian noise levels with three seeds each on the "
    "validation images (Table VIII). F loses little up to \u03c3 = 25 but falls to 0.323 at "
    "\u03c3 = 40: it was trained on clean images. C hardly changes because its median "
    "filter removes the noise before Otsu. As a fix we added an optional 5\u00d75 median "
    "filter before the U-Net; it keeps F at 0.573 at \u03c3 = 40 without changing the clean "
    f"result. Fig. {noise_fig} plots the same numbers. Fig. {noise_fig + 1} shows the "
    "distribution of the per-image test IoU behind the means of Table VI."
)
table(
    "Validation mean IoU under Gaussian noise (\u00b1 std over 3 seeds)",
    [
        ["Variant", "\u03c3 = 0", "\u03c3 = 10", "\u03c3 = 25", "\u03c3 = 40"],
        ["F (final)", "0.729", "0.699 \u00b1 .003", "0.633 \u00b1 .003", "0.323 \u00b1 .011"],
        [
            "F + median 5\u00d75",
            "0.730",
            "0.718 \u00b1 .005",
            "0.662 \u00b1 .005",
            "0.573 \u00b1 .008",
        ],
        ["C", "0.282", "0.282 \u00b1 .000", "0.282 \u00b1 .001", "0.281 \u00b1 .000"],
    ],
    [COL_W * 0.28, COL_W * 0.12, COL_W * 0.2, COL_W * 0.2, COL_W * 0.2],
)
ext_fig = state["fig"] + 1
sub("Second dataset")
P(
    f"On the 612 CVC-ClinicDB images (Table IX) the ranking is unchanged, but every "
    "pipeline loses IoU on images from another hospital and camera. F falls from 0.756 to "
    "0.613 and keeps a high precision (0.876): its errors are mostly polyps it misses "
    "completely (17 of its 20 worst images), not false alarms. The classical pipelines "
    "fall to about 0.20; their threshold often selects bright tissue or most of the "
    f"image (Fig. {ext_fig})."
)
table(
    "Second dataset: CVC-ClinicDB (612 images, evaluation only)",
    [
        ["Pipeline", "IoU", "Dice", "Prec.", "Rec."],
        ["Otsu + opening", "0.174 \u00b1 0.158", "0.269", "0.182", "0.889"],
        ["C: B + morphology", "0.206 \u00b1 0.202", "0.302", "0.227", "0.787"],
        ["D: Logistic regr.", "0.237 \u00b1 0.212", "0.341", "0.297", "0.664"],
        [
            "<b>F: U-Net</b>",
            "<b>0.613 \u00b1 0.301</b>",
            "<b>0.704</b>",
            "<b>0.876</b>",
            "<b>0.715</b>",
        ],
    ],
    [COL_W * 0.3, COL_W * 0.25, COL_W * 0.15, COL_W * 0.15, COL_W * 0.15],
)

figure(
    EXP / "external" / "examples.png",
    "CVC-ClinicDB images at five percentiles of the "
    "mean IoU, with the mask of every pipeline and the ground truth.",
)

figure(
    EXP / "figures" / "noise_robustness.png",
    "Validation IoU against the noise level "
    "for F, F with the median prefilter and C. Error bars: standard deviation over the "
    "three seeds.",
)
figure(
    EXP / "test" / "iou_distribution.png",
    "Distribution of the per-image test IoU. "
    "The classical pipelines spread over the whole range; F is concentrated above 0.8 "
    "with a small group of failures near 0.",
)
fail_figs = wide(
    "wide_fail",
    [
        (
            EXP / "test" / "failures.png",
            "Failure categories of the 20 worst test images of every "
            "pipeline, assigned by fixed rules (missed polyp, small polyp, uneven "
            "illumination, "
            "over-segmentation, wrong boundary, fragmented mask).",
            0.86,
        ),
        (
            EXP / "figures" / "object_choice.png",
            "Worst test image of F: the U-Net finds the polyp "
            "(probability map) but also a larger false region in the inset picture, and "
            "keeping "
            "the largest object keeps the wrong one (IoU 0). Keeping the most confident "
            "object "
            "selects the polyp (IoU 0.80). The fix was measured on validation images only.",
            0.86,
        ),
        (
            EXP / "figures" / "failure_stages.png",
            "Intermediate stages of the worst test image of C (top) and of F (bottom) in "
            "their most common failure category. Otsu marks the polyp in C and the U-Net "
            "gives it a high probability in F, but in both the largest object is kept: a "
            "bright fold in C and a false region in F.",
            0.98,
        ),
    ],
)

section("Failure Analysis")
P(
    f"The 20 test images with the lowest IoU of every pipeline were sorted into categories "
    f"by rules on the image and the error (Fig. {fail_figs[0]}), and their intermediate "
    f"stages were inspected (Fig. {fail_figs[2]}). <b>Uneven illumination</b> is the most "
    "common category for every pipeline (13 of 20 for C, 12 for D, 9 for F). A bright fold "
    "or a lit part of the wall falls into the bright class together with the polyp. The "
    "intermediate stages show where the error becomes final: in the worst image of C, "
    "Otsu still marks the polyp, and in the worst image of F the U-Net gives the polyp a "
    "high probability, but in both cases the selection of the <b>largest object</b> after "
    "morphology keeps the bright fold or the false region and discards the polyp. The "
    "most common failure is therefore caused by the threshold stage and made final by the "
    "object selection. The second category for A and B is <b>small "
    "polyps</b> (8 of 20), which one global threshold cannot isolate. For F the remaining "
    "failures are small polyps (5), missed polyps (3) and over-segmentation (2); here the "
    "responsible stage is the U-Net itself or the choice of object after it.",
    body_first,
)
P(
    f"<b>Fix 1: object choice.</b> In the worst image of F (Fig. {fail_figs[1]}) the network "
    "finds the polyp, but the largest object is a false region in the inset picture of the "
    "endoscope display. Keeping the object with the highest mean probability instead of "
    "the largest one raises the validation IoU from 0.7285 to 0.7308 and repairs this image "
    "(0 \u2192 0.80). <b>Fix 2: noise.</b> The median prefilter of Section V-B protects F "
    "against strong noise. Both fixes are options in the configuration and are off in the "
    "final pipeline, because they were found after the test set had been used; adopting "
    "them would require a new, unseen test set. For the classical pipelines the proposed "
    "fix is illumination correction (division by a heavily blurred copy of the image) "
    "before the threshold."
)

section("Deployment")
table(
    "Time per image and per stage on a laptop CPU (ms, mean of 30 images)",
    [
        ["Pipeline", "Stages (ms)", "Total"],
        [
            "C",
            "ROI 0.8, channel 0.1, median 0.5, stretch 3.7, Otsu 0.8, morphology 3.8, "
            "measurement 1.1",
            "10.8",
        ],
        ["F", "resize 0.1, U-Net 40.3, threshold and morphology 3.6, measurement 0.8", "44.7"],
    ],
    [COL_W * 0.16, COL_W * 0.66, COL_W * 0.18],
    align_numbers=False,
)
P(
    "Table X gives the time of every stage. The final configuration is one file, "
    "<font face='Courier' size=8.5>configs/final.json"
    "</font>. The single entry point <font face='Courier' size=8.5>python src/run_pipeline.py "
    "image.jpg</font> loads any raw RGB image, resizes it to 512\u00d7512, runs the pipeline, "
    "resizes the mask back to the original size, measures the objects and prints the "
    "decision with the time of every stage. A local demo page (Gradio, <font face='Courier' "
    "size=8.5>python app/app.py</font>) accepts an uploaded image and an optional ground "
    "truth and shows the overlay, every intermediate stage, the measurement, the decision, "
    "the stage times and, with a mask, IoU, Dice, precision and recall. On a laptop CPU "
    "(no GPU) F needs about 45 ms per image: 40 ms for the U-Net, 3.6 ms for the mask "
    "refinement and 0.8 ms for the measurement; C needs 11 ms, of which enhancement and "
    "morphology take about 4 ms each. Both are fast enough for offline review of recorded "
    "frames and close to real time for F.",
    body_first,
)

section("Limitations, Ethics and Future Work")
bullets(
    [
        "<b>Not a diagnostic device.</b> The tool marks regions for a physician to check; it "
        "must not decide alone. A missed polyp (7 of 300 test images, 17 of the 20 worst CVC "
        "images) is the more dangerous error.",
        "<b>Data.</b> Kvasir-SEG comes from one hospital; performance drops on CVC-ClinicDB. "
        "The ground-truth masks contain small spots caused by JPEG compression, so the "
        "object-count error mostly measures these spots, not the pipelines.",
        "<b>Learned model.</b> F was trained with permission; it is less interpretable than "
        "A\u2013C, sensitive to strong noise, and its results depend on one training run.",
        "<b>Future work.</b> Evaluate the two fixes on a new test set; illumination "
        "correction for the classical pipelines; training on several datasets; video "
        "(temporal) consistency.",
    ]
)

section("Team Contributions and Use of AI Tools")
P(
    "Table XI lists the work package, the experiments and the main code files of every "
    "member; the authors of all runs are recorded in the experiment log.",
    body_first,
)
CODE_FILES = {
    "salah": "configs/, src/config.py, src/pipeline.py, src/experiments.py",
    "firas": "src/data.py, src/metrics.py, data/download.py",
    "hany": "src/enhancement.py",
    "ehab": "src/restoration.py, src/frequency.py",
    "abdullah": "src/segmentation.py, src/morphology.py, src/evaluate.py, "
    "src/run_pipeline.py, app/app.py",
}
CODE_FILES = {
    k: "<font face='Courier' size=6.5>" + v.replace(", ", "<br/>") + "</font>"
    for k, v in CODE_FILES.items()
}
table(
    "Roles and contributions",
    [
        ["Member", "Work package and experiments run", "Files"],
        [
            "Salah Saber (24102100)",
            "Tech lead: problem formulation, repository structure, integration, review, "
            "final pipeline selection; final pipeline under noise (3 levels, 3 seeds), final "
            "results table, morphology studies and failure analysis",
            CODE_FILES["salah"],
        ],
        [
            "Firas Mazen Abdelwahab (23101873)",
            "Data and baselines: loading, split, ground truth, controlled degradation, "
            "metrics, both baselines; resolution and gray-level study; Pipeline A against "
            "the baselines",
            CODE_FILES["firas"],
        ],
        [
            "Omar Hany (24100597)",
            "Enhancement: histogram analysis, point transforms, equalisation, smoothing and "
            "sharpening; enhancement comparison and kernel-size study",
            CODE_FILES["hany"],
        ],
        [
            "Omar Ehab (24100589)",
            "Restoration and frequency: noise models, restoration filters, DFT and "
            "frequency filters; PSNR study and spatial vs. frequency ablation",
            CODE_FILES["ehab"],
        ],
        [
            "Abdullah Salah (24100580)",
            "Segmentation: edge, point and line detection, thresholding; detector and "
            "threshold studies; morphology, evaluation and demo",
            CODE_FILES["abdullah"],
        ],
    ],
    [COL_W * 0.22, COL_W * 0.47, COL_W * 0.31],
    align_numbers=False,
)
P(
    "<b>AI tools.</b> An AI coding assistant (Claude, Anthropic) was used to refactor and "
    "document the code, to implement and run parts of the experiments and the learned "
    "pipelines, to draft the figures, and to draft this report. All results come from the "
    "code in the repository and were checked by the team; every number in this report can "
    "be reproduced with the commands in the README.",
    body_first,
)

section("References")
for i, ref in enumerate(
    [
        "D. Jha, P. H. Smedsrud, M. A. Riegler, P. Halvorsen, T. de Lange, D. Johansen and "
        "H. D. Johansen, \u201cKvasir-SEG: A segmented polyp dataset,\u201d in <i>Proc. "
        "MultiMedia Modeling (MMM)</i>, LNCS 11962, 2020, pp. 451\u2013462.",
        "J. Bernal, F. J. S\u00e1nchez, G. Fern\u00e1ndez-Esparrach, D. Gil, C. "
        "Rodr\u00edguez "
        "and F. Vilari\u00f1o, \u201cWM-DOVA maps for accurate polyp highlighting in "
        "colonoscopy: "
        "Validation vs. saliency maps from physicians,\u201d <i>Computerized Medical Imaging "
        "and "
        "Graphics</i>, vol. 43, pp. 99\u2013111, 2015.",
        "R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. Pearson, "
        "2018.",
        "N. Otsu, \u201cA threshold selection method from gray-level histograms,\u201d "
        "<i>IEEE "
        "Trans. Systems, Man, and Cybernetics</i>, vol. 9, no. 1, pp. 62\u201366, 1979.",
        "O. Ronneberger, P. Fischer and T. Brox, \u201cU-Net: Convolutional networks for "
        "biomedical image segmentation,\u201d in <i>Proc. MICCAI</i>, LNCS 9351, 2015, "
        "pp. 234\u2013241.",
        "K. Zuiderveld, \u201cContrast limited adaptive histogram equalization,\u201d in "
        "<i>Graphics Gems IV</i>, Academic Press, 1994, pp. 474\u2013485.",
        "J. Canny, \u201cA computational approach to edge detection,\u201d <i>IEEE Trans. "
        "Pattern "
        "Analysis and Machine Intelligence</i>, vol. 8, no. 6, pp. 679\u2013698, 1986.",
        "F. Pedregosa <i>et al.</i>, \u201cScikit-learn: Machine learning in Python,\u201d "
        "<i>J. Machine Learning Research</i>, vol. 12, pp. 2825\u20132830, 2011.",
        "G. Bradski, \u201cThe OpenCV library,\u201d <i>Dr. Dobb\u2019s Journal of Software "
        "Tools</i>, 2000.",
        "I. Loshchilov and F. Hutter, \u201cDecoupled weight decay regularization,\u201d in "
        "<i>Proc. ICLR</i>, 2019.",
        "F. Milletari, N. Navab and S.-A. Ahmadi, \u201cV-Net: Fully convolutional neural "
        "networks for volumetric medical image segmentation,\u201d in <i>Proc. 3DV</i>, 2016, "
        "pp. 565\u2013571.",
        "B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. Chapman and "
        "Hall, 1993.",
    ],
    start=1,
):
    story.append(Paragraph(f"[{i}]&nbsp;&nbsp;{ref}", refs))

# ======================================================================================
# Page templates
# ======================================================================================


def columns(top_used=0.0, first=False, title_h=0.0):
    height = BODY_H - top_used - title_h
    y = BOTTOM
    frames = []
    if first:
        frames.append(
            Frame(
                MARGIN_X,
                PAGE_H - TOP - title_h,
                FULL_W,
                title_h,
                id="title",
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            )
        )
    frames += [
        Frame(
            MARGIN_X,
            y,
            COL_W,
            height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
        Frame(
            MARGIN_X + COL_W + GAP,
            y,
            COL_W,
            height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
    ]
    return frames


templates = [
    PageTemplate(
        "first",
        columns(first=True, title_h=1.55 * inch),
        onPage=footer,
        autoNextPageTemplate="body",
    ),
    PageTemplate("body", columns(), onPage=footer),
]
for name, items in WIDE.items():
    used = wide_height(items) + 6

    def on_page(canvas, doc, items=items):
        footer(canvas, doc)
        draw_wide(canvas, items)

    templates.append(
        PageTemplate(name, columns(top_used=used), onPage=on_page, autoNextPageTemplate="body")
    )

PLAN = dict(arg.split("=") for arg in sys.argv[4:])  # page number -> template


class Doc(BaseDocTemplate):
    def handle_pageEnd(self):
        self.handle_nextPageTemplate(PLAN.get(str(self.page + 1), "body"))
        super().handle_pageEnd()


doc = Doc(
    str(OUT),
    pagesize=letter,
    leftMargin=MARGIN_X,
    rightMargin=MARGIN_X,
    topMargin=TOP,
    bottomMargin=BOTTOM,
    title="Polyp Segmentation in " "Colonoscopy Images",
    author="CSE281 project team",
)
doc.addPageTemplates(templates)
doc.build(story)
print("written", OUT)
