# Report source

The report PDF is generated with ReportLab (not part of `requirements.txt`):

```
pip install reportlab pillow matplotlib
python report/source/diagram.py report/source/pipelines_diagram.png
python report/source/build_report.py . report/CSE281_Polyp_Segmentation_Report.pdf ^
    report/source/pipelines_diagram.png 2=wide_diagram 3=wide_verify 5=wide_freq 6=wide_resto ^
    7=wide_results 9=wide_fail
```

Run from the `image_project` folder. The arguments after the diagram say on which page
each full-width figure is drawn; if a text change moves the pages, change these numbers.
The figures are read from `experiments/`. The fonts are Times New Roman from the Windows font folder (`%WINDIR%\Fonts`).

# Slides source

The slides are generated with python-pptx (not part of `requirements.txt`). The same
description also writes a PNG preview of every slide, used to check the layout:

```
pip install python-pptx pillow matplotlib
python report/source/build_deck.py . report/CSE281_Polyp_Segmentation_Slides.pptx ^
    report/source/preview report/source/pipelines_diagram.png
```

The speaker of every slide is in the circle at the top right and in the speaker notes.
