# Polyp Segmentation in Colonoscopy Images

CSE281 Digital Image Processing course project. The input is an RGB colonoscopy image; the
output is a binary mask of the polyp, its measurements (count, area, bounding box) and a
decision. The primary metric is IoU against the ground-truth mask.

This is a course project, not a diagnostic tool.

**Dataset:** [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/), 1000 images with
pixel-level masks. Its licence terms and citation are on that page.

**Second dataset (evaluation only):** [CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/),
612 images from another hospital and camera (Bernal et al., 2015). Research use only.

## Pipelines

| Pipeline | Method |
|---|---|
| Trivial baseline | Global threshold 127 |
| Simple baseline | Otsu + 3x3 opening |
| A | Red channel, region of interest, contrast stretching, Otsu |
| B | A + median filter |
| C | B + morphology, hole filling, largest object |
| D | Logistic Regression on 21 colour, texture and position features of every pixel |
| **F (final)** | U-Net (TensorFlow / Keras) trained from scratch |

All of them are in `src/pipeline.py`. `run_pipeline.py` uses the pipeline in
`configs/final.json`: Pipeline F, the best on the validation images. C is the best
classical pipeline.

## Results on the test set

300 test images, used once at the end. Same images, ground truth and metrics for every
pipeline; time per image on a CPU.

| Pipeline | IoU (mean ± std) | 95% CI of mean IoU | Dice | Precision | Recall | Time (ms/image) |
|---|---|---|---|---|---|---|
| Trivial baseline | 0.238 ± 0.181 | 0.218 to 0.259 | 0.353 | 0.310 | 0.611 | 0.1 |
| Simple baseline | 0.241 ± 0.184 | 0.219 to 0.261 | 0.356 | 0.259 | 0.887 | 0.8 |
| A: Otsu | 0.268 ± 0.190 | 0.246 to 0.290 | 0.390 | 0.304 | 0.817 | 4.5 |
| B: A + median | 0.270 ± 0.192 | 0.247 to 0.292 | 0.392 | 0.306 | 0.820 | 4.8 |
| C: B + morphology | 0.280 ± 0.214 | 0.256 to 0.304 | 0.396 | 0.320 | 0.801 | 8.0 |
| D: Logistic Regression | 0.362 ± 0.230 | 0.337 to 0.388 | 0.488 | 0.532 | 0.596 | 20.4 |
| F: U-Net | 0.756 ± 0.230 | 0.730 to 0.782 | 0.834 | 0.885 | 0.841 | 38.9 |

F is clearly the best, but it is a trained model and it is 5 times slower than C. The
analysis is in `notebooks/02_results.ipynb`; tables and figures are in `experiments/test/`.

## Noise robustness and failure fix of the final pipeline

Validation images (140), Gaussian noise, mean IoU ± std over 3 seeds
(`python src/experiments.py --study final_noise object_choice`):

| Variant | sigma 0 | sigma 10 | sigma 25 | sigma 40 |
|---|---|---|---|---|
| F: U-Net (final) | 0.729 | 0.699 ± 0.003 | 0.633 ± 0.003 | 0.323 ± 0.011 |
| F + 5x5 median before the U-Net | 0.730 | 0.718 ± 0.005 | 0.662 ± 0.005 | 0.573 ± 0.008 |
| C: B + morphology | 0.282 | 0.282 ± 0.000 | 0.282 ± 0.001 | 0.281 ± 0.000 |

Keeping the most confident object instead of the largest one raises the validation IoU
of F from 0.7285 to 0.7308. Both fixes are options in `configs/pipeline_f.json` and are
off: they were found after the test set had been used. Figures are in
`experiments/figures/`.

## Results on the second dataset

612 CVC-ClinicDB images. Nothing was trained or tuned on them, so they show how the
pipelines work on images from another hospital and camera.

| Pipeline | IoU (mean ± std) | 95% CI of mean IoU | Dice | Precision | Recall | Time (ms/image) |
|---|---|---|---|---|---|---|
| Trivial baseline | 0.165 ± 0.163 | 0.152 to 0.178 | 0.254 | 0.229 | 0.507 | 0.1 |
| Simple baseline | 0.174 ± 0.158 | 0.161 to 0.186 | 0.269 | 0.182 | 0.889 | 0.9 |
| A: Otsu | 0.204 ± 0.188 | 0.189 to 0.219 | 0.304 | 0.224 | 0.803 | 4.7 |
| B: A + median | 0.204 ± 0.188 | 0.189 to 0.219 | 0.304 | 0.224 | 0.804 | 5.0 |
| C: B + morphology | 0.206 ± 0.202 | 0.190 to 0.222 | 0.302 | 0.227 | 0.787 | 8.2 |
| D: Logistic Regression | 0.237 ± 0.212 | 0.220 to 0.255 | 0.341 | 0.297 | 0.664 | 21.5 |
| F: U-Net | 0.613 ± 0.301 | 0.590 to 0.637 | 0.704 | 0.876 | 0.715 | 41.6 |

The ranking stays the same, but every pipeline loses IoU on the new images. Tables and
figures are in `experiments/external/`.

## Setup

Python 3.12, all commands run from the `image_project` folder:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset to `data/dataset.zip`, then resize it to 512x512:

```
python data/download.py
python src/data.py
```

The second dataset (licence and details in `data/README.md`):

```
python data/download.py --external
python src/data.py --external
```

## Run one image

```
python src/run_pipeline.py path/to/image.jpg --output mask.png
python src/run_pipeline.py path/to/image.jpg --pipeline pipeline_f
```

## Demo

```
python app/app.py
```

Then open http://127.0.0.1:7860. Upload an image, choose a pipeline and, optionally, the
ground-truth mask. The page shows the mask, the output of every stage, the measurement,
the decision, the time of each stage and, with a mask, IoU, Dice, precision and recall.
The examples are test images; the last one is a failure case. The demo runs only on this
computer.

## Reproduce the results

The trained models are in `models/`, so training is optional.

```
python src/train.py --pipeline d --author "Name"        # about 1 minute on a CPU
python src/train.py --pipeline f --author "Name"        # about 45 minutes on a CPU
python src/experiments.py --author "Name" --study all   # development set (+ val for F)
python src/figures.py                                   # figures of single methods
python src/evaluate.py --split dev                      # baselines, A, B, C
python src/evaluate.py --split val                      # all pipelines
python src/evaluate.py --split test                     # all pipelines, once at the end
python src/evaluate.py --split external                 # second dataset (CVC-ClinicDB)
python -m unittest discover tests
```

Everything runs on the CPU. TensorFlow has no GPU support on native Windows; training on a
GPU needs WSL2, Linux or Colab.

## How data leakage is avoided

- The split (seed 42) has 700 development and 300 test images. The development set is
  divided again into training (80 %) and validation (20 %) images for D and F.
- Training images fit the weights. Validation images choose the regularization, the best
  U-Net epoch, the threshold and whether the morphology of Pipeline C is applied.
- Two development images are near-copies of test images (`cju772304yw5t0818vbw8kkjf`,
  `cju7avvi51iox0817ym55y6tt`). They are removed before training.
- Feature scaling uses training pixels only, and only training images are augmented.

## Repository

| Path | Content |
|---|---|
| `configs/` | All settings; every one is explained in `configs/README.md` |
| `src/config.py`, `utils.py` | Reading the settings; small shared image helpers |
| `src/data.py` | Loading, resizing, split, controlled degradation |
| `src/enhancement.py`, `restoration.py`, `frequency.py`, `segmentation.py`, `morphology.py` | Processing operations, with NumPy versions |
| `src/logistic_regression.py`, `unet.py` | Models of D and F |
| `src/pipeline.py` | Baselines and Pipelines A, B, C, D, F |
| `src/train.py` | Training of D and F |
| `src/metrics.py`, `evaluate.py`, `experiments.py` | Metrics, comparison, parameter and ablation studies |
| `src/plots.py`, `figures.py`, `experiment_log.py` | Figures; CSV tables and the experiment log |
| `src/run_pipeline.py` | Raw image to mask, measurement and decision |
| `app/app.py` | Local demo page (Gradio) on top of `run_pipeline.py` |
| `notebooks/` | `01_image_analysis.ipynb`, `02_results.ipynb`, `03_numpy_verification.ipynb` (hand examples, NumPy vs OpenCV) |
| `experiments/` | Experiment log, tables and figures of every split |
| `tests/` | Hand-worked examples, NumPy against OpenCV, pipelines, leakage |
| `report/` | Report (PDF, IEEE style) and slides; their sources in `report/source/` |
| `data/download.py` | Downloads Kvasir-SEG and CVC-ClinicDB |
