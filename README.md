# MedReport AI: Chest X-ray Draft Report Prototype

A prototype that analyses chest X-rays, identifies supported findings, highlights the image regions behind them, communicates uncertainty, and generates a structured **draft** report for professional review.

> **Draft only. Not a diagnosis. Not clinically validated. Every output requires review by a qualified professional.**

## Project status

| Phase | Description | Status |
|---|---|---|
| 1. Data (Week 01) | Image-report manifest, audit, modality selection | Done |
| Preprocessing (Week 02) | Image normalisation, resolution and intensity comparison, reproducible loader | Done |
| 2. Labels and splits | Supported findings, patient-grouped splits | Planned |
| 3. Vision model | Multi-label classifier | Planned |
| 4. Explainability and uncertainty | Grad-CAM, calibration | Planned |
| 5. Report generation | Label-conditioned generator | Planned |
| 6. Evaluation | Vision + report metrics, unsupported and omitted findings | Planned |
| 7. App | Streamlit upload, evidence view, report export | Planned |

## Week 01: Manifest and audit

**Dataset:** Indiana University Chest X-rays (IU X-Ray / Open-I), Kaggle copy by raddar (`raddar/chest-xrays-indiana-university`). Licence CC BY-NC-ND 4.0, research use only.

**Selected modality:** frontal chest X-ray.

| Item | Count |
|---|---|
| Images / studies / reports | 7,466 / 3,851 / 3,851 |
| Unmatched images or reports | 0 |
| Frontal studies (one image per study) | 3,689 |
| Frontal studies with usable report text | 3,666 |
| Patient groups (proxy ID) | 2,414 |

Audit highlights:
- Images and reports pair 1:1 on study ID, with no duplicates and no missing files.
- 4 image files on disk have no metadata and are excluded; 162 studies are lateral-only and are excluded from the frontal manifest.
- About 13% of rows have no findings text; 23 frontal studies have no report text at all.
- The dataset has no patient ID. The number after `IM-` in the filename is used as a **patient proxy**, and splits will be grouped by it to prevent leakage.

## Week 02: Image normalisation and reproducible loader

**Goal:** prepare the images for the model without altering diagnostic features, compare two resolutions and a set of conservative intensity transforms, preserve anatomical orientation, and document every parameter in a reproducible loader.

### Design rules
- Resizing keeps the aspect ratio and pads with black. Nothing is cropped or stretched, so no anatomy is lost.
- **No flips, rotations or crops anywhere in the pipeline.** Left and right carry diagnostic meaning (heart side, "left effusion" in the report), and the laterality markers in the images must stay readable.
- Augmentation is intensity-only, small, and used for training only.
- One saved configuration is used at training, test and in the app.

### Findings on the real data
- **Raw images:** 300 sampled files are all 8-bit grayscale, about 2048 to 2500 px, with aspect ratios from 0.82 to 1.24. A contact sheet of 40 images shows upright frontal radiographs with normal polarity and no mirrored or rotated files. The bright-corner "possibly inverted" heuristic flagged 37 of 300, and all 12 checked visually were false alarms.
- **Resolution (224 vs 512 px):** the zoom panels show that 224 px smooths fine lung texture, most clearly in a nodule sample. The PSNR of 224 against 512 is 33.8 dB. Cost: 19.3 MB vs 100.7 MB per batch of 32 (float32, 3 channels). Decoding the full-size PNG dominates the time (about 63 to 66 ms per image either way).
- **Intensity transforms** (worst case over 6 samples, checked against the untouched image):

| Variant | Correlation with original | Extra clipped pixels (points) | Conservative |
|---|---|---|---|
| A none | 1.0000 | 0.00 | Yes |
| B percentile windowing | 1.0000 | 8.04 | No |
| C CLAHE 2.0 | 0.9344 | 0.06 | Yes |
| D CLAHE 4.0 (reference) | 0.8431 | 0.07 | No |
| E augmentation, low extreme | 0.9998 | 0.0005 | Yes |
| F augmentation, high extreme | 0.9998 | 0.02 | Yes |
| G first-draft augmentation (reference) | 0.9990 | 8.38 | No |

  The check passes when correlation is at least 0.90 and the extra clipped pixels are at most 2 points. The images are bright (mean intensity 0.62), so any contrast or brightness boost merges near-white pixels into pure white. Gamma keeps black and white fixed, so it cannot clip.
- **Orientation check:** the output of the final pipeline stays closer to the true orientation than to any flipped or rotated copy, on all 6 samples. A deliberately mirrored image is correctly rejected (negative control).

### Chosen configuration (`configs/preprocess_v1.json`)

| Parameter | Value | Reason |
|---|---|---|
| Image size | 512 px | 224 px visibly smooths fine lung texture |
| Resize | Aspect-preserving, black padding | No cropping, no distortion |
| Percentile windowing | Off | The Kaggle images are already intensity-normalised, and windowing added clipping |
| CLAHE | Off | Boosts texture more than "conservative" suggests |
| Normalisation | ImageNet mean and std, 3 channels | Pretrained encoder; no dataset statistics, so nothing leaks between splits |
| Training augmentation | Gamma 0.95 to 1.05 only | Cannot clip black or white |
| Seed | 42 | Augmentation is derived from (seed, epoch, index), so runs are repeatable |

The file also stores a fingerprint of the parameters and the library versions used.

### Using the loader

```python
from src.data.preprocess import CXRDataset, load_config

cfg = load_config("configs/preprocess_v1.json")
train_ds = CXRDataset("data/manifest_frontal.csv", cfg, root=".", train=True)

train_ds.set_epoch(epoch)      # call at the start of each epoch
item = train_ds[0]             # {"image": (3, 512, 512) float32, "study_id": ..., "index": ...}
```

`root` is the project root, because the manifest paths are relative to it. Keep `DataLoader(persistent_workers=False)` so the workers see the new epoch.

## Repository layout

```
configs/
  preprocess_v1.json    saved preprocessing parameters
data/
  raw/                  downloaded dataset (not tracked in git)
  manifest.csv          all images with study reports
  manifest_frontal.csv  modelling manifest: one frontal image per study
  reports_txt/          one report text file per study
notebooks/
  01_manifest_audit.ipynb
  02_preprocessing_comparison.ipynb
reports/                Week 01 audit tables and figures
  week02/               resolution and intensity grids, orientation check, loader demo
src/
  data/preprocess.py    reproducible preprocessing and dataset class
app/                    Streamlit app (added in Phase 7)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Download the dataset from Kaggle (`raddar/chest-xrays-indiana-university`) and extract it so that this exists:

```
data/raw/indiana_projections.csv
data/raw/indiana_reports.csv
data/raw/images/
```

Then run the notebooks in order (Restart Kernel, Run All):
1. `notebooks/01_manifest_audit.ipynb` regenerates the manifests and audit tables.
2. `notebooks/02_preprocessing_comparison.ipynb` reads `data/manifest_frontal.csv`, regenerates the Week 02 grids and checks, and writes `configs/preprocess_v1.json`.

When loading the manifest, read `patient_proxy` as text so the zero padding is kept:

```python
pd.read_csv("data/manifest_frontal.csv", dtype={"patient_proxy": str})
```

## Limitations

- Single-institution data, and a Kaggle subset of the original collection.
- The patient ID is a proxy derived from filenames and is not confirmed by the dataset.
- Finding tags come from indexing terms and are noisy as clinical labels.
- The preprocessing checks (correlation with the original, clipped pixels) are proxies. They catch destructive transforms but cannot prove that every diagnostic detail is preserved, and they were run on a small sample of images.
- The Kaggle images are already intensity-normalised, so the preprocessing choices may not transfer to other scanners or datasets.
- Generated reports are drafts and may contain errors or omissions.
- The system is a research prototype and must not be used for clinical decisions.
