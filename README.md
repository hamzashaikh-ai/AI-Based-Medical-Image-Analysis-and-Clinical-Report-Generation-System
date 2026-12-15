# MedReport AI: Chest X-ray Draft Report Prototype

A prototype that analyses chest X-rays, identifies supported findings, highlights the image regions behind them, communicates uncertainty, and generates a structured **draft** report for professional review.

> **Draft only. Not a diagnosis. Not clinically validated. Every output requires review by a qualified professional.**

## Project status

| Phase | Description | Status |
|---|---|---|
| 1. Data (Week 01) | Image-report manifest, audit, modality selection | Done |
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

## Repository layout

```
data/
  raw/                  downloaded dataset (not tracked in git)
  manifest.csv          all images with study reports
  manifest_frontal.csv  modelling manifest: one frontal image per study
  reports_txt/          one report text file per study
notebooks/
  01_manifest_audit.ipynb
reports/                audit tables and figures
src/                    reusable code (added in later phases)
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

Then run `notebooks/01_manifest_audit.ipynb` (Restart Kernel, Run All). It regenerates the manifests and audit tables.

When loading the manifest, read `patient_proxy` as text so the zero padding is kept:

```python
pd.read_csv("data/manifest_frontal.csv", dtype={"patient_proxy": str})
```

## Limitations

- Single-institution data, and a Kaggle subset of the original collection.
- The patient ID is a proxy derived from filenames and is not confirmed by the dataset.
- Finding tags come from indexing terms and are noisy as clinical labels.
- Generated reports are drafts and may contain errors or omissions.
- The system is a research prototype and must not be used for clinical decisions.
