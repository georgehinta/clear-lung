
# CLEAR-LUNG  
## CT Lung Evaluation And Robustness

CLEAR-LUNG builds a reproducible **3D lung segmentation pipeline** for thoracic CT scans and evaluates segmentation robustness under controlled noise perturbations (Gaussian and Poisson).

The project quantifies performance degradation using **Dice, IoU, precision/recall, and volumetric consistency metrics**.

---

# Project Overview

Modern clinical CT imaging is susceptible to acquisition noise and reconstruction variability. Robust segmentation methods must maintain stability under such perturbations.

This project investigates:

- Baseline 3D lung segmentation performance  
- Controlled noise injection (Gaussian + Poisson)  
- Segmentation robustness across noise levels  
- Quantitative degradation analysis  

---

# Important Links

| Resource | Link |
|----------|------|
| Timesheet | [timesheet link removed] |
| Slack | [Slack link removed] |
| Overleaf Report | [report link removed] |

---

# Demo

The final demo (1:40–2:00 minutes) will showcase:

1. Original CT slice  
2. Baseline lung segmentation overlay  
3. Noise-injected CT volume  
4. Segmentation under noise  
5. Robustness degradation curves  

---

# Installation

Tested on CSIL Linux environment.

```bash
git clone <repo_url>
cd CLEAR-LUNG
conda env create -f requirements.yml
conda activate clear-lung
```

Dependencies include:
- numpy  
- scipy  
- scikit-image  
- scikit-learn  
- matplotlib  
- nibabel  
- pydicom  

---

# Dataset

We use the **QIN LUNG CT Segmentation Dataset** from The Cancer Imaging Archive (TCIA).

Dataset Link:  
https://www.cancerimagingarchive.net/analysis-result/qin-lungct-seg/

### Dataset Details

- 31 thoracic CT subjects  
- 3D volumetric DICOM format  
- Expert-annotated lung segmentation masks  
- ~6–7GB total size  

### Download Instructions

1. Download CT images and segmentations via NBIA Data Retriever  
2. Place raw files into:

   data/raw/

3. Extract/unpack the downloaded archives into:

   data/raw/QIN_LUNG_CT/extracted/

4. (Optional) Organize extracted files into:

   - data/raw/QIN_LUNG_CT/images/  (CT volumes)
   - data/raw/QIN_LUNG_CT/masks/   (segmentation masks)

Processed volumes and masks will be saved in:

data/processed/

### Prepare processed dataset

After the raw data is in place, run the preparation script to convert raw DICOM/NIfTI into the canonical NumPy format used by the pipeline:

```bash
python scripts/setup_raw_data.py --validate
python scripts/prepare_data.py --raw-root data/raw/QIN_LUNG_CT --processed-root data/processed
```

The output will be structured as:

```
data/processed/<case_id>/
    ct.npy
    mask.npy
    meta.json
```

This is the format that `src/main.py` expects when running experiments.

> ⚠️ Note: `prepare_qin_dataset.py` scans all raw DICOM headers and can take several minutes for a full download. For a quick test, use `--limit 1` or `--limit 2` to process only a couple of cases.

---

# Experimental Protocol

## Preprocessing
- Hounsfield Unit (HU) conversion  
- Resampling to uniform spacing  
- Intensity normalization  

## Segmentation Methods
- Baseline threshold-based lung extraction  
- Region-growing refinement  

## Noise Perturbations
- Gaussian noise (σ = 5, 15, 30 HU)  
- Poisson noise  

## Evaluation Metrics
- Dice coefficient  
- Intersection over Union (IoU)  
- Precision / Recall  
- Lung volume difference (%)  

---
## Quick Start

1) **Download and place raw QIN data** into `data/raw/QIN_LUNG_CT/` (see dataset instructions above).
2) **Prepare processed cases** (this is what the rest of the pipeline expects):

```bash
python scripts/setup_raw_data.py --validate
python scripts/prepare_data.py --raw-root data/raw/QIN_LUNG_CT --processed-root data/processed
```

3) **Run a quick pipeline test**:

```bash
python src/main.py --config configs/quick_test.yaml
```

---
# Reproducing Results

Run full experiment:

```bash
conda activate clear-lung
python src/main.py --config configs/full_experiment.yaml
```

Run quick test:

```bash
python src/main.py --config configs/quick_test.yaml
```

Outputs will be saved in:

results/

---

# Repository Structure
```
CLEAR-LUNG/
│
├── README.md
├── requirements.yml
│
├── configs/
├── data/
├── src/
├── notebooks/
└── results/
```

# Expected Results (Illustrative)
```
| Noise Level | Dice (mean ± std) |
|-------------|------------------|
| None        | 0.95 ± 0.02 |
| Low         | 0.91 ± 0.03 |
| Medium      | 0.84 ± 0.05 |
| High        | 0.72 ± 0.08 |
```
---

# Final Deliverables

- PDF report (Overleaf)  
- Ready-to-run ZIP archive  
- 2-minute demo video  
- Clean GitHub repository  
- Completed time tracker  

---

# Cite

If you are using our work, please cite:

```bibtex
@misc{clear_lung_2026,
  author = {George, Jea Oh, Jacky, Mouryan, Zhiyi},
  title = {CLEAR-LUNG: CT Lung Evaluation And Robustness},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/sfu-cmpt419/2026_1_project_21}
}
```

## Raw Data Setup

Initialize the raw dataset folder structure:

```bash
python scripts/setup_raw_data.py

# Dataset Setup

CLEAR-LUNG uses the **QIN Lung CT Segmentation Dataset** from The Cancer Imaging Archive (TCIA).

Dataset link:
https://www.cancerimagingarchive.net/analysis-result/qin-lungct-seg/

This dataset contains approximately **31 thoracic CT scans** with **expert lung segmentation masks**.

Because TCIA datasets require agreement with data usage terms, the raw dataset must be **downloaded manually** before running the pipeline.

---

# Step 1 — Initialize Raw Data Structure

First create the expected folder structure.

From the repository root run:

```bash
python scripts/setup_raw_data.py

## Website demo: CLEAR-LUNG Screen

A lightweight Flask web app is included under `web/`.

What it does:
- loads a processed demo case from `data/processed`, or an uploaded `.npy` / `.npz` CT volume
- runs preprocessing and lung segmentation
- computes a rule-based abnormal-lung pre-screening result
- shows an overlay of the lung mask and suspicious dense regions

Run it locally:

```bash
pip install flask
python web/app.py
```

Then open the local address shown in the terminal.

Recommended `.npz` upload format:
- `ct`: 3D CT volume
- optional `mask`: 3D binary ground-truth lung mask
- optional `spacing_zyx`: 3 values for voxel spacing
