
# CLEAR-LUNG  
## CT Lung Evaluation And Robustness

CLEAR-LUNG is a reproducible **3D lung segmentation pipeline** for thoracic CT scans that evaluates segmentation robustness under controlled noise perturbations (Gaussian and Poisson). 

The project quantifies performance degradation using **Dice, IoU, precision, recall, and volumetric consistency metrics**, and includes a lightweight web application for interactive pre-screening visualization.

---

# Project Overview

Modern clinical CT imaging is susceptible to acquisition noise and reconstruction variability. Robust segmentation methods must maintain stability under such perturbations. This project investigates how a classical threshold-based lung segmentation pipeline behaves when CT images are corrupted by controlled noise, and identifies the robustness limits of such methods.

This project investigates:

- Baseline 3D lung segmentation using threshold-based and region-growing methods
- Controlled noise injection (Gaussian and Poisson) across multiple intensity levels
- Segmentation robustness evaluation across noise levels using standard overlap metrics
- Quantitative degradation analysis with automated result generation
- Interactive web-based pre-screening visualization with lung mask overlays and intensity histograms 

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

1. Dataset preparation and preprocessing of raw QIN thoracic CT scans
2. Baseline lung segmentation overlay on a clean CT volume
3. Controlled noise injection at multiple Gaussian noise levels
4. Segmentation behaviour under increasing noise with qualitative overlays
5. Quantitative robustness degradation curves (Dice, IoU, Recall vs noise level)

The repository also includes a lightweight Flask-based website demo that shows CT slices, lung mask overlays, suspicious dense-region highlights, and a rule-based abnormal-lung prescreening summary.

---

# Installation

Tested on CSIL Linux environment and Python 3.8+.
```bash
git clone https://github.com/sfu-cmpt419/2026_1_project_21
cd CLEAR-LUNG
conda env create -f requirements.yml
conda activate clear-lung
```

### Dependencies

| Package | Purpose |
|---------|---------|
| numpy | Array operations and data handling |
| scipy | Scientific computing and interpolation |
| scikit-image | Image processing and morphological operations |
| scikit-learn | Evaluation metrics |
| matplotlib | Result visualization and plotting |
| nibabel | NIfTI medical image I/O |
| pydicom | DICOM medical image I/O |
| SimpleITK | Advanced medical image resampling and I/O |
| opencv | Image processing utilities |
| seaborn | Statistical visualization |
| tqdm | Progress bars for experiment runs |
| pyyaml | YAML configuration file parsing |
| connected-components-3d | 3D connected component filtering for segmentation cleanup |
| flask | Lightweight web application server |
| flask-cors | Cross-origin request handling for web application |

> ⚠️ Note: Make sure `conda` is available in your environment before running the above commands. If you prefer `pip`, all dependencies can also be installed via:
```bash
pip install -r requirements.txt
```

# Dataset

We use the **QIN LUNG CT Segmentation Dataset** from The Cancer Imaging Archive (TCIA).

Dataset Link:  
https://www.cancerimagingarchive.net/analysis-result/qin-lungct-seg/

## Dataset Details

| Property | Value |
|----------|-------|
| Subjects | 31 thoracic CT scans |
| Format | 3D volumetric DICOM |
| Annotations | Expert-annotated lung segmentation masks |
| Size | ~6-7 GB total |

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

## Prepare Processed Data

After the raw data is in place, convert it into the NumPy-based format used by the pipeline.

**Standard path:**
```bash
python scripts/setup_raw_data.py --validate
python scripts/prepare_data.py --raw-root data/raw/QIN_LUNG_CT --processed-root data/processed
```

**If your dataset is located at the default TCIA manifest path:**
```bash
python scripts/setup_raw_data.py --raw-root "data/raw/manifest-1545169187866/QIN_LUNG_CT" --validate
python scripts/prepare_data.py --raw-root "data/raw/manifest-1545169187866/QIN_LUNG_CT" --processed-root data/processed
```

The processed output will be organized as:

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
- Resampling to uniform voxel spacing
- Intensity normalization

## Segmentation Methods
- Threshold-based 3D lung segmentation
- Region-growing based lung segmentation

## Noise Perturbations
- Gaussian noise across configurable intensity levels
- Poisson noise

## Evaluation Metrics
- Dice coefficient
- Intersection over Union (IoU)
- Precision
- Recall
- Lung volume error / volumetric consistency


---

# Quick Start

1. Download and place the raw QIN dataset in one of the supported locations:
   - `data/raw/QIN_LUNG_CT/`
   - `data/raw/manifest-1545169187866/QIN_LUNG_CT/`

2. Prepare processed cases using the appropriate raw root path.

**If your dataset is under `data/raw/QIN_LUNG_CT/`:**
```bash
python scripts/setup_raw_data.py --raw-root data/raw/QIN_LUNG_CT --validate
python scripts/prepare_data.py --raw-root data/raw/QIN_LUNG_CT --processed-root data/processed
```

**If your dataset is under `data/raw/manifest-1545169187866/QIN_LUNG_CT/`:**
```bash
python scripts/setup_raw_data.py --raw-root "data/raw/manifest-1545169187866/QIN_LUNG_CT" --validate
python scripts/prepare_data.py --raw-root "data/raw/manifest-1545169187866/QIN_LUNG_CT" --processed-root data/processed
```

3. Run a quick pipeline test:
```bash
python src/main.py --config configs/quick_test.yaml
```

---

# Reproducing Results

Run the full experiment:
```bash
python src/main.py --config configs/full_experiment.yaml
```

Run the quick test:
```bash
python src/main.py --config configs/quick_test.yaml
```

Run the baseline-only configuration:
```bash
python run.py --config configs/baseline.yaml
```

Run the Gaussian noise experiment:
```bash
python run.py --config configs/noise_gaussian.yaml
```

Run the Poisson noise experiment:
```bash
python run.py --config configs/noise_poisson.yaml
```

All outputs are saved under:

results/

> 💡 Tip: Run `quick_test.yaml` first to verify your environment and data pipeline are working correctly before running the full experiment.

---

# Repository Structure

```text
CLEAR-LUNG/
├── README.md
├── LICENSE
├── requirements.yml
├── requirements-web.txt
├── run.py
├── create_synthetic_data.py
├── configs/
│   ├── baseline.yaml
│   ├── full_experiment.yaml
│   ├── noise_gaussian.yaml
│   ├── noise_poisson.yaml
│   └── quick_test.yaml
├── data/
│   ├── processed/
│   ├── raw/
│   └── splits/
├── notebooks/
│   ├── 00_project_overview.ipynb
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing_demo.ipynb
│   ├── 03_segmentation_baseline.ipynb
│   ├── 04_noise_analysis.ipynb
│   ├── 05_results_visualization.ipynb
│   └── 06_results_dashboard.ipynb
├── results/
├── scripts/
├── src/
│   ├── analysis/
│   ├── io/
│   ├── metrics/
│   ├── noise/
│   ├── preprocess/
│   ├── screening/
│   ├── segmentation/
│   ├── visualization/
│   ├── __init__.py
│   ├── main.py
│   ├── run.py
│   └── utils.py
├── tests/
│   ├── conftest.py
│   ├── test_metrics.py
│   ├── test_noise.py
│   ├── test_preprocessing.py
│   ├── test_prescreen.py
│   └── test_segmentation.py
└── web/
    ├── templates/
    └── app.py
```
---

# Results 

The CLEAR-LUNG pipeline was successfully executed end-to-end across multiple CT cases. Full quantitative results and analysis are presented in the project report. Below is a summary of key findings from the robustness experiments.

## Dice vs Noise Level
<img src="figure/dice_vs_noise.png" width="400"/>

## IoU vs Noise Level
<img src="figure/iou_vs_noise.png" width="400"/>

## Gaussian Noise Validation

| Case ID | Noise Level | Measured Mean | Measured Std. Dev. |
|---------|-------------|---------------|-------------------|
| case_005 | 1 | -0.0001 | 0.9999 |
| case_005 | 2 | -0.0003 | 1.9997 |
| case_005 | 3 | -0.0004 | 2.9996 |
| case_086 | 1 | 0.0000 | 0.9997 |
| case_086 | 2 | 0.0001 | 1.9994 |
| case_086 | 3 | 0.0001 | 2.9992 |

## Web Application Screening Summary

| Case ID | Screening Result | Risk Score | Confidence | Lung Volume (mL) | Dense Fraction |
|---------|-----------------|------------|------------|------------------|----------------|
| case_005 | No strong abnormal pattern detected | 20.0/100 | Moderate | 5088.5 | 1.52% |
| case_025 | No strong abnormal pattern detected | 10.0/100 | High | 4524.9 | 1.00% |
| case_045 | No strong abnormal pattern detected | 0.0/100 | High | 8315.5 | 0.43% |
| case_075 | No strong abnormal pattern detected | 10.0/100 | High | 4934.4 | 0.67% |
| case_086 | No strong abnormal pattern detected | 10.0/100 | Moderate | 4643.5 | 1.72% |

## Key Findings

- **Clean images:** Both Dice and IoU reach 1.0, confirming the pipeline successfully segments lung regions when the intensity histogram is undisturbed
- **Gradual degradation:** Performance degrades smoothly and consistently as noise increases, demonstrating the pipeline's robustness at moderate noise levels
- **Noise validation:** Measured Gaussian noise means remain close to zero and standard deviations closely match configured target values across all tested cases
- **Web application:** All five representative cases returned low risk scores and anatomically meaningful lung overlays, confirming the practical utility of the pre-screening interface

> 📄 For full results including Recall trends, qualitative overlays, and web application case studies, refer to the project report.

---

# Final Deliverables

- PDF report (Overleaf)  
- Ready-to-run ZIP archive  
- 2-minute demo video  
- Clean GitHub repository  
- Completed time tracker  


---

# Website Demo

A lightweight Flask web application is included under `web/`. The demo provides an interactive interface for visualizing segmentation results and pre-screening outputs without needing to run the full experiment pipeline.

> ⚠️ Note: Before running the demo, make sure you have prepared processed cases. See the [Dataset](#dataset) section for instructions.

## Running Locally
```bash
conda activate clear-lung
python web/app.py
```

Then open the local address shown in the terminal in your browser.

## How to Use

1. **Select a data source** — choose a processed demo case from the dropdown (e.g. `case_001`) or upload your own `.npy` / `.npz` CT volume
2. **Click "Run pre-screening"** — the pipeline will run preprocessing, lung segmentation, and the rule-based screening analysis
3. **Review the results** — the interface displays:
   - Screening result, risk score, and confidence level
   - Lung volume, dense fraction, and asymmetry estimates
   - Lung mask and suspicious-region overlay (teal = lung boundary, orange = suspicious dense regions)
   - Lung intensity histogram for the segmented region
   - Case metadata and run details

## Screening Flag Meanings

| Flag | Meaning |
|------|---------|
| **No strong abnormal pattern detected** | No major density or asymmetry signal |
| **Borderline / review recommended** | Mild-to-moderate suspicious pattern |
| **Possibly abnormal** | Stronger suspicious pattern or poor segmentation outcome |

## Uploading Your Own Data

The demo supports `.npz` file uploads with the following format:

| Key | Required | Description |
|-----|----------|-------------|
| `ct` | ✅ | 3D CT volume as a NumPy array |
| `mask` | ❌ | 3D binary ground-truth lung mask (optional) |
| `spacing_zyx` | ❌ | 3 voxel spacing values in Z, Y, X order (optional) |

> ⚠️ Note: This is a research prototype and not a diagnostic tool.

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