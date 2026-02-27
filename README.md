# CLEAR-LUNG -- CT Lung Evaluation And Robustness

CLEAR-LUNG builds a 3D lung segmentation pipeline for thoracic CT scans.
The project evaluates segmentation robustness under controlled noise perturbations 
(Gaussian and Poisson) and analyzes performance degradation using Dice, IoU, 
and volumetric consistency metrics.

## Important Links

| [Timesheet](https://google.com) | [Slack channel](https://google.com) | [Project report](https://google.com) |
|-----------|---------------|-------------------------|


- Timesheet: [timesheet link removed]
- Slack channel: [Slack link removed]
- Project report: [report link removed]


## Video/demo/GIF
Record a short video (1:40 - 2 minutes maximum) or gif or a simple screen recording or even using PowerPoint with audio or with text, showcasing your work.


## Table of Contents
1. [Demo](#demo)

2. [Installation](#installation)

3. [Reproducing this project](#repro)

4. [Guidance](#guide)

5. [Dataset](#Dataset)

6. [Tentative Project File Structure](#structure)


<a name="demo"></a>
## 1. Example demo

A minimal example to showcase your work

```python
from amazing import amazingexample
imgs = amazingexample.demo()
for img in imgs:
    view(img)
```

### What to find where

Explain briefly what files are found where

```bash
repository
├── src                          ## source code of the package itself
├── scripts                      ## scripts, if needed
├── docs                         ## If needed, documentation   
├── README.md                    ## You are here
├── requirements.yml             ## If you use conda
```

<a name="installation"></a>

## 2. Installation

Provide sufficient instructions to reproduce and install your project. 
Provide _exact_ versions, test on CSIL or reference workstations.

```bash
git clone $THISREPO
cd $THISREPO
conda env create -f requirements.yml
conda activate amazing
```

<a name="repro"></a>
## 3. Reproduction
Demonstrate how your work can be reproduced, e.g. the results in your report.
```bash
mkdir tmp && cd tmp
wget https://yourstorageisourbusiness.com/dataset.zip
unzip dataset.zip
conda activate amazing
python evaluate.py --epochs=10 --data=/in/put/dir
```
Data can be found at ...
Output will be saved in ...

<a name="guide"></a>
## 4. Guidance

- Use [git](https://git-scm.com/book/en/v2)
    - Do NOT use history re-editing (rebase)
    - Commit messages should be informative:
        - No: 'this should fix it', 'bump' commit messages
        - Yes: 'Resolve invalid API call in updating X'
    - Do NOT include IDE folders (.idea), or hidden files. Update your .gitignore where needed.
    - Do NOT use the repository to upload data
- Use [VSCode](https://code.visualstudio.com/) or a similarly powerful IDE
- Use [Copilot for free](https://dev.to/twizelissa/how-to-enable-github-copilot-for-free-as-student-4kal)
- Sign up for [GitHub Education](https://education.github.com/)

## 5. Dataset

We use the **QIN LUNG CT Segmentation Dataset** from The Cancer Imaging Archive (TCIA).

Dataset Link:
https://www.cancerimagingarchive.net/analysis-result/qin-lungct-seg/

Description:
- Thoracic CT scans
- Expert-annotated lung masks
- 3D volumetric data
- Suitable for supervised lung segmentation

## Why QIN Lung CT Segmentation?

- Provides expert lung masks
- Clean structure for segmentation tasks
- Smaller and manageable size
- Well-suited for robustness experiments
- Avoids complexity of nodule-level annotations (e.g., LIDC)

### Download Instructions

1. Download from TCIA portal
2. Place raw DICOM/NIfTI files inside:

data/raw/

3. Processed volumes and masks will be stored in:

data/processed/

## 6. Tentative Project File Structure
```
R3L-CT/
│
├── README.md                    # Project overview + quick start
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installation
├── LICENSE                      # MIT or Apache 2.0
│
├── configs/                     # Experiment configurations
│   ├── baseline.yaml
│   ├── noise_gaussian.yaml
│   ├── noise_poisson.yaml
│   ├── full_experiment.yaml
│   └── quick_test.yaml          # Fast subset for testing
│
├── data/                        # NOT committed to git
│   ├── raw/
│   ├── processed/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   │
│   ├── io/                      # Data loading
│   │   ├── __init__.py
│   │   ├── dicom_loader.py
│   │   ├── nifti_loader.py
│   │   └── dataset.py
│   │
│   ├── preprocess/              # Preprocessing
│   │   ├── __init__.py
│   │   ├── hu_conversion.py
│   │   ├── resampling.py
│   │   ├── normalization.py
│   │   └── pipeline.py
│   │
│   ├── lung_extract/            # Lung extraction
│   │   ├── __init__.py
│   │   ├── threshold_extract.py
│   │   ├── morphology_cleanup.py
│   │   └── extractor.py
│   │
│   ├── noise/                   # Noise injection
│   │   ├── __init__.py
│   │   ├── gaussian_noise.py
│   │   ├── poisson_noise.py
│   │   └── injector.py
│   │
│   ├── segment/                 # Segmentation methods
│   │   ├── __init__.py
│   │   ├── base_segmenter.py
│   │   ├── otsu_segment.py
│   │   ├── kmeans_segment.py
│   │   ├── gmm_segment.py
│   │   ├── region_growing.py
│   │   └── factory.py
│   │
│   ├── postprocess/             # Postprocessing
│   │   ├── __init__.py
│   │   ├── morphology.py
│   │   ├── component_filter.py
│   │   └── cleaner.py
│   │
│   ├── metrics/                 # Evaluation metrics
│   │   ├── __init__.py
│   │   ├── dice.py
│   │   ├── iou.py
│   │   ├── precision_recall.py
│   │   ├── volume.py
│   │   └── evaluator.py
│   │
│   ├── analysis/                # Analysis utilities
│   │   ├── __init__.py
│   │   ├── robustness.py
│   │   ├── statistics.py
│   │   └── ablation.py
│   │
│   ├── viz/                     # Visualization
│   │   ├── __init__.py
│   │   ├── slice_viewer.py
│   │   ├── overlay.py
│   │   ├── plots.py
│   │   └── report_figures.py
│   │
│   └── main.py                  # Main experiment runner
│
├── notebooks/                   # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_demo.ipynb
│   ├── 03_segmentation_comparison.ipynb
│   ├── 04_robustness_analysis.ipynb
│   └── 05_final_results.ipynb
│
├── results/                     # Output directory
│   ├── figures/
│   ├── tables/
│   ├── metrics/
│   └── .gitkeep
│
├── tests/                       # Unit tests
│   ├── test_preprocess.py
│   ├── test_segment.py
│   └── test_metrics.py
│
├── docs/                        # Documentation
│   ├── report/
│   │   └── main.tex             # LaTeX report
│   └── slides/
│       └── presentation.pptx
│
└── scripts/                     # Utility scripts
    ├── download_data.sh
    ├── run_experiments.sh
    └── generate_report_figures.py
```
