# CLEAR-LUNG

CT Lung Evaluation And Robustness. A 3D lung segmentation pipeline for chest CT scans that measures how much the segmentation falls apart when you add noise to the scan. It also has a small Flask web demo that overlays the lung mask on a CT slice and gives a rule-based pre-screening summary.

Team project for CMPT 419 (Biomedical Image Computing) at SFU, Spring 2026.

<img src="figure/dice_vs_noise.png" width="420"/> <img src="figure/iou_vs_noise.png" width="420"/>

## What I built

This was a five-person project. My part:

- Set up the project skeleton and the main pipeline in `src/main.py` that runs load, preprocess, noise, segment and evaluate for every case and noise level, driven by the YAML configs.
- Wrote the data preparation for the QIN dataset: `scripts/setup_raw_data.py`, `scripts/prepare_qin_dataset.py` (matches each CT series to its expert segmentation in the raw DICOM download and saves them as NumPy volumes) and `scripts/verify_processed.py`, plus the dataset loader in `src/io/qin_dataset.py`.
- Wrote the configs and the original README, and did some of the web app display work at the end.

The rest of the team:

- **Jacky**: preprocessing, the rule-based pre-screening, robustness analysis and the results notebooks
- **Jea Oh**: threshold and region-growing segmentation, morphology cleanup and the Flask web app
- **Mouryan**: Gaussian and Poisson noise injection
- **Zhiyi**: the metrics (Dice, IoU, precision, recall, volume error) and the statistics

## How it works

1. **Preprocess.** Convert to Hounsfield units, resample to 1.5 mm voxels, clip to the lung range and normalize.
2. **Add noise.** Gaussian or Poisson noise at a set of levels from the config.
3. **Segment.** Threshold the air-like voxels, drop the air outside the body (anything touching the border), keep the two largest components and clean them up with morphology. There is also a region-growing method.
4. **Evaluate.** Compare each mask against the expert mask from the dataset and write per-case metrics, summary tables and plots to `results/<run_id>/`.

The web demo runs the same preprocessing and segmentation on one case, then flags dense regions inside the lung mask and scores the scan with simple rules (dense fraction, left/right asymmetry, lung volume). It is a class prototype, not a diagnostic tool.

## Run it

Python 3.10 or newer. With pip:

```bash
git clone https://github.com/georgehinta/clear-lung
cd clear-lung
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or with conda: `conda env create -f requirements.yml` then `conda activate clear-lung`.

### Quick try with synthetic data (no download)

```bash
python create_synthetic_data.py                  # 3 fake 100x100x100 CT cases in data/processed/
python run.py --config configs/quick_test.yaml   # pipeline + metrics, output in results/
python web/app.py                                # web demo at http://127.0.0.1:5000
pytest                                           # 12 unit tests
```

The synthetic cases are two air-filled ellipsoids inside a cylinder of soft tissue. They are only there to check the code runs. On them the quick test gets a Dice of about 0.96 at the lowest noise level and drops to 0 at the highest.

### Real data

We used the [QIN LUNG CT Segmentation dataset](https://www.cancerimagingarchive.net/analysis-result/qin-lungct-seg/) from The Cancer Imaging Archive: 31 chest CT scans with expert lung masks, about 6 to 7 GB. It is not included here.

1. Download the CT images and segmentations with the NBIA Data Retriever and put them under `data/raw/QIN_LUNG_CT/`.
2. Convert them to the NumPy format the pipeline reads:

   ```bash
   python scripts/setup_raw_data.py --raw-root data/raw/QIN_LUNG_CT --validate
   python scripts/prepare_data.py --raw-root data/raw/QIN_LUNG_CT --processed-root data/processed
   ```

   This reads every DICOM header, so it takes a few minutes. Add `--limit 2` to try it on two cases first. If you kept the default TCIA folder name, use `--raw-root "data/raw/manifest-1545169187866/QIN_LUNG_CT"`.
3. Run an experiment:

   ```bash
   python src/main.py --config configs/full_experiment.yaml
   ```

   Other configs: `baseline.yaml`, `noise_gaussian.yaml`, `noise_poisson.yaml`.

Each processed case ends up as `data/processed/<case_id>/` with `ct.npy`, `mask.npy` and `meta.json`.

## Results

On the real QIN scans, Dice and IoU go down steadily as the Gaussian noise level goes up (charts at the top). The measured noise matched what the config asked for: mean close to 0 and standard deviation within 0.001 of the target level.

In the web demo, the five cases we checked by hand all came back as "No strong abnormal pattern detected", with risk scores between 0 and 20 out of 100:

| Case | Risk score | Lung volume (mL) | Dense fraction |
|------|-----------|------------------|----------------|
| case_005 | 20/100 | 5088.5 | 1.52% |
| case_025 | 10/100 | 4524.9 | 1.00% |
| case_045 | 0/100 | 8315.5 | 0.43% |
| case_075 | 10/100 | 4934.4 | 0.67% |
| case_086 | 10/100 | 4643.5 | 1.72% |

## Repo layout

```text
configs/      experiment configs (quick_test, baseline, full_experiment, noise_*)
scripts/      dataset setup, DICOM to NumPy conversion, figure generation
src/
  io/           DICOM readers and the dataset loader
  preprocess/   HU conversion, resampling, normalization
  noise/        Gaussian and Poisson noise
  segmentation/ threshold, region growing, morphology
  metrics/      Dice, IoU, precision/recall, volume error
  analysis/     robustness summaries and statistics
  screening/    rule-based pre-screening for the web demo
  visualization/
  main.py       the experiment runner
web/          Flask demo
notebooks/    project overview and results dashboard
tests/        pytest unit tests
```

## Notes

- Tech: Python, NumPy, SciPy, scikit-image, SimpleITK, pydicom, Flask, pytest.
- License: AGPL-3.0, which came with the course project template.
- This public copy keeps the team's real commit history. Teammates are credited by first name only. Course links and student numbers were removed from the files and the history. Two later commits fix the synthetic data script so the quick test runs, and add `requirements.txt`.
- How AI was used: TODO George. The cleanup for this public copy (history scrub, the synthetic data fix and this README) was done with Claude Code.
