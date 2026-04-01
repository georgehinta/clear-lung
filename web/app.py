from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.io.qin_dataset import QINDataset
from src.preprocess.pipeline import preprocess_volume
from src.segmentation.api import segment_lung
from src.screening.prescreen import run_prescreen

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 300 * 1024 * 1024

ALLOWED_EXTENSIONS = {'.npy', '.npz'}
DEFAULT_CFG = {
    'preprocess': {
        'hu_clip': {'min': -1000, 'max': 400},
        'target_spacing': [1.5, 1.5, 1.5],
        'normalization': 'none',
    },
    'segmentation': {
        'method': 'threshold',
        'normalized': False,
        'threshold': {
            'lower': -1000,
            'upper': -400,
            'normalized_lower': -1.8,
            'normalized_upper': -0.2,
            'min_component_size': 500,
        },
        'postprocess': {
            'keep_largest_components': 2,
            'cleanup_radius': 2,
            'fill_holes': True,
            'fill_holes_mode': 'slice',
        },
    },
}


def _allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def _load_demo_case(case_id: str) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float, float], Dict[str, Any]]:
    processed_root = PROJECT_ROOT / 'data' / 'processed'
    dataset = QINDataset(processed_root=processed_root, case_ids=[case_id])
    case = dataset[0]
    return case.ct, case.mask_gt, tuple(case.spacing), case.meta


def _load_uploaded(file_storage) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float, float], Dict[str, Any]]:
    if not file_storage or not file_storage.filename:
        raise ValueError('No upload file was provided.')
    if not _allowed(file_storage.filename):
        raise ValueError('Only .npy and .npz files are supported right now.')

    suffix = Path(secure_filename(file_storage.filename)).suffix.lower()
    if suffix == '.npy':
        ct = np.load(file_storage)
        mask = None
        spacing = (1.5, 1.5, 1.5)
        meta = {'source': 'upload', 'filename': file_storage.filename}
    else:
        data = np.load(file_storage, allow_pickle=True)
        if 'ct' not in data:
            raise ValueError('The .npz file must contain a ct array.')
        ct = data['ct']
        mask = data['mask'] if 'mask' in data else None
        spacing = tuple(data['spacing_zyx'].tolist()) if 'spacing_zyx' in data else (1.5, 1.5, 1.5)
        meta = {'source': 'upload', 'filename': file_storage.filename}
        if 'meta' in data:
            try:
                raw_meta = data['meta'].item() if hasattr(data['meta'], 'item') else data['meta']
                if isinstance(raw_meta, dict):
                    meta.update(raw_meta)
            except Exception:
                pass
    ct = np.asarray(ct)
    if ct.ndim != 3:
        raise ValueError(f'Expected a 3D CT volume, got shape {ct.shape}.')
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != ct.shape:
            raise ValueError('Uploaded mask shape does not match the CT volume shape.')
    return ct.astype(np.float32), mask, tuple(float(x) for x in spacing), meta


def _choose_slice(mask: np.ndarray) -> int:
    if mask is not None and np.any(mask):
        counts = mask.reshape(mask.shape[0], -1).sum(axis=1)
        return int(np.argmax(counts))
    return 0


def _to_base64_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def _overlay_figure(ct: np.ndarray, lung_mask: np.ndarray, suspicious_mask: np.ndarray, slice_idx: int, title: str) -> str:
    from skimage import measure as sk_measure

    ct_slice = np.clip(ct[slice_idx].astype(np.float32), -1000, 400)
    lung_slice = lung_mask[slice_idx].astype(float)
    suspicious_slice = suspicious_mask[slice_idx].astype(float)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(ct_slice, cmap='gray')
    for contour in sk_measure.find_contours(lung_slice, 0.5):
        ax.plot(contour[:, 1], contour[:, 0], linewidth=1.5, color='#2dd4bf')
    for contour in sk_measure.find_contours(suspicious_slice, 0.5):
        ax.plot(contour[:, 1], contour[:, 0], linewidth=1.5, color='#f97316')
    ax.set_title(title)
    ax.axis('off')
    return _to_base64_png(fig)


def _hist_figure(ct: np.ndarray, lung_mask: np.ndarray) -> str:
    vals = ct[lung_mask.astype(bool)] if np.any(lung_mask) else ct.ravel()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(vals, bins=50)
    ax.set_title('Lung intensity histogram')
    ax.set_xlabel('Intensity')
    ax.set_ylabel('Voxel count')
    return _to_base64_png(fig)


def _prepare_case(case_source: str, selected_case: Optional[str], upload) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float, float], Dict[str, Any]]:
    if case_source == 'demo':
        if not selected_case:
            raise ValueError('Please choose a demo case.')
        return _load_demo_case(selected_case)
    return _load_uploaded(upload)


def _compute_gt_dice_safely(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Tuple[Optional[float], Optional[str]]:
    """
    Compute a GT Dice score more conservatively.

    The website can receive masks that are in a different grid/order than the
    prediction. We therefore try to compare in GT space and only surface a
    value when the alignment looks plausible enough to trust.
    """
    from itertools import permutations
    from scipy.ndimage import zoom

    pred_mask = np.asarray(pred_mask).astype(bool)
    gt_mask = np.asarray(gt_mask).astype(bool)

    if pred_mask.ndim != 3 or gt_mask.ndim != 3:
        return None, 'Ground-truth Dice unavailable: expected 3D masks.'

    best_dice = -1.0

    def _dice(a: np.ndarray, b: np.ndarray) -> float:
        a = a.astype(bool)
        b = b.astype(bool)
        denom = a.sum() + b.sum()
        if denom == 0:
            return 1.0
        return float(2.0 * np.logical_and(a, b).sum() / denom)

    # Compare in GT space by resampling the prediction back to the GT grid.
    # This is usually more stable for display/demo validation.
    perms = list(permutations(range(3)))
    for perm in perms:
        pred_perm = np.transpose(pred_mask, perm)
        zoom_factors = np.array(gt_mask.shape, dtype=np.float32) / np.array(pred_perm.shape, dtype=np.float32)
        pred_rs = zoom(pred_perm.astype(np.float32), zoom_factors, order=0, mode='nearest') > 0.5
        if pred_rs.shape != gt_mask.shape:
            continue
        best_dice = max(best_dice, _dice(pred_rs, gt_mask))

    # If the best achievable overlap is still tiny, the displayed value is more
    # misleading than helpful. Hide it and show a note instead.
    if best_dice < 0:
        return None, 'Ground-truth Dice unavailable: alignment check failed.'
    if best_dice < 0.05:
        return None, 'Ground-truth Dice hidden: mask alignment could not be verified reliably.'
    return round(best_dice, 3), None


def _run_case(ct: np.ndarray, mask_gt: Optional[np.ndarray], spacing: Tuple[float, float, float]) -> Dict[str, Any]:
    from scipy.ndimage import zoom

    ct_pp, spacing_pp = preprocess_volume(ct, spacing, DEFAULT_CFG['preprocess'])
    lung_mask = segment_lung(ct_pp, DEFAULT_CFG['segmentation'])
    prescreen = run_prescreen(ct_pp, lung_mask, spacing_pp)
    suspicious_mask = prescreen.pop('suspicious_mask')
    slice_idx = _choose_slice(lung_mask)

    result = {
        'prescreen': prescreen,
        'slice_idx': slice_idx,
        'overlay_png': _overlay_figure(ct_pp, lung_mask, suspicious_mask, slice_idx, 'Lung mask and suspicious-region overlay'),
        'hist_png': _hist_figure(ct_pp, lung_mask),
        'mask_voxels': int(lung_mask.sum()),
        'suspicious_voxels': int(suspicious_mask.sum()),
        'shape': tuple(int(x) for x in ct_pp.shape),
        'spacing': tuple(float(x) for x in spacing_pp),
    }

    if mask_gt is not None:
        gt_dice, gt_note = _compute_gt_dice_safely(lung_mask, mask_gt)
        if gt_dice is not None:
            result['gt_dice'] = gt_dice
        if gt_note:
            result['gt_note'] = gt_note
    return result


def _list_demo_cases() -> list[str]:
    processed_root = PROJECT_ROOT / 'data' / 'processed'
    if not processed_root.exists():
        return []
    return sorted([p.name for p in processed_root.iterdir() if p.is_dir() and (p / 'ct.npy').exists()])


@app.route('/', methods=['GET', 'POST'])
def index():
    error = None
    result = None
    meta = None
    demo_cases = _list_demo_cases()
    source = 'demo' if demo_cases else 'upload'
    selected_case = demo_cases[0] if demo_cases else None

    if request.method == 'POST':
        source = request.form.get('source', source)
        selected_case = request.form.get('case_id') or selected_case
        try:
            ct, mask_gt, spacing, meta = _prepare_case(source, selected_case, request.files.get('scan_file'))
            result = _run_case(ct, mask_gt, spacing)
            # Add patient name to output, fallback to patient_id/case_id if needed
            if isinstance(meta, dict):
                patient_name = meta.get('patient_name') or meta.get('patient_id') or meta.get('case_id')
                if patient_name is None and 'ct_series' in meta and isinstance(meta['ct_series'], dict):
                    patient_name = meta['ct_series'].get('patient_id')
                result['patient_name'] = patient_name or 'Unknown'

            if meta is not None:
                meta = json.dumps(meta, indent=2)
        except Exception as exc:
            error = str(exc)

    return render_template(
        'index.html',
        demo_cases=demo_cases,
        selected_case=selected_case,
        source=source,
        result=result,
        error=error,
        meta=meta,
    )


if __name__ == '__main__':
    app.run(debug=True)
