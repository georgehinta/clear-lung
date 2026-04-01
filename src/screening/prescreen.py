from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import ndimage as ndi


@dataclass
class PrescreenResult:
    status: str
    confidence: str
    score: float
    dense_fraction_pct: float
    very_dense_fraction_pct: float
    asymmetry_pct: float
    lung_volume_ml: float
    left_volume_ml: float
    right_volume_ml: float
    noise_std: float
    suspicious_voxels: int
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _volume_ml(mask: np.ndarray, spacing_zyx: Tuple[float, float, float]) -> float:
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    return float(mask.sum()) * voxel_ml


def _left_right_split(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mid = mask.shape[2] // 2
    left = np.zeros_like(mask, dtype=bool)
    right = np.zeros_like(mask, dtype=bool)
    left[:, :, :mid] = mask[:, :, :mid]
    right[:, :, mid:] = mask[:, :, mid:]
    return left, right


def _estimate_noise_std(ct: np.ndarray, lung_mask: np.ndarray) -> float:
    region = ct[lung_mask.astype(bool)] if lung_mask.any() else ct.ravel()
    if region.size < 50:
        region = ct.ravel()
    p25 = np.percentile(region, 25)
    p75 = np.percentile(region, 75)
    iqr = p75 - p25
    return float(iqr / 1.349) if iqr > 0 else float(np.std(region))


def _normalize_for_density(ct: np.ndarray) -> np.ndarray:
    ct = ct.astype(np.float32, copy=False)
    if float(ct.max()) <= 10 and float(ct.min()) >= -10:
        mean = float(np.mean(ct))
        std = float(np.std(ct) + 1e-6)
        return ((ct - mean) / std).astype(np.float32)
    return np.clip(ct, -1000, 400)


def _bbox(mask: np.ndarray) -> Tuple[int, int, int, int, int, int] | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    return int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)


def _suppress_medial_hilar_regions(suspicious: np.ndarray, lung_mask: np.ndarray) -> np.ndarray:
    """Suppress small components near the mediastinal side of each lung.

    Many dense false positives come from hilar vessels and central anatomy. We avoid
    removing all medial findings by only suppressing components that are both mostly
    medial and not especially large.
    """
    suspicious = suspicious.astype(bool)
    left_mask, right_mask = _left_right_split(lung_mask.astype(bool))
    medial = np.zeros_like(suspicious, dtype=bool)

    for half_mask, side in ((left_mask, 'left'), (right_mask, 'right')):
        box = _bbox(half_mask)
        if box is None:
            continue
        _, _, _, _, x0, x1 = box
        width = max(x1 - x0, 1)
        strip = max(int(round(width * 0.22)), 6)
        if side == 'left':
            medial[:, :, max(x1 - strip, x0):x1] |= half_mask[:, :, max(x1 - strip, x0):x1]
        else:
            medial[:, :, x0:min(x0 + strip, x1)] |= half_mask[:, :, x0:min(x0 + strip, x1)]

    labels, num = ndi.label(suspicious)
    if num == 0:
        return suspicious
    out = suspicious.copy()
    for label in range(1, num + 1):
        comp = labels == label
        size = int(comp.sum())
        if size == 0:
            continue
        medial_frac = float((comp & medial).sum()) / float(size)
        coords = np.argwhere(comp)
        spans = coords.max(axis=0) - coords.min(axis=0) + 1
        elongation = float(spans.max()) / float(max(spans.min(), 1))
        if medial_frac >= 0.7 and size < 1500 and elongation >= 2.0:
            out[comp] = False
    return out


def _filter_small_components(mask: np.ndarray, min_size: int = 80) -> np.ndarray:
    mask = mask.astype(bool)
    labels, num = ndi.label(mask)
    if num == 0:
        return mask.astype(np.uint8)
    sizes = np.bincount(labels.ravel())
    keep = np.zeros(num + 1, dtype=bool)
    keep[1:] = sizes[1:] >= int(min_size)
    return keep[labels].astype(np.uint8)


def _build_suspicious_mask(ct: np.ndarray, lung_mask: np.ndarray) -> np.ndarray:
    ct_view = _normalize_for_density(ct)
    lung_mask = lung_mask.astype(bool)
    normalized_input = float(ct.max()) <= 10 and float(ct.min()) >= -10

    if normalized_input:
        suspicious = lung_mask & (ct_view > 0.8)
        very_dense = lung_mask & (ct_view > 1.5)
    else:
        suspicious = lung_mask & (ct_view > -220)
        very_dense = lung_mask & (ct_view > -80)

    suspicious = ndi.binary_opening(suspicious, structure=np.ones((1, 3, 3), dtype=bool))
    suspicious = ndi.binary_closing(suspicious, structure=np.ones((1, 3, 3), dtype=bool))
    suspicious = ndi.binary_fill_holes(suspicious)
    suspicious = suspicious | very_dense
    suspicious = _suppress_medial_hilar_regions(suspicious, lung_mask)
    suspicious = _filter_small_components(suspicious, min_size=40)
    return suspicious.astype(np.uint8)


def run_prescreen(
    ct: np.ndarray,
    lung_mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
) -> Dict[str, Any]:
    ct = np.asarray(ct)
    lung_mask = np.asarray(lung_mask).astype(bool)

    if ct.shape != lung_mask.shape:
        raise ValueError(f'CT and lung mask must have same shape, got {ct.shape} vs {lung_mask.shape}')

    left_mask, right_mask = _left_right_split(lung_mask)
    total_vol = _volume_ml(lung_mask, spacing_zyx)
    left_vol = _volume_ml(left_mask, spacing_zyx)
    right_vol = _volume_ml(right_mask, spacing_zyx)

    denom = max(total_vol, 1e-6)
    asymmetry_pct = abs(left_vol - right_vol) / denom * 100.0

    suspicious_mask = _build_suspicious_mask(ct, lung_mask)
    suspicious_voxels = int(suspicious_mask.sum())
    dense_fraction_pct = 100.0 * suspicious_voxels / max(int(lung_mask.sum()), 1)

    ct_view = _normalize_for_density(ct)
    if float(ct.max()) <= 10 and float(ct.min()) >= -10:
        very_dense_fraction_pct = 100.0 * np.logical_and(lung_mask, ct_view > 1.5).sum() / max(int(lung_mask.sum()), 1)
    else:
        very_dense_fraction_pct = 100.0 * np.logical_and(lung_mask, ct_view > -80).sum() / max(int(lung_mask.sum()), 1)

    noise_std = _estimate_noise_std(ct, lung_mask)

    score = 0.0
    reasons: List[str] = []

    if dense_fraction_pct > 12.0:
        score += 42
        reasons.append('Large fraction of dense voxels inside the lungs.')
    elif dense_fraction_pct > 6.0:
        score += 24
        reasons.append('Moderately elevated dense-voxel fraction inside the lungs.')
    elif dense_fraction_pct > 3.0:
        score += 12
        reasons.append('Mild increase in dense-voxel fraction inside the lungs.')

    if very_dense_fraction_pct > 2.0:
        score += 20
        reasons.append('Noticeable very-dense regions were found inside the lung mask.')
    elif very_dense_fraction_pct > 0.6:
        score += 10
        reasons.append('Some very-dense lung regions were detected.')

    if asymmetry_pct > 18.0:
        score += 20
        reasons.append('Left-right lung volume asymmetry is high.')
    elif asymmetry_pct > 10.0:
        score += 10
        reasons.append('Left-right lung volume asymmetry is moderate.')

    if total_vol < 1800 or total_vol > 8500:
        score += 10
        reasons.append('Estimated lung volume is outside a broad expected range.')

    confidence = 'Moderate'
    if noise_std > 250:
        confidence = 'Low'
        reasons.append('Scan quality appears poor or noisy, so the screening result is less reliable.')
    elif noise_std > 120:
        confidence = 'Moderate'
        reasons.append('Scan quality is moderate, so the screening result should be reviewed carefully.')
    elif score <= 20 and dense_fraction_pct < 1.5 and asymmetry_pct < 10.0:
        confidence = 'High'

    if not lung_mask.any():
        score = 100.0
        confidence = 'Low'
        reasons = ['Lung segmentation failed, so the scan should be reviewed manually.']
        suspicious_mask = np.zeros_like(lung_mask, dtype=np.uint8)
        status = 'Low-confidence / review needed'
    elif score >= 55:
        status = 'Possibly abnormal'
        if confidence == 'High':
            confidence = 'Moderate'
    elif score >= 25:
        status = 'Borderline / review recommended'
    else:
        status = 'No strong abnormal pattern detected'

    result = PrescreenResult(
        status=status,
        confidence=confidence,
        score=round(min(score, 100.0), 1),
        dense_fraction_pct=round(float(dense_fraction_pct), 2),
        very_dense_fraction_pct=round(float(very_dense_fraction_pct), 2),
        asymmetry_pct=round(float(asymmetry_pct), 2),
        lung_volume_ml=round(float(total_vol), 1),
        left_volume_ml=round(float(left_vol), 1),
        right_volume_ml=round(float(right_vol), 1),
        noise_std=round(float(noise_std), 2),
        suspicious_voxels=suspicious_voxels,
        reasons=reasons,
    )
    out = result.to_dict()
    out['suspicious_mask'] = suspicious_mask.astype(np.uint8)
    return out
