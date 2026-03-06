from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * inter / denom)


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def _precision(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    if tp + fp == 0:
        return 1.0
    return float(tp / (tp + fp))


def _recall(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()
    if tp + fn == 0:
        return 1.0
    return float(tp / (tp + fn))


def _volume_error(pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    voxel_volume = float(spacing[0] * spacing[1] * spacing[2])
    pred_vol = pred.astype(bool).sum() * voxel_volume
    gt_vol = gt.astype(bool).sum() * voxel_volume
    if gt_vol == 0:
        return 0.0
    return float(abs(pred_vol - gt_vol) / gt_vol * 100.0)


def evaluate(
    mask_pred: np.ndarray,
    mask_gt: np.ndarray,
    spacing: Tuple[float, float, float],
    cfg: Dict,
) -> Dict[str, float]:
    return {
        "dice": _dice(mask_pred, mask_gt),
        "iou": _iou(mask_pred, mask_gt),
        "precision": _precision(mask_pred, mask_gt),
        "recall": _recall(mask_pred, mask_gt),
        "volume_error": _volume_error(mask_pred, mask_gt, spacing),
    }