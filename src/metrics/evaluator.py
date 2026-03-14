from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

class SegmentationEvaluator:
    """
    Evaluator class with original metric logic + batch/summary support for deliverables.
    """
    def __init__(self, spacing: Optional[Tuple[float, float, float]] = None):
        self.spacing = spacing  # Keep original 3D spacing requirement

    # Use ORIGINAL metric functions (unchanged)
    def _dice(self, pred: np.ndarray, gt: np.ndarray) -> float:
        pred = pred.astype(bool)
        gt = gt.astype(bool)
        inter = np.logical_and(pred, gt).sum()
        denom = pred.sum() + gt.sum()
        if denom == 0:
            return 1.0
        return float(2.0 * inter / denom)

    def _iou(self, pred: np.ndarray, gt: np.ndarray) -> float:
        pred = pred.astype(bool)
        gt = gt.astype(bool)
        inter = np.logical_and(pred, gt).sum()
        union = np.logical_or(pred, gt).sum()
        if union == 0:
            return 1.0
        return float(inter / union)

    def _precision(self, pred: np.ndarray, gt: np.ndarray) -> float:
        pred = pred.astype(bool)
        gt = gt.astype(bool)
        tp = np.logical_and(pred, gt).sum()
        fp = np.logical_and(pred, np.logical_not(gt)).sum()
        if tp + fp == 0:
            return 1.0
        return float(tp / (tp + fp))

    def _recall(self, pred: np.ndarray, gt: np.ndarray) -> float:
        pred = pred.astype(bool)
        gt = gt.astype(bool)
        tp = np.logical_and(pred, gt).sum()
        fn = np.logical_and(np.logical_not(pred), gt).sum()
        if tp + fn == 0:
            return 1.0
        return float(tp / (tp + fn))

    def _volume_error(self, pred: np.ndarray, gt: np.ndarray) -> float:
        if self.spacing is None:
            raise ValueError("Spacing must be provided for volume error calculation")
        voxel_volume = float(self.spacing[0] * self.spacing[1] * self.spacing[2])
        pred_vol = pred.astype(bool).sum() * voxel_volume
        gt_vol = gt.astype(bool).sum() * voxel_volume
        if gt_vol == 0:
            return 0.0
        return float(abs(pred_vol - gt_vol) / gt_vol * 100.0)

    # Add validation (critical for reliability)
    def _validate_masks(self, pred: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if pred.shape != gt.shape:
            raise ValueError(f"Mask shape mismatch! Pred: {pred.shape}, GT: {gt.shape}")
        return pred, gt

    # Single-case evaluation (matches original `evaluate()` but with validation)
    def evaluate_single(self, mask_pred: np.ndarray, mask_gt: np.ndarray) -> Dict[str, float]:
        pred, gt = self._validate_masks(mask_pred, mask_gt)
        return {
            "dice": self._dice(pred, gt),
            "iou": self._iou(pred, gt),
            "precision": self._precision(pred, gt),
            "recall": self._recall(pred, gt),
            "volume_error": self._volume_error(pred, gt),
        }

    # Batch evaluation (required for deliverables)
    def evaluate_batch(
        self, 
        pred_masks: List[np.ndarray], 
        gt_masks: List[np.ndarray], 
        case_ids: List[str]
    ) -> Dict:
        per_case_metrics = []
        for pred, gt, case_id in zip(pred_masks, gt_masks, case_ids):
            metrics = self.evaluate_single(pred, gt)
            metrics["case_id"] = case_id
            per_case_metrics.append(metrics)
        
        # Convert to DataFrame (for CSV export)
        per_case_df = pd.DataFrame(per_case_metrics)
        
        # Calculate summary stats (mean/std)
        summary_metrics = {}
        numeric_cols = per_case_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            summary_metrics[f"mean_{col}"] = per_case_df[col].mean()
            summary_metrics[f"std_{col}"] = per_case_df[col].std()
        
        return {"per_case": per_case_df, "summary": summary_metrics}


def evaluate(mask_pred: np.ndarray, mask_gt: np.ndarray, spacing: Tuple[float, float, float], cfg: Dict) -> Dict[str, float]:
    """
    Main evaluation function for single case.
    Returns dict of metrics as expected by main.py.
    """
    evaluator = SegmentationEvaluator(spacing=spacing)
    
    dice = evaluator._dice(mask_pred, mask_gt)
    iou = evaluator._iou(mask_pred, mask_gt)
    precision = evaluator._precision(mask_pred, mask_gt)
    recall = evaluator._recall(mask_pred, mask_gt)
    volume_error = evaluator._volume_error(mask_pred, mask_gt)
    
    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "volume_error": volume_error
    }