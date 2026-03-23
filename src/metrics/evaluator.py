from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class SegmentationEvaluator:
    """
    Evaluator class with original metric logic + batch/summary support for deliverables.
    
    Supports:
    - Binary segmentation evaluation (Dice, IoU, Precision, Recall, Volume Error)
    - Batch processing and summary statistics
    - Optional spacing for volume calculations
    - Configurable threshold for converting predictions to binary
    """
    def __init__(self, spacing: Optional[Tuple[float, float, float]] = None, threshold: float = 0.5):
        """
        Initialize evaluator.
        
        Args:
            spacing: Voxel spacing (x, y, z) for volume calculations. If None, volume_error returns None.
            threshold: Threshold for converting predictions to binary mask (default: 0.5)
        """
        self.spacing = spacing
        self.threshold = threshold

    def _to_binary(self, arr: np.ndarray, is_gt: bool = False) -> np.ndarray:
        """
        Convert array to binary mask.
        
        Args:
            arr: Input array (can be binary or continuous)
            is_gt: If True, use simple > 0 comparison (for ground truth)
                   If False, use self.threshold (for predictions)
        
        Returns:
            Binary mask as bool array
        """
        if is_gt:
            return (arr > 0).astype(bool)
        else:
            return (arr > self.threshold).astype(bool)

    def _dice(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """Dice coefficient: 2*TP/(2*TP+FP+FN)"""
        pred_bin = self._to_binary(pred, is_gt=False)
        gt_bin = self._to_binary(gt, is_gt=True)
        inter = np.logical_and(pred_bin, gt_bin).sum()
        denom = pred_bin.sum() + gt_bin.sum()
        if denom == 0:
            return 1.0
        return float(2.0 * inter / denom)

    def _iou(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """Intersection over Union: TP/(TP+FP+FN)"""
        pred_bin = self._to_binary(pred, is_gt=False)
        gt_bin = self._to_binary(gt, is_gt=True)
        inter = np.logical_and(pred_bin, gt_bin).sum()
        union = np.logical_or(pred_bin, gt_bin).sum()
        if union == 0:
            return 1.0
        return float(inter / union)

    def _precision(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """Precision: TP/(TP+FP)"""
        pred_bin = self._to_binary(pred, is_gt=False)
        gt_bin = self._to_binary(gt, is_gt=True)
        tp = np.logical_and(pred_bin, gt_bin).sum()
        fp = np.logical_and(pred_bin, np.logical_not(gt_bin)).sum()
        if tp + fp == 0:
            return 1.0
        return float(tp / (tp + fp))

    def _recall(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """Recall (Sensitivity): TP/(TP+FN)"""
        pred_bin = self._to_binary(pred, is_gt=False)
        gt_bin = self._to_binary(gt, is_gt=True)
        tp = np.logical_and(pred_bin, gt_bin).sum()
        fn = np.logical_and(np.logical_not(pred_bin), gt_bin).sum()
        if tp + fn == 0:
            return 1.0
        return float(tp / (tp + fn))

    def _volume_error(self, pred: np.ndarray, gt: np.ndarray) -> Optional[float]:
        """
        Volume error: |pred_volume - gt_volume| / gt_volume * 100 (%)
        
        Returns:
            float: Volume error percentage, or None if spacing not provided
        """
        if self.spacing is None:
            return None
        
        pred_bin = self._to_binary(pred, is_gt=False)
        gt_bin = self._to_binary(gt, is_gt=True)
        
        voxel_volume = float(np.prod(self.spacing))
        pred_vol = pred_bin.sum() * voxel_volume
        gt_vol = gt_bin.sum() * voxel_volume
        
        if gt_vol == 0:
            # Both empty: perfect if pred is also empty
            return 0.0 if pred_vol == 0 else None
        
        return float(abs(pred_vol - gt_vol) / gt_vol * 100.0)

    # Add validation
    def _validate_masks(self, pred: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Validate that masks have matching shapes."""
        if pred.shape != gt.shape:
            raise ValueError(f"Mask shape mismatch! Pred: {pred.shape}, GT: {gt.shape}")
        return pred, gt

    # Single-case evaluation
    def evaluate_single(self, mask_pred: np.ndarray, mask_gt: np.ndarray) -> Dict[str, float]:
        """
        Evaluate single case with all metrics.
        
        Args:
            mask_pred: Predicted mask (binary or continuous probability)
            mask_gt: Ground truth mask (binary)
        
        Returns:
            Dictionary with metric values
        """
        pred, gt = self._validate_masks(mask_pred, mask_gt)
        
        metrics = {
            "dice": self._dice(pred, gt),
            "iou": self._iou(pred, gt),
            "precision": self._precision(pred, gt),
            "recall": self._recall(pred, gt),
        }
        
        # Only include volume_error if spacing is provided
        vol_err = self._volume_error(pred, gt)
        if vol_err is not None:
            metrics["volume_error"] = vol_err
        
        return metrics

    # Batch evaluation
    def evaluate_batch(
        self, 
        pred_masks: List[np.ndarray], 
        gt_masks: List[np.ndarray], 
        case_ids: List[str]
    ) -> Dict:
        """
        Evaluate batch of cases.
        
        Args:
            pred_masks: List of predicted masks
            gt_masks: List of ground truth masks
            case_ids: List of case identifiers
        
        Returns:
            Dictionary with per_case DataFrame and summary statistics
        """
        per_case_metrics = []
        for pred, gt, case_id in zip(pred_masks, gt_masks, case_ids):
            metrics = self.evaluate_single(pred, gt)
            metrics["case_id"] = case_id
            per_case_metrics.append(metrics)
        
        # Convert to DataFrame
        per_case_df = pd.DataFrame(per_case_metrics)
        
        # Calculate summary stats (mean/std)
        summary_metrics = {}
        numeric_cols = per_case_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            summary_metrics[f"mean_{col}"] = per_case_df[col].mean()
            summary_metrics[f"std_{col}"] = per_case_df[col].std()
        
        return {"per_case": per_case_df, "summary": summary_metrics}


def evaluate(
    mask_pred: np.ndarray,
    mask_gt: np.ndarray,
    spacing: Optional[Tuple[float, float, float]] = None,
    cfg: Optional[Dict] = None
) -> Dict[str, float]:
    """
    Main evaluation function for single case.
    
    Returns dict of metrics as expected by main.py.
    
    Args:
        mask_pred: Predicted mask
        mask_gt: Ground truth mask
        spacing: Optional voxel spacing for volume calculations
        cfg: Optional config dictionary (unused but kept for compatibility)
    
    Returns:
        Dictionary with metric values
    """
    threshold = cfg.get("eval_threshold", 0.5) if cfg else 0.5
    evaluator = SegmentationEvaluator(spacing=spacing, threshold=threshold)
    return evaluator.evaluate_single(mask_pred, mask_gt)
