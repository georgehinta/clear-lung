"""
This module provides comprehensive evaluation metrics for segmentation tasks:

- Binary Metrics:
  - Dice coefficient
  - Intersection over Union (IoU)
  - Precision, Recall, F1 Score
  - Specificity, Average Precision
  - Volume Error
  - Hausdorff Distance variants
  - Average Surface Distance

- Multi-class Metrics:
  - Per-class evaluation
  - Mean metrics
  - Frequency-weighted metrics

- Batch Evaluation:
  - SegmentationEvaluator class for comprehensive analysis
  - Per-case and summary statistics

Usage:
    >>> from src.metrics import SegmentationEvaluator, dice, iou
    >>> evaluator = SegmentationEvaluator(spacing=(1.0, 1.0, 1.0))
    >>> results = evaluator.evaluate_single(pred_mask, gt_mask)
"""

from .evaluator import SegmentationEvaluator, evaluate

# Dice metrics
from .dice import dice, dice_per_class, mean_dice

# IoU metrics
from .iou import iou, iou_per_class, mean_iou, frequency_weighted_iou

# Precision/Recall metrics
from .precision_recall import (
    precision,
    recall,
    f1_score,
    specificity,
    precision_recall_curve,
    average_precision,
    confusion_matrix,
)

# Volume error metrics
from .volume_error import (
    volume_error,
    signed_volume_error,
    volume_diff_ml,
    hausdorff_distance,
    median_hausdorff_distance,
    avg_surface_distance,
)

__all__ = [
    # Evaluator class
    "SegmentationEvaluator",
    "evaluate",
    # Dice metrics
    "dice",
    "dice_per_class",
    "mean_dice",
    # IoU metrics
    "iou",
    "iou_per_class",
    "mean_iou",
    "frequency_weighted_iou",
    # Precision/Recall metrics
    "precision",
    "recall",
    "f1_score",
    "specificity",
    "precision_recall_curve",
    "average_precision",
    "confusion_matrix",
    # Volume error metrics
    "volume_error",
    "signed_volume_error",
    "volume_diff_ml",
    "hausdorff_distance",
    "median_hausdorff_distance",
    "avg_surface_distance",
]
