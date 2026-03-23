import numpy as np
from typing import Optional, Tuple


def precision(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Calculate Precision (Positive Predictive Value).
    
    Precision = TP / (TP + FP)
    
    Measures what fraction of positive predictions are correct.
    High precision = low false positive rate.
    
    Args:
        pred: Predicted segmentation (can be binary or continuous probability map)
        gt: Ground truth segmentation (binary)
        threshold: Threshold for converting predictions to binary (default: 0.5)
        smooth: Small epsilon for numerical stability (default: 1e-6)
    
    Returns:
        Precision in range [0, 1]
    
    Raises:
        ValueError: If inputs have different shapes
    
    Notes:
        - If no positive predictions, returns 1.0 (no false positives)
        - Used when FP (false positives) cost is high
    
    Examples:
        >>> pred = np.array([1, 1, 0, 0])
        >>> gt = np.array([1, 0, 0, 0])
        >>> precision(pred, gt)  # 1/2 = 0.5
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate TP and FP
    tp = np.logical_and(pred_bin, gt_bin).sum()
    fp = np.logical_and(pred_bin, np.logical_not(gt_bin)).sum()
    
    # Precision formula
    precision_val = tp / (tp + fp + smooth)
    
    return float(precision_val)


def recall(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Calculate Recall (Sensitivity, True Positive Rate).
    
    Recall = TP / (TP + FN)
    
    Measures what fraction of actual positives are detected.
    High recall = low false negative rate.
    
    Args:
        pred: Predicted segmentation (can be binary or continuous probability map)
        gt: Ground truth segmentation (binary)
        threshold: Threshold for converting predictions to binary (default: 0.5)
        smooth: Small epsilon for numerical stability (default: 1e-6)
    
    Returns:
        Recall in range [0, 1]
    
    Raises:
        ValueError: If inputs have different shapes
    
    Notes:
        - If no actual positives, returns 1.0 (can't have false negatives)
        - Used when FN (false negatives) cost is high
        - In medical imaging, recall is often prioritized (missed diagnosis is critical)
    
    Examples:
        >>> pred = np.array([1, 0, 0, 0])
        >>> gt = np.array([1, 1, 0, 0])
        >>> recall(pred, gt)  # 1/2 = 0.5
    """
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    
    # Convert to binary
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate TP and FN
    tp = np.logical_and(pred_bin, gt_bin).sum()
    fn = np.logical_and(np.logical_not(pred_bin), gt_bin).sum()
    
    # Recall formula
    recall_val = tp / (tp + fn + smooth)
    
    return float(recall_val)


def f1_score(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Calculate F1 Score (harmonic mean of Precision and Recall).
    
    F1 = 2 * (Precision * Recall) / (Precision + Recall)
    
    Balanced measure between precision and recall.
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        threshold: Threshold for converting predictions to binary
        smooth: Epsilon for numerical stability
    
    Returns:
        F1 score in range [0, 1]
    
    Notes:
        - F1 = Dice coefficient for binary segmentation
        - Values closer to 1 indicate better balance
    """
    prec = precision(pred, gt, threshold, smooth)
    rec = recall(pred, gt, threshold, smooth)
    
    f1 = 2 * (prec * rec) / (prec + rec + smooth)
    
    return float(f1)


def specificity(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Calculate Specificity (True Negative Rate).
    
    Specificity = TN / (TN + FP)
    
    Measures what fraction of actual negatives are correctly identified.
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        threshold: Threshold for converting predictions to binary
        smooth: Epsilon for numerical stability
    
    Returns:
        Specificity in range [0, 1]
    
    Notes:
        - High specificity = low false positive rate
        - In medical imaging, high specificity is important to avoid false alarms
    """
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    # Calculate TN and FP
    tn = np.logical_and(np.logical_not(pred_bin), np.logical_not(gt_bin)).sum()
    fp = np.logical_and(pred_bin, np.logical_not(gt_bin)).sum()
    
    specificity_val = tn / (tn + fp + smooth)
    
    return float(specificity_val)


def precision_recall_curve(
    pred: np.ndarray,
    gt: np.ndarray,
    num_thresholds: int = 100
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate precision-recall curve by varying threshold.
    
    Args:
        pred: Predicted segmentation (continuous probability map, range [0, 1])
        gt: Ground truth segmentation (binary)
        num_thresholds: Number of thresholds to evaluate (default: 100)
    
    Returns:
        Tuple of (thresholds, precisions, recalls)
    
    Notes:
        - Assumes pred is in range [0, 1]
        - Useful for selecting optimal threshold
    """
    # Ensure pred is in [0, 1]
    pred_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
    
    thresholds = np.linspace(0, 1, num_thresholds)
    precisions = []
    recalls = []
    
    for thresh in thresholds:
        prec = precision(pred_norm, gt, threshold=thresh)
        rec = recall(pred_norm, gt, threshold=thresh)
        precisions.append(prec)
        recalls.append(rec)
    
    return thresholds, np.array(precisions), np.array(recalls)


def average_precision(
    pred: np.ndarray,
    gt: np.ndarray,
    num_thresholds: int = 100
) -> float:
    """
    Calculate Average Precision (AP) from precision-recall curve.
    
    Approximates area under the precision-recall curve.
    
    Args:
        pred: Predicted segmentation (continuous probability map)
        gt: Ground truth segmentation (binary)
        num_thresholds: Number of thresholds for evaluation
    
    Returns:
        Average Precision value
    
    Notes:
        - Used in detection/instance segmentation tasks
        - Higher AP indicates better quality predictions
    """
    thresholds, precisions, recalls = precision_recall_curve(pred, gt, num_thresholds)
    
    # Sort by recall (descending)
    sorted_indices = np.argsort(-recalls)
    precisions = precisions[sorted_indices]
    recalls = recalls[sorted_indices]
    
    # Calculate area under curve (trapezoidal rule)
    ap = 0.0
    for i in range(len(recalls) - 1):
        ap += (recalls[i] - recalls[i + 1]) * precisions[i]
    
    return float(ap)


def confusion_matrix(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.5
) -> Tuple[int, int, int, int]:
    """
    Calculate binary confusion matrix.
    
    Args:
        pred: Predicted segmentation
        gt: Ground truth segmentation
        threshold: Threshold for converting predictions to binary
    
    Returns:
        Tuple of (TP, FP, FN, TN)
    """
    pred_bin = (pred > threshold).astype(np.bool_)
    gt_bin = (gt > 0).astype(np.bool_)
    
    tp = int(np.logical_and(pred_bin, gt_bin).sum())
    fp = int(np.logical_and(pred_bin, np.logical_not(gt_bin)).sum())
    fn = int(np.logical_and(np.logical_not(pred_bin), gt_bin).sum())
    tn = int(np.logical_and(np.logical_not(pred_bin), np.logical_not(gt_bin)).sum())
    
    return tp, fp, fn, tn
