from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import morphology


from skimage.filters import threshold_otsu


def threshold_segment(ct: np.ndarray, cfg: dict) -> np.ndarray:
    """Threshold-based lesion segmentation.

    This method is tuned for lesion segmentation in the QIN lung dataset.

    Steps:
    1) Identify lung air region using a broad HU threshold.
    2) Remove external air (components touching the image border).
    3) Find dense candidates within the lung (e.g., nodules/lesions) using Otsu.
    4) Keep a single candidate component in a reasonable size range.

    Parameters
    ----------
    ct : np.ndarray
        Preprocessed CT volume (3D)
    cfg : dict
        Configuration with keys:
        - use_otsu: bool, default True (find lesion candidates inside lung)
        - lung_lower: float, default -1000 (HU)
        - lung_upper: float, default -400 (HU)
        - min_size: int, default 100 (minimum lesion voxel count)
        - max_size: int, default 100000 (maximum lesion voxel count)

    Returns
    -------
    mask : np.ndarray
        Binary mask of lesion regions (uint8)
    """

    # Configuration
    use_percentile = cfg.get("use_percentile", True)
    lesion_percentile = float(cfg.get("lesion_percentile", 99.9))
    lesion_thresh = float(cfg.get("lesion_thresh", -500.0))

    lung_lower = cfg.get("lung_lower", -1000)
    lung_upper = cfg.get("lung_upper", -400)
    min_size = cfg.get("min_size", 100)
    max_size = cfg.get("max_size", 100000)

    # 1) Broad lung region (air + lung tissue) via HU threshold
    lung_mask = (ct >= lung_lower) & (ct <= lung_upper)

    # 2) Remove background air outside the body (regions touching the volume borders)
    labeled, num_features = ndimage.label(lung_mask)
    if num_features > 0:
        border_labels = set()
        border_labels.update(np.unique(labeled[0, ...]))
        border_labels.update(np.unique(labeled[-1, ...]))
        border_labels.update(np.unique(labeled[:, 0, :]))
        border_labels.update(np.unique(labeled[:, -1, :]))
        border_labels.update(np.unique(labeled[:, :, 0]))
        border_labels.update(np.unique(labeled[:, :, -1]))
        border_labels.discard(0)

        if border_labels:
            lung_mask = np.isin(labeled, list(border_labels), invert=True)

    # Keep only the two largest lung components (left/right lung)
    labeled, num_features = ndimage.label(lung_mask)
    if num_features > 2:
        sizes = ndimage.sum(lung_mask, labeled, range(1, num_features + 1))
        sorted_indices = np.argsort(sizes)[::-1]  # descending
        keep_labels = sorted_indices[:2] + 1
        lung_mask = np.isin(labeled, keep_labels)

    # 3) Within lung, find dense candidate regions (possible lesions)
    lesion_mask = np.zeros_like(lung_mask, dtype=bool)
    if np.any(lung_mask):
        if use_percentile:
            try:
                thr = np.percentile(ct[lung_mask], lesion_percentile)
                lesion_mask = (ct > thr) & lung_mask
            except Exception:
                lesion_mask = (ct > lesion_thresh) & lung_mask
        else:
            lesion_mask = (ct > lesion_thresh) & lung_mask

    # 4) Select the best lesion candidate(s) by size
    labeled, num_features = ndimage.label(lesion_mask)
    best_mask = np.zeros_like(lesion_mask)
    if num_features > 0:
        sizes = ndimage.sum(lesion_mask, labeled, range(1, num_features + 1))
        # Keep components within a reasonable size range
        selection = [i + 1 for i, s in enumerate(sizes) if min_size <= s <= max_size]
        if selection:
            # Choose the largest component within the desired size range
            selected_sizes = [(i, sizes[i - 1]) for i in selection]
            best_label = max(selected_sizes, key=lambda x: x[1])[0]
            best_mask = labeled == best_label
        else:
            # If no component in range, keep the largest component (as fallback)
            largest_label = int(np.argmax(sizes)) + 1
            best_mask = labeled == largest_label

    # Final cleanup
    out_mask = morphology.closing(best_mask, morphology.ball(2))
    out_mask = morphology.remove_small_objects(out_mask, min_size=min_size)

    return out_mask.astype(np.uint8)

    # Remove small objects
    mask = morphology.remove_small_objects(mask, min_size=min_size)

    # Label connected components
    labeled, num_features = ndimage.label(mask)

    # Keep only the two largest components (assuming left and right lung)
    if num_features > 2:
        sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
        sorted_indices = np.argsort(sizes)[::-1]  # descending
        keep_labels = sorted_indices[:2] + 1  # +1 because labels start at 1
        mask = np.isin(labeled, keep_labels)

    return mask.astype(np.uint8)
