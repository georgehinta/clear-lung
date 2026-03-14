from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import morphology


def threshold_segment(ct: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Simple threshold-based lung segmentation.

    Steps:
    1. Threshold CT values to isolate lung tissue
    2. Morphological operations to clean up
    3. Keep largest connected components (left and right lung)

    Parameters
    ----------
    ct : np.ndarray
        Preprocessed CT volume (3D)
    cfg : dict
        Configuration with keys:
        - lower_thresh: float, default -600
        - upper_thresh: float, default -400
        - min_size: int, default 1000 (minimum component size in voxels)

    Returns
    -------
    mask : np.ndarray
        Binary mask of lung regions (uint8)
    """
    # Get thresholds from config
    lower_thresh = cfg.get("lower_thresh", -600)
    upper_thresh = cfg.get("upper_thresh", -400)
    min_size = cfg.get("min_size", 1000)

    # Threshold
    mask = (ct >= lower_thresh) & (ct <= upper_thresh)

    # Morphological closing to fill small holes
    mask = morphology.binary_closing(mask, morphology.ball(2))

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
