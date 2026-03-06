"""
Segmentation API - Main entry point for the lung seg.
It gives the unified segment_lung(ct_in, cfg) -> mask_pred interface

Author: Jea Oh
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .threshold import threshold_segment
from .region_grow import region_grow_segment
from .postprocess import postprocess_mask


def segment_lung(ct_in: np.ndarray, cfg: Dict) -> np.ndarray:
    """
    Main segmentation API function.

    Supports multiple methods with automatic postprocessing.
    """

    # getting method (default: threshold)
    method = cfg.get("method", "threshold")

    # validating input
    if ct_in.ndim != 3:
        raise ValueError(f"Incorrect input, Expecting 3D volume, got shape {ct_in.shape}")


    # selecting and running segmentation method
    if method == "threshold":
        mask = run_threshold(ct_in, cfg)
    elif method == "region_grow":
        mask = run_region_grow(ct_in, cfg)
    else:
        raise ValueError(f"Unknown method inputted: {method}. "
                         f"Only three options: threshold, region_grow, watershed")

    return mask.astype(np.uint8)

def run_threshold(ct_in: np.ndarray, cfg: Dict) -> np.ndarray:
    
    return threshold_segment(ct_in, threshold_cfg)

def run_region_grow(ct_in: np.ndarray, cfg: Dict) -> np.ndarray:

    return region_growing_segment(ct_in, rg_cfg)

# Default Configuration
def get_default_config(method: str = "threshold", normalized: bool = False) -> Dict:
    """
    getting default config for the segmentation method.

    Parameters

    Method : str -> segmentation method name
    Normalized: bool -> if true, use normalized input ranges [-1, 1] instead of using HU

    returns cfg : dict -> default configuration
    """
    return cfg

def save_overlay_figure(
    ct_slice: np.ndarray,
    mask_slice: np.ndarray,
    save_path: str,
    title: str = "CT slice and mask contour",
    ) -> None:
    """
    the goal here is to save overlay figure showing CT slice with mask contour
    Parameters
    ct_slice : np.ndarray -> 2D CT slice (H, W)
    mask_slice : np.ndarray -> 2D binary mask slice (H, W)
    save_path : str -> Path to save the figure
    title : str -> Figure title
    """
    import matplotlib.pyplot as plt
    from skimage import measure as sk_measure

def save_multi_slice_overlay(
    ct_volume: np.ndarray,
    mask_volume: np.ndarray,
    save_path: str,
    num_slices: int = 6,
    title: str = "Lung segmentation Results",
    )-> None:

    """
    saving the overaly figure with multiple slices
    Parameters
    ct_volume : np.ndarray -> 3D CT volume (D, H, W)
    mask_volume : np.ndarray -> 3D mask volume (D, H, W)
    save_path : str -> Path to save the figure
    num_slices : int -> Number of slices to show
    title : str ->Figure title
    """
    import matplotlib.pyplot as plt
    from skimage import measure as sk_measure