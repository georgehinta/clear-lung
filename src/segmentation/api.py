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
    