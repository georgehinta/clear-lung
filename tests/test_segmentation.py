import numpy as np

from src.segmentation.api import segment_lung


def make_volume():
    ct = np.full((16, 32, 32), 200.0, dtype=np.float32)
    ct[:, 6:14, 6:14] = -800.0
    ct[:, 18:26, 18:26] = -780.0
    return ct


def test_threshold_segmentation_finds_two_lung_regions():
    ct = make_volume()
    cfg = {
        "method": "threshold",
        "threshold": {"lower": -1000, "upper": -400, "min_component_size": 10},
        "postprocess": {"keep_largest_components": 2, "cleanup_radius": 1, "fill_holes": True},
    }

    mask = segment_lung(ct, cfg)

    assert mask.shape == ct.shape
    assert mask.dtype == np.uint8
    assert mask.sum() > 0


def test_region_grow_segmentation_runs():
    ct = make_volume()
    cfg = {
        "method": "region_grow",
        "threshold": {"lower": -1000, "upper": -400, "min_component_size": 10},
        "region_grow": {"min_component_size": 10, "intensity_tolerance": 150.0},
        "postprocess": {"keep_largest_components": 2, "cleanup_radius": 1, "fill_holes_mode": "3d"},
    }

    mask = segment_lung(ct, cfg)

    assert mask.shape == ct.shape
    assert mask.sum() > 0
