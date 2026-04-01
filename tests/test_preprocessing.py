import numpy as np

from src.preprocess.pipeline import preprocess_volume


def test_preprocess_zscore_keeps_spacing_when_same_target():
    ct = np.linspace(-1200, 600, num=4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    spacing = (1.0, 1.0, 1.0)
    cfg = {
        "hu_clip": {"min": -1000, "max": 400},
        "target_spacing": [1.0, 1.0, 1.0],
        "normalization": "zscore",
    }

    out, out_spacing = preprocess_volume(ct, spacing, cfg)

    assert out.shape == ct.shape
    assert out_spacing == spacing
    assert abs(float(out.mean())) < 1e-5
    assert abs(float(out.std()) - 1.0) < 1e-4


def test_preprocess_minmax_resamples():
    ct = np.ones((4, 4, 4), dtype=np.float32) * -500
    spacing = (2.0, 2.0, 2.0)
    cfg = {
        "hu_clip": {"min": -1000, "max": 400},
        "target_spacing": [1.0, 1.0, 1.0],
        "normalization": "minmax",
    }

    out, out_spacing = preprocess_volume(ct, spacing, cfg)

    assert out.shape == (8, 8, 8)
    assert out_spacing == (1.0, 1.0, 1.0)
    assert np.allclose(out, 0.0)
