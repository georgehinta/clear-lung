import numpy as np

from src.screening.prescreen import run_prescreen


def test_prescreen_flags_dense_region():
    ct = np.full((8, 32, 32), -800.0, dtype=np.float32)
    mask = np.zeros_like(ct, dtype=np.uint8)
    mask[:, 6:26, 6:26] = 1
    ct[:, 14:20, 14:20] = 100.0

    result = run_prescreen(ct, mask, (1.5, 1.5, 1.5))

    assert result['score'] > 0
    assert result['suspicious_mask'].sum() > 0
    assert result['status'] in {
        'Borderline / review recommended',
        'Possibly abnormal',
        'No strong abnormal pattern detected',
    }


def test_prescreen_filters_tiny_regions_and_is_cautious_about_confidence():
    ct = np.full((8, 64, 64), -820.0, dtype=np.float32)
    mask = np.zeros_like(ct, dtype=np.uint8)
    mask[:, 10:54, 8:56] = 1
    # Tiny bright spots should be filtered out by min component size
    ct[:, 20:22, 20:22] = 120.0
    result = run_prescreen(ct, mask, (1.5, 1.5, 1.5))
    assert result['suspicious_mask'].sum() == 0
    assert result['confidence'] in {'Moderate', 'High'}


def test_prescreen_suppresses_medial_hilar_false_positives():
    ct = np.full((8, 64, 64), -820.0, dtype=np.float32)
    mask = np.zeros_like(ct, dtype=np.uint8)
    mask[:, 8:56, 8:56] = 1
    # Create a dense strip near the mediastinal side of each lung half
    ct[:, 22:42, 28:34] = 120.0
    result = run_prescreen(ct, mask, (1.5, 1.5, 1.5))
    # Central strip should be mostly suppressed
    assert result['suspicious_mask'][:, :, 28:34].sum() == 0
