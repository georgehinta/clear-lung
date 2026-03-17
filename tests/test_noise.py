import numpy as np

from src.noise.api import apply_noise


def test_gaussian_is_deterministic_with_seed():
    x = np.zeros((8, 8, 8), dtype=np.float32)
    cfg = {"type": "gaussian", "level": 5.0, "seed": 42}

    y1 = apply_noise(x, cfg)
    y2 = apply_noise(x, cfg)

    assert np.array_equal(y1, y2)


def test_poisson_is_deterministic_with_seed():
    x = np.linspace(-1.0, 1.0, num=8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)
    cfg = {"type": "poisson", "level": 20.0, "seed": 7}

    y1 = apply_noise(x, cfg)
    y2 = apply_noise(x, cfg)

    assert np.array_equal(y1, y2)


def test_apply_noise_with_none_level_returns_copy():
    x = np.random.default_rng(1).normal(size=(4, 4, 4)).astype(np.float32)
    y = apply_noise(x, {"type": "gaussian", "level": None, "seed": 1})

    assert np.array_equal(x, y)
    assert y is not x
