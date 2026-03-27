import numpy as np

from src.metrics.evaluator import evaluate


def test_metrics_perfect_overlap():
    gt = np.zeros((4, 4, 4), dtype=np.uint8)
    gt[1:3, 1:3, 1:3] = 1
    pred = gt.copy()

    metrics = evaluate(pred, gt, spacing=(1.0, 1.0, 1.0), cfg={})

    assert metrics["dice"] == 1.0
    assert metrics["iou"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["volume_error"] == 0.0


def test_metrics_shape_mismatch_raises():
    pred = np.zeros((4, 4, 4), dtype=np.uint8)
    gt = np.zeros((5, 4, 4), dtype=np.uint8)

    try:
        evaluate(pred, gt, spacing=(1.0, 1.0, 1.0), cfg={})
        assert False, "Expected ValueError"
    except ValueError:
        assert True
