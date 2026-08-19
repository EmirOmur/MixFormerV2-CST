"""
Lightweight, GPU-free tests for src/evaluation/metrics.py — the
CST metric formulas (IoU, center error, success AUC, etc.).
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    bbox_iou_xywh, calculate_tracking_errors, extract_prediction, summarize_tracking,
)


def test_iou_identical_boxes_is_one():
    box = [10, 10, 20, 20]
    assert bbox_iou_xywh(box, box) == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    a = [0, 0, 10, 10]
    b = [100, 100, 10, 10]
    assert bbox_iou_xywh(a, b) == pytest.approx(0.0)


def test_iou_degenerate_box_is_nan():
    a = [0, 0, 0, 10]  # zero width
    b = [0, 0, 10, 10]
    assert np.isnan(bbox_iou_xywh(a, b))


def test_iou_known_overlap():
    a = [0, 0, 10, 10]     # area 100
    b = [5, 0, 10, 10]     # area 100, overlap = 5x10=50
    # union = 100+100-50=150, iou = 50/150 = 1/3
    assert bbox_iou_xywh(a, b) == pytest.approx(1 / 3, rel=1e-6)


def test_calculate_tracking_errors_zero_for_identical_boxes():
    box = [10, 20, 30, 40]
    errs = calculate_tracking_errors(box, box)
    assert errs["iou"] == pytest.approx(1.0)
    assert errs["center_error_px"] == pytest.approx(0.0)
    assert errs["norm_center_error"] == pytest.approx(0.0)
    assert errs["residual_cx_px"] == pytest.approx(0.0)
    assert errs["residual_w_px"] == pytest.approx(0.0)


def test_extract_prediction_requires_target_bbox():
    with pytest.raises(KeyError):
        extract_prediction({"conf_score": 0.9})


def test_extract_prediction_score_priority_order():
    out = {"target_bbox": [1, 2, 3, 4], "score": 0.1, "conf_score": 0.9}
    bbox, score = extract_prediction(out)
    assert list(bbox) == [1, 2, 3, 4]
    assert score == pytest.approx(0.9)  # conf_score takes priority over score


def test_summarize_tracking_perfect_predictions():
    n = 10
    df = pd.DataFrame({
        "gt_exist": [True] * n,
        "iou": [1.0] * n,
        "center_error_px": [0.0] * n,
        "norm_center_error": [0.0] * n,
        "inference_ms": [10.0] * n,
    })
    summary = summarize_tracking(df)
    assert summary["mean_iou"] == pytest.approx(1.0)
    assert summary["success_auc"] == pytest.approx(1.0)
    assert summary["success_iou_0_50"] == pytest.approx(1.0)
    assert summary["precision_20px"] == pytest.approx(1.0)
    assert summary["mean_fps"] == pytest.approx(100.0)


def test_summarize_tracking_no_valid_frames():
    df = pd.DataFrame({
        "gt_exist": [False, False],
        "iou": [np.nan, np.nan],
        "center_error_px": [np.nan, np.nan],
        "norm_center_error": [np.nan, np.nan],
        "inference_ms": [np.nan, np.nan],
    })
    summary = summarize_tracking(df)
    assert summary["num_visible_eval_frames"] == 0
    assert "mean_iou" not in summary
