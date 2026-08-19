"""
CST tracking metric formulas. Ported from the source notebook's
`summarize_tracking` (the notebook defined this twice with a
np.trapz / np.trapezoid inconsistency between a fresh run and its
crash-recovery cell — this port standardizes on np.trapezoid
everywhere, per the task's explicit instruction).
"""
import numpy as np


def bbox_iou_xywh(a, b) -> float:
    ax, ay, aw, ah = [float(x) for x in a]
    bx, by, bw, bh = [float(x) for x in b]
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return np.nan
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return np.nan
    return float(inter / union)


def xywh_to_cxcywh(box):
    x, y, w, h = [float(v) for v in box]
    return np.array([x + 0.5 * w, y + 0.5 * h, w, h], dtype=float)


def calculate_tracking_errors(pred, gt) -> dict:
    p = xywh_to_cxcywh(pred)
    g = xywh_to_cxcywh(gt)
    dx, dy, dw, dh = p[0] - g[0], p[1] - g[1], p[2] - g[2], p[3] - g[3]
    center_error = float(np.hypot(dx, dy))
    norm_center_error = float(np.hypot(dx / max(g[2], 1e-6), dy / max(g[3], 1e-6)))
    return {
        "iou": bbox_iou_xywh(pred, gt),
        "center_error_px": center_error,
        "norm_center_error": norm_center_error,
        "residual_cx_px": float(dx),
        "residual_cy_px": float(dy),
        "residual_w_px": float(dw),
        "residual_h_px": float(dh),
    }


def extract_prediction(out: dict):
    if not isinstance(out, dict):
        raise TypeError(f"Tracker output is not a dict: {type(out)}")
    if "target_bbox" not in out:
        raise KeyError(f"target_bbox missing. Keys: {list(out.keys())}")
    bbox = np.asarray(out["target_bbox"], dtype=float).reshape(-1)
    if len(bbox) < 4:
        raise RuntimeError(f"Invalid bbox: {bbox}")
    score = np.nan
    for key in ["conf_score", "target_score", "best_score", "score", "confidence"]:
        if key in out:
            try:
                score = float(np.asarray(out[key]).reshape(-1)[0])
                break
            except Exception:
                pass
    return bbox[:4], score


def summarize_tracking(df) -> dict:
    """
    All headline metrics, computed over frames with gt_exist=True and a
    finite IoU (i.e. frames the tracker was actually running on with
    valid ground truth) — see report metric list in configs/eval.yaml.
    """
    valid = df[df["gt_exist"] & df["iou"].notna()].copy()
    result = {"num_frames": int(len(df)), "num_visible_eval_frames": int(len(valid))}
    if len(valid) == 0:
        return result

    iou = valid["iou"].to_numpy(float)
    center_error = valid["center_error_px"].to_numpy(float)
    norm_center_error = valid["norm_center_error"].to_numpy(float)

    success_thresholds = np.linspace(0.0, 1.0, 101)
    success_rates = np.array([(iou >= t).mean() for t in success_thresholds])

    lat = df["inference_ms"].dropna().to_numpy(float)
    mean_ms = float(lat.mean()) if len(lat) else np.nan

    result.update({
        "mean_iou": float(iou.mean()),
        "median_iou": float(np.median(iou)),
        "success_auc": float(np.trapezoid(success_rates, success_thresholds)),
        "success_iou_0_50": float((iou >= 0.50).mean()),
        "success_iou_0_75": float((iou >= 0.75).mean()),
        "precision_20px": float((center_error <= 20).mean()),
        "normalized_precision_0_20": float((norm_center_error <= 0.20).mean()),
        "mean_center_error_px": float(center_error.mean()),
        "median_center_error_px": float(np.median(center_error)),
        "mean_norm_center_error": float(norm_center_error.mean()),
        "mean_inference_ms": mean_ms,
        "mean_fps": (float(1000.0 / mean_ms) if np.isfinite(mean_ms) and mean_ms > 0 else np.nan),
    })
    return result
