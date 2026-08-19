"""
CST-specific tracking policy: candidate loading, tracker factory, and
the per-sequence init/track state machine. Ported from the source
notebook's build_mixformer_tracker / run_sequence.
"""
import importlib
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from ..evaluation.metrics import calculate_tracking_errors, extract_prediction
from ..utils.checkpoint_compat import set_torch_force_no_weights_only_load


def load_policy_candidates(policy_cfg: dict):
    return policy_cfg["candidates"]


def build_mixformer_tracker(mixformerv2_root: Path, config_name: str, checkpoint_path: Path, policy: dict):
    """
    Builds a MixFormerOnline tracker configured with a CST-specific
    policy (search_factor / update_interval / online_size). Requires
    the patched forward_test() tracker/model
    (patches/tracker_forward_test.patch, patches/mixformer_forward_test.patch).
    """
    set_torch_force_no_weights_only_load()

    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    param_module = importlib.import_module("lib.test.parameter.mixformer2_vit_online")
    params = param_module.parameters(config_name, model=str(checkpoint_path))
    params.checkpoint = str(checkpoint_path)
    params.debug = 0
    params.vis_attn = 0
    params.save_all_boxes = False
    params.search_factor = float(policy["search_factor"])
    params.online_size = int(policy["online_size"])
    params.update_interval = int(policy["update_interval"])

    tracker_module = importlib.import_module("lib.test.tracker.mixformer2_vit_online")
    tracker_class = tracker_module.get_tracker_class()

    # Constructor requires a known upstream benchmark-profile name; it
    # does not mean CST data is treated as that benchmark's data. The
    # CST policy is applied immediately below regardless of whatever
    # this profile set as its own defaults.
    tracker = tracker_class(params, "tnl2k")
    tracker.params.search_factor = float(policy["search_factor"])
    tracker.search_factor = float(policy["search_factor"])
    tracker.online_size = int(policy["online_size"])
    tracker.update_interval = int(policy["update_interval"])
    return tracker


def list_frame_paths(seq_dir: Path):
    seq_dir = Path(seq_dir)
    return sorted(list(seq_dir.glob("*.jpg")) + list(seq_dir.glob("*.jpeg")) + list(seq_dir.glob("*.png")))


def load_cst_sequence(seq_dir: Path):
    import json
    seq_dir = Path(seq_dir)
    frame_paths = list_frame_paths(seq_dir)
    with open(seq_dir / "IR_label.json", "r") as f:
        ann = json.load(f)
    if "gt" not in ann:
        raise KeyError(f"{seq_dir.name}: IR_label.json has no 'gt'.")
    gt = np.asarray(ann["gt"], dtype=np.float32)
    if "exist" in ann:
        exist = np.asarray(ann["exist"]).reshape(-1).astype(bool)
    else:
        exist = (gt[:, 2] > 0) & (gt[:, 3] > 0)
    n = min(len(frame_paths), len(gt), len(exist))
    if n == 0:
        raise RuntimeError(f"{seq_dir.name}: no frames/annotations.")
    return {"name": seq_dir.name, "frame_paths": frame_paths[:n], "gt": gt[:n], "exist": exist[:n]}


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_sequence(tracker_factory, seq_dir: Path, max_frames=None):
    """
    tracker_factory: zero-arg callable building a fresh tracker for
    this sequence (keeps GPU memory bounded — one tracker per sequence).
    """
    seq = load_cst_sequence(seq_dir)
    n = len(seq["frame_paths"])
    if max_frames is not None:
        n = min(n, int(max_frames))
    frame_paths, gt, exist = seq["frame_paths"][:n], seq["gt"][:n], seq["exist"][:n]

    valid_init_indices = np.where(exist & (gt[:, 2] > 0) & (gt[:, 3] > 0))[0]
    if len(valid_init_indices) == 0:
        raise RuntimeError(f"{seq['name']}: no visible GT to initialize on.")
    init_idx = int(valid_init_indices[0])

    tracker = tracker_factory()
    rows = []
    initialized = False
    try:
        for i in range(n):
            frame_path = frame_paths[i]
            rgb = read_rgb(frame_path)
            pred = np.full(4, np.nan, dtype=float)
            score = np.nan
            inference_ms = np.nan

            if i < init_idx:
                pass
            elif i == init_idx:
                init_box = gt[i].astype(float).tolist()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                tracker.initialize(rgb, {"init_bbox": init_box})
                torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - t0) * 1000.0
                pred = gt[i].astype(float).copy()
                score = 1.0
                initialized = True
            else:
                if not initialized:
                    continue
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = tracker.track(rgb)
                torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - t0) * 1000.0
                pred, score = extract_prediction(out)

            row = {
                "sequence": seq["name"], "frame_idx": i, "frame_name": frame_path.name,
                "frame_path": str(frame_path), "gt_exist": bool(exist[i]),
                "gt_x": float(gt[i, 0]), "gt_y": float(gt[i, 1]),
                "gt_w": float(gt[i, 2]), "gt_h": float(gt[i, 3]),
                "pred_x": float(pred[0]) if np.isfinite(pred[0]) else np.nan,
                "pred_y": float(pred[1]) if np.isfinite(pred[1]) else np.nan,
                "pred_w": float(pred[2]) if np.isfinite(pred[2]) else np.nan,
                "pred_h": float(pred[3]) if np.isfinite(pred[3]) else np.nan,
                "tracker_score": score, "inference_ms": inference_ms,
            }

            valid_metric_frame = (
                bool(exist[i]) and initialized and np.all(np.isfinite(pred))
                and gt[i, 2] > 0 and gt[i, 3] > 0
            )
            if valid_metric_frame:
                row.update(calculate_tracking_errors(pred, gt[i]))
            else:
                for col in ["iou", "center_error_px", "norm_center_error",
                            "residual_cx_px", "residual_cy_px", "residual_w_px", "residual_h_px"]:
                    row[col] = np.nan
            rows.append(row)
    finally:
        del tracker
        torch.cuda.empty_cache()

    return pd.DataFrame(rows)
