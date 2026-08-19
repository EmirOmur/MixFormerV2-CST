"""
Split-level and sweep-level CST evaluation runners, with failure
isolation: a single sequence failing does not abort the split; a
single policy candidate failing does not abort the sweep.
"""
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .metrics import summarize_tracking
from ..tracking.policy import build_mixformer_tracker, run_sequence

SWEEP_METRIC_COLUMNS = [
    "num_frames", "num_visible_eval_frames", "mean_iou", "median_iou", "success_auc",
    "success_iou_0_50", "success_iou_0_75", "precision_20px", "normalized_precision_0_20",
    "mean_center_error_px", "median_center_error_px", "mean_norm_center_error",
    "mean_inference_ms", "mean_fps",
]


def get_split_seq_dirs(split_root: Path):
    return sorted([p for p in Path(split_root).iterdir() if p.is_dir() and (p / "IR_label.json").exists()])


def evaluate_cst_policy(mixformerv2_root, config_name, checkpoint_path, policy, seq_dirs,
                         max_frames_per_seq=None, save_per_sequence_dir=None, desc="CST evaluation"):
    """
    Runs every sequence in seq_dirs under `policy`. A single sequence's
    failure is caught and recorded, not raised — the split only fails
    if EVERY sequence fails.
    """
    if save_per_sequence_dir is not None:
        save_per_sequence_dir = Path(save_per_sequence_dir)
        save_per_sequence_dir.mkdir(parents=True, exist_ok=True)

    def tracker_factory():
        return build_mixformer_tracker(mixformerv2_root, config_name, checkpoint_path, policy)

    all_frames, seq_summaries, failures = [], [], []
    for seq_dir in tqdm(seq_dirs, desc=desc):
        try:
            seq_df = run_sequence(tracker_factory, seq_dir, max_frames=max_frames_per_seq)
            summary = summarize_tracking(seq_df)
            summary["sequence"] = seq_dir.name
            all_frames.append(seq_df)
            seq_summaries.append(summary)
            if save_per_sequence_dir is not None:
                seq_df.to_csv(save_per_sequence_dir / f"{seq_dir.name}_frames.csv", index=False)
        except Exception as exc:
            failures.append({"sequence": seq_dir.name, "error": repr(exc)})
            print("FAILED:", seq_dir.name, "->", repr(exc))
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not all_frames:
        raise RuntimeError(f"{desc}: no sequence completed successfully.")

    frame_df = pd.concat(all_frames, ignore_index=True)
    sequence_df = pd.DataFrame(seq_summaries)
    failed_df = pd.DataFrame(failures)
    summary = summarize_tracking(frame_df)
    summary["num_sequences_ok"] = int(len(sequence_df))
    summary["num_sequences_failed"] = int(len(failed_df))
    return frame_df, sequence_df, summary, failed_df


def run_policy_sweep(mixformerv2_root, config_name, checkpoint_path, candidates, seq_dirs,
                      max_frames_per_seq=None, desc_prefix="VAL SWEEP"):
    """
    Runs every candidate policy. A single candidate's failure is caught
    and recorded as status="failed" with NaN metrics — it does NOT
    abort the sweep; the sweep only fails if every candidate fails.
    """
    rows = []
    for policy in candidates:
        try:
            _frame_df, _sequence_df, summary, _failed_df = evaluate_cst_policy(
                mixformerv2_root, config_name, checkpoint_path, policy, seq_dirs,
                max_frames_per_seq=max_frames_per_seq, save_per_sequence_dir=None,
                desc=f"{desc_prefix} | {policy['name']}",
            )
            row = {**policy, **summary, "status": "success", "error": None}
        except Exception as exc:
            row = {**policy, "status": "failed", "error": repr(exc)}
            for col in SWEEP_METRIC_COLUMNS:
                row[col] = np.nan
            row["num_sequences_ok"] = 0
            row["num_sequences_failed"] = len(seq_dirs)
            print("POLICY FAILED:", policy["name"], "->", repr(exc))
        rows.append(row)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def select_best_policy(sweep_df: pd.DataFrame, metric_order=("success_auc", "precision_20px", "mean_iou")):
    successful = sweep_df[(sweep_df["status"] == "success") & sweep_df["success_auc"].notna()].copy()
    if successful.empty:
        raise RuntimeError("No CST validation policy completed successfully.")

    sort_cols = [c for c in metric_order if c in successful.columns]
    best_row = successful.sort_values(sort_cols, ascending=[False] * len(sort_cols)).iloc[0]

    return {
        "name": str(best_row["name"]),
        "search_factor": float(best_row["search_factor"]),
        "update_interval": int(best_row["update_interval"]),
        "online_size": int(best_row["online_size"]),
    }


def save_split_tables_and_manifest(frame_df, sequence_df, summary, failed_df, split_name, out_dir: Path,
                                    checkpoint_path, policy, gpu_name=None, torch_version=None, cuda_version=None):
    out_dir = Path(out_dir)
    table_dir = out_dir / "tables"
    metadata_dir = out_dir / "metadata"
    table_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    frame_df.to_csv(table_dir / f"{split_name}_frame_metrics.csv", index=False)
    sequence_df.to_csv(table_dir / f"{split_name}_sequence_metrics.csv", index=False)
    failed_df.to_csv(table_dir / f"{split_name}_failed_sequences.csv", index=False)
    (table_dir / f"{split_name}_summary.json").write_text(json.dumps(summary, indent=2))

    manifest = {
        "split": split_name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_name": Path(checkpoint_path).name,
        "policy": policy,
        "summary": summary,
        "gpu": gpu_name or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "torch": torch_version or torch.__version__,
        "cuda": cuda_version or str(torch.version.cuda),
    }
    manifest_path = metadata_dir / f"{split_name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path
