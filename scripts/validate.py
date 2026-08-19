#!/usr/bin/env python3
"""
make val — full CST validation tracking evaluation using the policy
selected by `make val-sweep` (never re-tuned here). No sequence/frame
cap: the complete validation split is used.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import guard_stage, mark_done, read_done
from src.utils.local_env import ensure_local_env_files
from src.utils.checkpoint_compat import set_torch_force_no_weights_only_load
from src.utils.config import load_train_config, load_eval_config
from src.dataset.audit import resolve_split_root
from src.training.config_gen import CST_CONFIG_NAME, generate_cst_config
from src.evaluation.full_split import run_full_split_evaluation
from src.mlflow_utils.tracking import is_mlflow_configured, init_mlflow, log_provenance, safe_log_metrics, safe_log_artifact, pipeline_run

STAGE = "validation"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    paths = get_paths()
    ensure_output_dirs(paths)
    ensure_local_env_files(paths)
    set_torch_force_no_weights_only_load()

    if guard_stage(paths, STAGE, args.force):
        return

    checkpoint_meta = read_done(paths, "checkpoint_selected")
    sweep_meta = read_done(paths, "val_sweep")
    if not checkpoint_meta:
        print("No selected checkpoint. Run `make select-checkpoint` first.", file=sys.stderr)
        sys.exit(1)
    if not sweep_meta:
        print("No CST policy sweep result. Run `make val-sweep` first.", file=sys.stderr)
        sys.exit(1)

    checkpoint_path = Path(checkpoint_meta["summary"]["selected_checkpoint_path"])
    policy = sweep_meta["summary"]["best_policy"]

    train_cfg = load_train_config()
    eval_cfg = load_eval_config()
    generate_cst_config(paths.mixformerv2_root, train_cfg)

    val_root = resolve_split_root(paths.cst_data_root, "val")
    out_dir = paths.validation_dir

    print(f"Full validation with selected policy: {policy}")
    result = run_full_split_evaluation(
        paths.mixformerv2_root, CST_CONFIG_NAME, checkpoint_path, policy,
        val_root, "validation", out_dir,
        num_videos=2, video_fps=eval_cfg["video"]["fps"], ffmpeg_reencode=eval_cfg["video"]["ffmpeg_reencode"],
    )

    summary = result["summary"]
    print(f"\nValidation summary: mean_iou={summary.get('mean_iou'):.4f}, "
          f"success_auc={summary.get('success_auc'):.4f}, "
          f"precision_20px={summary.get('precision_20px'):.4f}")

    if is_mlflow_configured():
        try:
            mlflow = init_mlflow()
            with pipeline_run(mlflow, paths.state_dir, run_name=f"cst_finetune_{CST_CONFIG_NAME}"):
                log_provenance(mlflow, paths.mixformerv2_root)
                mlflow.set_tags({f"cst_selected_{k}": str(v) for k, v in policy.items()})
                safe_log_metrics(mlflow, "validation_tracking", summary)
                safe_log_artifact(mlflow, out_dir, "posttrain_evaluation/validation")
        except Exception as exc:
            print(f"[mlflow] WARNING: validation MLflow logging failed (local outputs are unaffected): {exc!r}")

    mark_done(paths, STAGE, {"summary": summary, "policy": policy, "out_dir": str(out_dir)})


if __name__ == "__main__":
    main()
