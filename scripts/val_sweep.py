#!/usr/bin/env python3
"""
make val-sweep — CST-specific tracking policy sweep on a subsample of
the validation split. Test split is NEVER touched here. A single
candidate policy's failure does not abort the sweep (see
src/evaluation/runner.run_policy_sweep). Writes the sweep CSV, a bar
plot, and the selected policy JSON to
outputs/validation/policy_sweep/.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import guard_stage, mark_done, read_done
from src.utils.local_env import ensure_local_env_files
from src.utils.checkpoint_compat import set_torch_force_no_weights_only_load
from src.utils.config import load_train_config, load_policy_config
from src.dataset.audit import resolve_split_root
from src.training.config_gen import CST_CONFIG_NAME, generate_cst_config
from src.evaluation.runner import get_split_seq_dirs, run_policy_sweep, select_best_policy
from src.mlflow_utils.tracking import is_mlflow_configured, init_mlflow, log_provenance, safe_log_artifact, pipeline_run

STAGE = "val_sweep"
MAX_SWEEP_SEQS = 10
RANDOM_SEED = 42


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
    if not checkpoint_meta:
        print("No selected checkpoint found. Run `make select-checkpoint` first.", file=sys.stderr)
        sys.exit(1)
    checkpoint_path = Path(checkpoint_meta["summary"]["selected_checkpoint_path"])

    train_cfg = load_train_config()
    policy_cfg = load_policy_config()
    generate_cst_config(paths.mixformerv2_root, train_cfg)

    val_root = resolve_split_root(paths.cst_data_root, "val")
    all_seq_dirs = get_split_seq_dirs(val_root)
    if not all_seq_dirs:
        print(f"No validation sequences found under {val_root}.", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(train_cfg["training"]["random_seed"])
    if len(all_seq_dirs) > MAX_SWEEP_SEQS:
        idxs = sorted(rng.sample(range(len(all_seq_dirs)), MAX_SWEEP_SEQS))
        sweep_seq_dirs = [all_seq_dirs[i] for i in idxs]
    else:
        sweep_seq_dirs = all_seq_dirs

    print(f"Sweeping {len(policy_cfg['candidates'])} CST policy candidates over "
          f"{len(sweep_seq_dirs)}/{len(all_seq_dirs)} validation sequences.")

    sweep_df = run_policy_sweep(
        paths.mixformerv2_root, CST_CONFIG_NAME, checkpoint_path,
        policy_cfg["candidates"], sweep_seq_dirs, max_frames_per_seq=None,
    )

    sweep_root = paths.validation_dir / "policy_sweep"
    sweep_root.mkdir(parents=True, exist_ok=True)
    sweep_csv = sweep_root / "cst_validation_policy_sweep.csv"
    sweep_df.to_csv(sweep_csv, index=False)

    best_policy = select_best_policy(sweep_df, tuple(policy_cfg["selection"]["metric_order"]))
    best_policy_json = sweep_root / "selected_cst_policy.json"
    best_policy_json.write_text(json.dumps(best_policy, indent=2))

    successful = sweep_df[sweep_df["status"] == "success"].sort_values("success_auc", ascending=False)
    if not successful.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(successful["name"], successful["success_auc"])
        ax.set_ylabel("Success AUC")
        ax.set_title("CST validation policy sweep")
        plt.xticks(rotation=30, ha="right")
        fig.savefig(sweep_root / "validation_policy_success_auc.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    print(f"\nSelected policy: {best_policy}")
    print(f"Sweep CSV: {sweep_csv}")

    if is_mlflow_configured():
        try:
            mlflow = init_mlflow()
            with pipeline_run(mlflow, paths.state_dir, run_name=f"cst_finetune_{CST_CONFIG_NAME}"):
                log_provenance(mlflow, paths.mixformerv2_root)
                mlflow.set_tags({f"cst_selected_{k}": str(v) for k, v in best_policy.items()})
                safe_log_artifact(mlflow, sweep_root, "posttrain_evaluation/validation/policy_sweep")
        except Exception as exc:
            print(f"[mlflow] WARNING: sweep MLflow logging failed (local outputs are unaffected): {exc!r}")

    mark_done(paths, STAGE, {
        "sweep_csv": str(sweep_csv), "best_policy": best_policy,
        "num_candidates": len(policy_cfg["candidates"]), "num_sweep_sequences": len(sweep_seq_dirs),
    })


if __name__ == "__main__":
    main()
