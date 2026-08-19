#!/usr/bin/env python3
"""
make upload — (re)upload everything already produced locally to
DagsHub/MLflow. Safe to re-run any number of times (e.g. if MLflow was
unreachable during earlier stages) — it only reads outputs/, never
regenerates or deletes anything, and reuses the same pipeline MLflow
run (outputs/state/mlflow_run_id.txt) as every other stage.

Uploads, if present on disk:
    dataset_audit/                          <- outputs/artifacts/dataset_audit
    training/metrics, training/plots, training/logs
    checkpoints/selected, checkpoints/metadata   (final selected + best checkpoint only,
                                                   NOT every epoch checkpoint — see
                                                   configs/train.yaml checkpoint policy)
    posttrain_evaluation/checkpoint_selected
    posttrain_evaluation/validation (incl. policy_sweep)
    posttrain_evaluation/test
    posttrain_evaluation/final_train_val_test_manifest.json
    posttrain_evaluation/validation_vs_test_summary.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import read_done
from src.training.checkpoint_manager import checkpoint_for_epoch, checkpoint_dir as ckpt_dir_fn
from src.training.config_gen import CST_CONFIG_NAME
from src.mlflow_utils.tracking import init_mlflow, log_provenance, safe_log_artifact, pipeline_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")  # accepted for Makefile uniformity; upload is always safe to rerun
    args = parser.parse_args()

    paths = get_paths()
    ensure_output_dirs(paths)

    mlflow = init_mlflow()
    uploaded, skipped = [], []

    def upload(local_path, artifact_path, label):
        p = Path(local_path)
        if not p.exists():
            skipped.append(label)
            return
        ok = safe_log_artifact(mlflow, p, artifact_path)
        (uploaded if ok else skipped).append(label)

    with pipeline_run(mlflow, paths.state_dir, run_name=f"cst_finetune_{CST_CONFIG_NAME}"):
        log_provenance(mlflow, paths.mixformerv2_root)

        upload(paths.artifacts_dir / "dataset_audit", "dataset_audit", "dataset_audit")
        upload(paths.training_dir / "metrics", "training/metrics", "training/metrics")
        upload(paths.training_dir / "plots", "training/plots", "training/plots")
        upload(paths.logs_dir / "train_stdout.log", "training/logs", "training/logs")

        checkpoint_meta = read_done(paths, "checkpoint_selected")
        if checkpoint_meta:
            selected_path = Path(checkpoint_meta["summary"]["selected_checkpoint_path"])
            upload(selected_path, "checkpoints/selected", "checkpoints/selected")
            upload(paths.state_dir / "checkpoint_selected.json", "checkpoints/metadata", "checkpoints/metadata")
            upload(selected_path, "posttrain_evaluation/checkpoint_selected", "posttrain_evaluation/checkpoint_selected")

            train_meta = read_done(paths, "train")
            best_epoch = (train_meta or {}).get("summary", {}).get("best_epoch")
            if best_epoch is not None:
                cdir = ckpt_dir_fn(paths.training_dir, CST_CONFIG_NAME)
                best_ckpt = checkpoint_for_epoch(cdir, best_epoch)
                if best_ckpt and best_ckpt.resolve() != selected_path.resolve():
                    upload(best_ckpt, "checkpoints/best", "checkpoints/best (distinct from selected)")

        upload(paths.validation_dir, "posttrain_evaluation/validation", "posttrain_evaluation/validation")
        upload(paths.test_dir, "posttrain_evaluation/test", "posttrain_evaluation/test")
        upload(paths.artifacts_dir / "final_train_val_test_manifest.json",
               "posttrain_evaluation", "final_train_val_test_manifest.json")
        upload(paths.artifacts_dir / "validation_vs_test_summary.csv",
               "posttrain_evaluation", "validation_vs_test_summary.csv")

    print(f"\nUploaded {len(uploaded)} artifact group(s): {', '.join(uploaded) if uploaded else '(none)'}")
    if skipped:
        print(f"Skipped {len(skipped)} (not found locally yet, or upload failed — safe to `make upload` again later): "
              f"{', '.join(skipped)}")


if __name__ == "__main__":
    main()
