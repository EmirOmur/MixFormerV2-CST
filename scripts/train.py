#!/usr/bin/env python3
"""
make train / make resume — CST fine-tune of MixFormerV2-S.

Resume behavior: the upstream trainer ALWAYS auto-resumes from the
latest checkpoint under the run's checkpoint directory
(trainer.train(..., load_latest=True) — see lib/train/train_script_mixformer.py).
That means a plain `make train` is already safe to re-run after a
crash or a closed terminal/SSH session — this script's RESUME/FORCE
flags only add explicit safety around that default:

  (no flag)  auto-resumes if a checkpoint exists, starts fresh otherwise.
  --resume   same, but errors out if no checkpoint exists (you expected
             to continue a run and there's nothing to continue).
  --force    wipes the checkpoint directory first, then starts fresh
             even if a previous run's checkpoints exist.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import guard_stage, mark_done
from src.utils.local_env import ensure_local_env_files
from src.utils.checkpoint_compat import set_torch_force_no_weights_only_load
from src.utils.config import load_train_config
from src.training import checkpoint_manager, trainer_launch
from src.training.config_gen import CST_CONFIG_NAME, generate_cst_config
from src.training.plots import save_training_plots
from src.mlflow_utils.tracking import is_mlflow_configured, init_mlflow, log_provenance, safe_log_metrics, safe_log_artifact, pipeline_run

STAGE = "train"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    paths = get_paths()
    ensure_output_dirs(paths)
    ensure_local_env_files(paths)
    set_torch_force_no_weights_only_load()

    train_cfg = load_train_config()
    if args.batch_size:
        train_cfg["training"]["batch_size"] = args.batch_size

    ckpt_dir = checkpoint_manager.checkpoint_dir(paths.training_dir, CST_CONFIG_NAME)
    existing = checkpoint_manager.list_checkpoints(ckpt_dir)

    if args.force:
        if ckpt_dir.exists():
            print(f"FORCE=1: removing existing checkpoint dir {ckpt_dir}")
            shutil.rmtree(ckpt_dir)
        existing = []
    elif args.resume and not existing:
        print(f"RESUME=1 but no checkpoint found under {ckpt_dir} — nothing to resume.", file=sys.stderr)
        sys.exit(1)

    if guard_stage(paths, STAGE, args.force):
        return

    if existing:
        print(f"Found {len(existing)} existing checkpoint(s); training will auto-resume from {existing[-1].name}.")
    else:
        print("No existing checkpoints; starting fresh from the pretrained warm-start checkpoint.")

    if not paths.pretrained_checkpoint.exists():
        print(f"Pretrained checkpoint not found: {paths.pretrained_checkpoint}", file=sys.stderr)
        sys.exit(1)

    config_path = generate_cst_config(paths.mixformerv2_root, train_cfg)
    print(f"Generated CST training config: {config_path}")

    t = train_cfg["training"]
    env = trainer_launch.build_train_env(
        dict(os.environ),
        warmstart_checkpoint=paths.pretrained_checkpoint,
        freeze_backbone=t["freeze_backbone"],
        save_every_epoch=(train_cfg["checkpoint"]["save_every_epochs"] == 1),
        amp_enabled=train_cfg["amp"]["enabled"],
        grad_accum_steps=train_cfg["gradient_accumulation_steps"],
        generate_score_labels=t["generate_score_labels"],
        cst_data_root=paths.cst_data_root,
    )

    log_path = paths.logs_dir / "train_stdout.log"
    print(f"Streaming training log to {log_path}")

    rc, elapsed, monitor = trainer_launch.run_training(
        mixformerv2_root=paths.mixformerv2_root,
        config_name=CST_CONFIG_NAME,
        save_dir=paths.training_dir,
        env=env,
        log_path=log_path,
        ckpt_dir=ckpt_dir,
        keep_last=train_cfg["checkpoint"]["keep_last"],
        keep_best=train_cfg["checkpoint"]["keep_best"],
    )

    checkpoints_after = checkpoint_manager.list_checkpoints(ckpt_dir)
    checkpoint_created = len(checkpoints_after) > 0

    stdout_text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    status = trainer_launch.check_training_success(rc, stdout_text, checkpoint_created)

    metrics_csv = paths.training_dir / "metrics" / "parsed_training_metrics.csv"
    metrics_df = trainer_launch.write_structured_metrics(monitor, metrics_csv)
    plot_paths = save_training_plots(metrics_df, paths.training_dir / "plots")

    print(f"\nTraining wall time: {elapsed / 60:.1f} min ({elapsed / 3600:.2f} h)")
    print(f"Checkpoints on disk: {len(checkpoints_after)}")
    if monitor.best_epoch is not None:
        print(f"Best validation IoU epoch (live-parsed): {monitor.best_epoch} (IoU={monitor.best_val_iou:.4f})")

    if is_mlflow_configured():
        try:
            mlflow = init_mlflow()
            with pipeline_run(mlflow, paths.state_dir, run_name=f"cst_finetune_{CST_CONFIG_NAME}"):
                log_provenance(mlflow, paths.mixformerv2_root)
                mlflow.log_params({f"train_{k}": v for k, v in t.items() if not isinstance(v, dict)})
                mlflow.log_metric("training_wall_seconds", elapsed)
                mlflow.log_metric("checkpoint_created", float(checkpoint_created))
                mlflow.log_metric("training_success", float(status["success"]))
                if monitor.best_val_iou is not None:
                    mlflow.log_metric("best_trainer_val_iou", monitor.best_val_iou)
                for _, row in metrics_df.iterrows():
                    step = int(row.get("epoch", 0)) * 1_000_000 + int(row.get("iteration", 0))
                    safe_log_metrics(mlflow, row.get("phase", "train"), row.to_dict(), step=step)
                safe_log_artifact(mlflow, metrics_csv, "training/metrics")
                safe_log_artifact(mlflow, paths.training_dir / "plots", "training/plots")
                safe_log_artifact(mlflow, log_path, "training/logs")
        except Exception as exc:
            print(f"[mlflow] WARNING: training-time MLflow logging failed (local outputs are unaffected): {exc!r}")
    else:
        print("[mlflow] Not configured — skipping live logging. Fill in .env and run `make upload` later.")

    if not status["success"]:
        print("\nTRAINING FAILED:")
        for reason in status["failure_reasons"]:
            print(f"  - {reason}")
        sys.exit(1)

    mark_done(paths, STAGE, {
        "elapsed_seconds": elapsed,
        "checkpoints": len(checkpoints_after),
        "best_epoch": monitor.best_epoch,
        "best_val_iou": monitor.best_val_iou,
        "backbone_freeze_ok": status["backbone_freeze_ok"],
    })
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
