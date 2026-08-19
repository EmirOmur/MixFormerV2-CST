#!/usr/bin/env python3
"""
make select-checkpoint — picks the checkpoint for downstream CST
tracking evaluation: the epoch with the best trainer-side validation
IoU (as parsed live during `make train`), falling back to the latest
checkpoint if that epoch's file isn't on disk (it may have been
pruned by the retention policy, or no validation metric was ever
parsed) or if no validation IoU was recorded at all.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import guard_stage, mark_done, read_done
from src.training import checkpoint_manager
from src.training.config_gen import CST_CONFIG_NAME

STAGE = "checkpoint_selected"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    paths = get_paths()
    ensure_output_dirs(paths)

    if guard_stage(paths, STAGE, args.force):
        return

    ckpt_dir = checkpoint_manager.checkpoint_dir(paths.training_dir, CST_CONFIG_NAME)
    all_checkpoints = checkpoint_manager.list_checkpoints(ckpt_dir)
    if not all_checkpoints:
        print(f"No checkpoints found under {ckpt_dir}. Run `make train` first.", file=sys.stderr)
        sys.exit(1)

    latest = all_checkpoints[-1]
    selected = latest
    reason = "latest_checkpoint_fallback"
    best_epoch = None
    best_val_iou = None

    train_summary = read_done(paths, "train")
    if train_summary and train_summary.get("summary", {}).get("best_epoch") is not None:
        best_epoch = train_summary["summary"]["best_epoch"]
        best_val_iou = train_summary["summary"]["best_val_iou"]
        candidate = checkpoint_manager.checkpoint_for_epoch(ckpt_dir, best_epoch)
        if candidate is not None:
            selected = candidate
            reason = "best_trainer_val_mean_iou"
        else:
            print(f"Best epoch {best_epoch} checkpoint not found on disk (pruned?) — falling back to latest.")

    dest = checkpoint_manager.copy_selected_checkpoint(selected, paths.checkpoints_dir)

    metadata = {
        "selected_checkpoint_source": str(selected),
        "selected_checkpoint_path": str(dest),
        "selection_reason": reason,
        "trainer_val_epoch": best_epoch,
        "trainer_val_iou": best_val_iou,
        "num_checkpoints_available": len(all_checkpoints),
    }
    metadata_path = paths.state_dir / "checkpoint_selected.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print(f"Selected checkpoint: {selected.name} (reason: {reason})")
    print(f"Copied to: {dest}")
    print(f"Metadata: {metadata_path}")

    mark_done(paths, STAGE, metadata)


if __name__ == "__main__":
    main()
