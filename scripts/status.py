#!/usr/bin/env python3
"""make status — a snapshot of where the pipeline currently stands."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import read_done
from src.utils.git_info import get_repo_git_info, get_vendored_mixformerv2_git_info
from src.utils.gpu_status import gpu_report
from src.training import checkpoint_manager
from src.training.config_gen import CST_CONFIG_NAME


def line(label, value):
    print(f"  {label:<28} {value}")


def main():
    paths = get_paths()
    ensure_output_dirs(paths)

    print("=" * 72)
    print("PIPELINE STATUS")
    print("=" * 72)

    repo_git = get_repo_git_info()
    print("\nRepository:")
    line("git commit", repo_git["git_commit"])
    line("git branch", repo_git["git_branch"])
    line("dirty", repo_git["git_dirty"])
    line("remote", repo_git["git_remote"])

    if paths.mixformerv2_root.exists():
        vendored_git = get_vendored_mixformerv2_git_info(paths.mixformerv2_root)
        line("vendored MixFormerV2 commit", vendored_git["mixformerv2_commit"])

    print("\nGPU:")
    gpu = gpu_report()
    if gpu["cuda_available"]:
        line("device", f"{gpu.get('gpu_name')} ({gpu.get('gpu_memory_gb')} GB)")
        line("torch / cuda", f"{gpu['torch_version']} / {gpu['cuda_version']}")
    else:
        line("device", "CUDA NOT AVAILABLE")

    print("\nTraining:")
    ckpt_dir = checkpoint_manager.checkpoint_dir(paths.training_dir, CST_CONFIG_NAME)
    checkpoints = checkpoint_manager.list_checkpoints(ckpt_dir)
    train_meta = read_done(paths, "train")
    if checkpoints:
        line("latest checkpoint", checkpoints[-1].name)
        line("checkpoints on disk", str(len(checkpoints)))
    else:
        line("latest checkpoint", "(none)")
    line("train stage complete", "yes" if train_meta else "no")
    if train_meta:
        s = train_meta.get("summary", {})
        line("best val epoch (live-parsed)", str(s.get("best_epoch")))
        line("best val IoU", str(s.get("best_val_iou")))

    print("\nSelected checkpoint:")
    checkpoint_meta = read_done(paths, "checkpoint_selected")
    if checkpoint_meta:
        s = checkpoint_meta["summary"]
        line("path", s["selected_checkpoint_path"])
        line("reason", s["selection_reason"])
    else:
        line("status", "not selected yet — run `make select-checkpoint`")

    print("\nCST policy sweep:")
    sweep_meta = read_done(paths, "val_sweep")
    if sweep_meta:
        line("selected policy", str(sweep_meta["summary"]["best_policy"]))
    else:
        line("status", "not run yet — run `make val-sweep`")

    print("\nFull validation:")
    val_meta = read_done(paths, "validation")
    line("status", "complete" if val_meta else "not run yet")
    if val_meta:
        summ = val_meta["summary"]["summary"]
        line("mean_iou / success_auc", f"{summ.get('mean_iou'):.4f} / {summ.get('success_auc'):.4f}")

    print("\nFinal test:")
    test_meta = read_done(paths, "test")
    line("status", "complete" if test_meta else "not run yet")
    if test_meta:
        summ = test_meta["summary"]["summary"]
        line("mean_iou / success_auc", f"{summ.get('mean_iou'):.4f} / {summ.get('success_auc'):.4f}")

    print("\nMLflow:")
    run_id_path = paths.state_dir / "mlflow_run_id.txt"
    line("run id", run_id_path.read_text().strip() if run_id_path.exists() else "(no run started yet)")

    print("\nOutput path:")
    line("OUTPUT_ROOT", str(paths.output_root))

    print()


if __name__ == "__main__":
    main()
