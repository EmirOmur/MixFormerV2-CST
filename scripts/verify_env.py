#!/usr/bin/env python3
"""
make verify — full in-container environment verification:
  nvidia-smi, torch.cuda, GPU name/memory, CUDA, PyTorch, MixFormerV2
  imports, config loading, patch status, dataset mount, pretrained
  checkpoint, output write permissions, MLflow configuration, ffmpeg,
  OpenCV video writer — then a real tracker smoke test on one
  validation sequence.

(Docker / NVIDIA Container Runtime themselves are checked on the HOST
side by `make verify`'s _preflight-gpu target, before this script ever
runs inside the container — a container can't verify the Docker
daemon that's hosting it.)
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.config import load_train_config, load_eval_config, load_policy_config
from src.utils.local_env import ensure_local_env_files
from src.utils.checkpoint_compat import set_torch_force_no_weights_only_load, load_trusted_checkpoint
from src.utils.gpu_status import gpu_report, recommend_batch_size

CHECK = "  [OK] "
FAIL = "  [FAIL] "
WARN = "  [WARN] "


class Verifier:
    def __init__(self):
        self.failures = []
        self.warnings = []

    def ok(self, msg):
        print(CHECK + msg)

    def fail(self, msg):
        print(FAIL + msg)
        self.failures.append(msg)

    def warn(self, msg):
        print(WARN + msg)
        self.warnings.append(msg)

    def section(self, title):
        print("\n" + "=" * 72)
        print(title)
        print("=" * 72)


def main():
    v = Verifier()

    v.section("1) nvidia-smi (in-container)")
    if shutil.which("nvidia-smi") is None:
        v.fail("nvidia-smi not found on PATH inside the container.")
    else:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if result.returncode != 0:
            v.fail(f"nvidia-smi failed (rc={result.returncode}): {result.stderr[:300]}")
        else:
            v.ok("nvidia-smi runs inside the container.")

    v.section("2) PyTorch / CUDA")
    report = gpu_report()
    v.ok(f"PyTorch {report['torch_version']}, CUDA {report['cuda_version']}")
    if not report["cuda_available"]:
        v.fail("torch.cuda.is_available() is False.")
    else:
        v.ok(f"GPU: {report['gpu_name']} ({report['gpu_memory_gb']} GB)")
        v.ok(f"Recommended batch size for this GPU: {recommend_batch_size(report['gpu_memory_gb'])}")

    v.section("3) Paths / output write permissions")
    try:
        paths = get_paths()
        ensure_output_dirs(paths)
        probe = paths.output_root / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
        v.ok(f"OUTPUT_ROOT writable: {paths.output_root}")
    except Exception as exc:
        v.fail(f"Path/output setup failed: {exc!r}")
        return finish(v)

    v.section("4) Dataset mount")
    if not paths.cst_data_root.exists():
        v.fail(f"CST_DATA_ROOT does not exist: {paths.cst_data_root}")
    else:
        splits_found = [s for s in ("train", "val", "test") if (paths.cst_data_root / s).exists()]
        if len(splits_found) < 3:
            found_via_scan = 0
            try:
                found_via_scan = sum(1 for _ in paths.cst_data_root.rglob("IR_label.json"))
            except Exception:
                pass
            if found_via_scan == 0:
                v.fail(f"CST_DATA_ROOT mounted but no IR_label.json found under it: {paths.cst_data_root}")
            else:
                v.warn(f"train/val/test subfolders not found directly, but {found_via_scan} IR_label.json files exist under {paths.cst_data_root}.")
        else:
            v.ok(f"Dataset mounted with train/val/test: {paths.cst_data_root}")

    v.section("5) Pretrained checkpoint")
    if not paths.pretrained_checkpoint.exists():
        v.fail(f"Pretrained checkpoint not found: {paths.pretrained_checkpoint}")
    else:
        size_mb = paths.pretrained_checkpoint.stat().st_size / 1024 ** 2
        v.ok(f"Pretrained checkpoint present ({size_mb:.1f} MB): {paths.pretrained_checkpoint}")

    v.section("6) Config loading")
    try:
        train_cfg = load_train_config()
        eval_cfg = load_eval_config()
        policy_cfg = load_policy_config()
        v.ok(f"train.yaml: epochs={train_cfg['training']['epochs']}, "
             f"batch_size={train_cfg['training']['batch_size']}")
        v.ok(f"eval.yaml loaded, cst_policy.yaml: {len(policy_cfg['candidates'])} sweep candidates")
    except Exception as exc:
        v.fail(f"Config loading failed: {exc!r}")

    v.section("7) MixFormerV2 imports + local.py + patch status")
    try:
        ensure_local_env_files(paths)
        sys.path.insert(0, str(paths.mixformerv2_root))
        os.chdir(paths.mixformerv2_root)
        import lib.train.dataset  # noqa: F401
        from lib.train.dataset import CSTAntiUAV  # noqa: F401
        import lib.train.base_functions  # noqa: F401
        import lib.train.actors  # noqa: F401
        import lib.models.mixformer2_vit  # noqa: F401
        import lib.test.tracker.mixformer2_vit_online as tracker_mod
        v.ok("MixFormerV2 + CST adapter imports succeed.")

        import inspect
        track_src = inspect.getsource(tracker_mod.MixFormerOnline.track)
        if "forward_test(" in track_src:
            v.ok("tracker_forward_test patch present (track() calls forward_test()).")
        else:
            v.fail("tracker_forward_test patch NOT detected in track().")
    except Exception as exc:
        v.fail(f"MixFormerV2 import / patch check failed: {exc!r}")

    v.section("8) MLflow configuration")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    dagshub_user = os.environ.get("DAGSHUB_USERNAME")
    dagshub_repo = os.environ.get("DAGSHUB_REPO")
    dagshub_token = os.environ.get("DAGSHUB_TOKEN")
    if not tracking_uri and not (dagshub_user and dagshub_repo):
        v.warn("No MLFLOW_TRACKING_URI and no DAGSHUB_USERNAME/DAGSHUB_REPO set — `make upload` will fail until .env is filled in.")
    else:
        v.ok(f"MLflow target configured (tracking_uri={tracking_uri or f'https://dagshub.com/{dagshub_user}/{dagshub_repo}.mlflow'}).")
    if (dagshub_user or dagshub_repo) and not dagshub_token:
        v.warn("DAGSHUB_USERNAME/DAGSHUB_REPO set but DAGSHUB_TOKEN is empty.")

    v.section("9) ffmpeg / OpenCV VideoWriter")
    if shutil.which("ffmpeg") is None:
        v.warn("ffmpeg not found on PATH — tracking videos will stay in raw mp4v (still playable, less portable).")
    else:
        v.ok("ffmpeg found on PATH.")
    try:
        import cv2
        with tempfile.TemporaryDirectory() as td:
            test_path = Path(td) / "probe.mp4"
            writer = cv2.VideoWriter(str(test_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 64))
            opened = writer.isOpened()
            writer.release()
            if opened:
                v.ok("OpenCV VideoWriter (mp4v) opens successfully.")
            else:
                v.fail("OpenCV VideoWriter failed to open (mp4v codec unavailable).")
    except Exception as exc:
        v.fail(f"OpenCV VideoWriter probe failed: {exc!r}")

    v.section("10) Tracker smoke test (real inference on one validation sequence)")
    try:
        run_tracker_smoke_test(paths, v)
    except Exception as exc:
        v.fail(f"Tracker smoke test failed: {exc!r}")

    finish(v)


def run_tracker_smoke_test(paths, v):
    from src.dataset.audit import resolve_split_root
    from src.training.config_gen import CST_CONFIG_NAME, generate_cst_config
    from src.utils.config import load_train_config
    from src.tracking.policy import build_mixformer_tracker, run_sequence

    if not paths.pretrained_checkpoint.exists():
        v.warn("Skipping tracker smoke test: no pretrained checkpoint available.")
        return
    if not paths.cst_data_root.exists():
        v.warn("Skipping tracker smoke test: no dataset mounted.")
        return

    set_torch_force_no_weights_only_load()
    generate_cst_config(paths.mixformerv2_root, load_train_config())

    val_root = resolve_split_root(paths.cst_data_root, "val")
    seq_dirs = sorted([p for p in val_root.iterdir() if p.is_dir() and (p / "IR_label.json").exists()])
    if not seq_dirs:
        v.warn("No validation sequences found — skipping tracker smoke test.")
        return

    # Prefer a sequence with >=220 frames (long enough to cross a
    # default update_interval boundary and exercise online memory
    # update); fall back to the first sequence otherwise.
    chosen = seq_dirs[0]
    for d in seq_dirs:
        n_frames = len(list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png")))
        if n_frames >= 220:
            chosen = d
            break

    policy = {"name": "smoke", "search_factor": 4.6, "update_interval": 50, "online_size": 3}

    def tracker_factory():
        return build_mixformer_tracker(
            paths.mixformerv2_root, CST_CONFIG_NAME, paths.pretrained_checkpoint, policy
        )

    df = run_sequence(tracker_factory, chosen, max_frames=220)
    n_valid_iou = int(df["iou"].notna().sum())
    if n_valid_iou == 0:
        v.fail(f"Tracker smoke test on {chosen.name}: produced 0 valid IoU measurements.")
    else:
        v.ok(f"Tracker smoke test on {chosen.name}: init + inference + online update OK, "
             f"{n_valid_iou} valid IoU measurements over {len(df)} frames.")


def finish(v: Verifier):
    print("\n" + "=" * 72)
    print(f"VERIFY SUMMARY: {len(v.failures)} failed, {len(v.warnings)} warnings")
    print("=" * 72)
    if v.failures:
        for f in v.failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All checks passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
