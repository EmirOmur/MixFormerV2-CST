"""
Real tracker smoke test: builds an actual MixFormerOnline tracker and
runs it on one validation sequence.

Requires: a CUDA GPU, the vendored+patched MixFormerV2 tree, the
pretrained checkpoint, and a mounted CST dataset. In any environment
missing one of these (including this repo's own CI/authoring sandbox),
the test is SKIPPED rather than faked — see README "Validation" section:
this repository was NOT tested end-to-end on a real GPU/dataset by its
own authoring process; this test is what you run on your workstation
to close that gap.
"""
import sys

import pytest

from src.utils.paths import get_paths


def _environment_ready():
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA GPU available"
    except Exception:
        return False, "torch not importable"

    try:
        paths = get_paths()
    except Exception as exc:
        return False, f"paths not configured: {exc!r}"

    if not paths.mixformerv2_root.exists():
        return False, "vendored MixFormerV2 tree not found"
    if not paths.pretrained_checkpoint.exists():
        return False, "pretrained checkpoint not found"
    if not paths.cst_data_root.exists():
        return False, "CST dataset not mounted"

    return True, ""


_ready, _reason = _environment_ready()


@pytest.mark.skipif(not _ready, reason=f"tracker smoke test requires a full GPU+dataset environment ({_reason})")
def test_tracker_runs_on_one_validation_sequence():
    sys.path.insert(0, str(get_paths().mixformerv2_root))

    from src.dataset.audit import resolve_split_root
    from src.training.config_gen import CST_CONFIG_NAME, generate_cst_config
    from src.tracking.policy import build_mixformer_tracker, run_sequence
    from src.utils.local_env import ensure_local_env_files
    from src.utils.checkpoint_compat import set_torch_force_no_weights_only_load
    from src.utils.config import load_train_config

    paths = get_paths()
    set_torch_force_no_weights_only_load()
    ensure_local_env_files(paths)
    generate_cst_config(paths.mixformerv2_root, load_train_config())

    val_root = resolve_split_root(paths.cst_data_root, "val")
    seq_dirs = sorted([p for p in val_root.iterdir() if p.is_dir() and (p / "IR_label.json").exists()])
    assert seq_dirs, "no validation sequences found"

    policy = {"name": "smoke", "search_factor": 4.6, "update_interval": 50, "online_size": 3}

    def factory():
        return build_mixformer_tracker(paths.mixformerv2_root, CST_CONFIG_NAME, paths.pretrained_checkpoint, policy)

    df = run_sequence(factory, seq_dirs[0], max_frames=220)
    assert df["iou"].notna().sum() > 0, "tracker produced zero valid IoU measurements"
