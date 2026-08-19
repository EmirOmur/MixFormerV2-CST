"""
Lightweight tests for src/training/checkpoint_manager.py — retention
pruning logic, using empty placeholder files (no real torch checkpoint
content needed for path/naming logic).
"""
from src.training import checkpoint_manager as cm


def _touch_checkpoint(ckpt_dir, epoch):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p = ckpt_dir / f"MixFormer_ep{epoch:04d}.pth.tar"
    p.write_bytes(b"fake")
    return p


def test_list_checkpoints_sorted_by_epoch(tmp_path):
    d = tmp_path / "ckpts"
    _touch_checkpoint(d, 3)
    _touch_checkpoint(d, 1)
    _touch_checkpoint(d, 2)
    files = cm.list_checkpoints(d)
    epochs = [cm._epoch_of(p) for p in files]
    assert epochs == [1, 2, 3]


def test_list_checkpoints_empty_dir(tmp_path):
    assert cm.list_checkpoints(tmp_path / "does_not_exist") == []


def test_latest_checkpoint(tmp_path):
    d = tmp_path / "ckpts"
    _touch_checkpoint(d, 1)
    _touch_checkpoint(d, 5)
    latest = cm.latest_checkpoint(d)
    assert cm._epoch_of(latest) == 5


def test_checkpoint_for_epoch(tmp_path):
    d = tmp_path / "ckpts"
    _touch_checkpoint(d, 7)
    found = cm.checkpoint_for_epoch(d, 7)
    assert found is not None
    assert cm.checkpoint_for_epoch(d, 99) is None


def test_prune_keeps_last_n(tmp_path):
    d = tmp_path / "ckpts"
    for e in range(1, 11):
        _touch_checkpoint(d, e)
    cm.prune_checkpoints(d, keep_last=3, keep_best=False)
    remaining = [cm._epoch_of(p) for p in cm.list_checkpoints(d)]
    assert remaining == [8, 9, 10]


def test_prune_keeps_best_even_if_old(tmp_path):
    d = tmp_path / "ckpts"
    for e in range(1, 11):
        _touch_checkpoint(d, e)
    cm.prune_checkpoints(d, keep_last=3, keep_best=True, best_epoch=2)
    remaining = sorted(cm._epoch_of(p) for p in cm.list_checkpoints(d))
    assert remaining == [2, 8, 9, 10]


def test_prune_noop_when_under_limit(tmp_path):
    d = tmp_path / "ckpts"
    for e in range(1, 4):
        _touch_checkpoint(d, e)
    removed = cm.prune_checkpoints(d, keep_last=5, keep_best=False)
    assert removed == []
    assert len(cm.list_checkpoints(d)) == 3


def test_copy_selected_checkpoint(tmp_path):
    d = tmp_path / "ckpts"
    src = _touch_checkpoint(d, 4)
    dest_dir = tmp_path / "selected"
    dest = cm.copy_selected_checkpoint(src, dest_dir)
    assert dest.exists()
    assert dest.read_bytes() == b"fake"
