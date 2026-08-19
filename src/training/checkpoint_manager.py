"""
Checkpoint location, retention pruning (keep_last/keep_best), and
best-checkpoint selection by trainer validation IoU.

Checkpoint layout (fixed by upstream lib/train/run_training.py +
lib/train/trainers/base_trainer.py, NOT configurable):
    {training_dir}/checkpoints/train/mixformer2_vit_online/{config_name}/MixFormer_ep{epoch:04d}.pth.tar
"""
import re
import shutil
from pathlib import Path
from typing import List, Optional

CHECKPOINT_FILENAME_RE = re.compile(r"MixFormer_ep(\d{4})\.pth\.tar$")


def checkpoint_dir(training_dir: Path, config_name: str) -> Path:
    return Path(training_dir) / "checkpoints" / "train" / "mixformer2_vit_online" / config_name


def list_checkpoints(ckpt_dir: Path) -> List[Path]:
    if not Path(ckpt_dir).exists():
        return []
    files = sorted(Path(ckpt_dir).glob("MixFormer_ep*.pth.tar"))
    return sorted(files, key=lambda p: _epoch_of(p) or -1)


def _epoch_of(path: Path) -> Optional[int]:
    m = CHECKPOINT_FILENAME_RE.search(path.name)
    return int(m.group(1)) if m else None


def latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    files = list_checkpoints(ckpt_dir)
    return files[-1] if files else None


def checkpoint_for_epoch(ckpt_dir: Path, epoch: int) -> Optional[Path]:
    for p in list_checkpoints(ckpt_dir):
        if _epoch_of(p) == epoch:
            return p
    return None


def prune_checkpoints(ckpt_dir: Path, keep_last: int, keep_best: bool, best_epoch: Optional[int] = None):
    """
    Deletes epoch checkpoints beyond the retention policy. Always keeps
    the `keep_last` most recent epochs, plus the best-validation-IoU
    epoch's checkpoint if keep_best and best_epoch are set. Never
    raises on missing files (another process may have already pruned).
    """
    files = list_checkpoints(ckpt_dir)
    if len(files) <= keep_last:
        return []

    keep_epochs = {_epoch_of(p) for p in files[-keep_last:]} if keep_last > 0 else set()
    if keep_best and best_epoch is not None:
        keep_epochs.add(best_epoch)

    removed = []
    for p in files:
        epoch = _epoch_of(p)
        if epoch in keep_epochs:
            continue
        try:
            p.unlink()
            removed.append(p)
        except FileNotFoundError:
            pass
    return removed


def copy_selected_checkpoint(src: Path, dest_dir: Path, dest_name="selected_checkpoint.pth.tar") -> Path:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / dest_name
    shutil.copy2(src, dest)
    return dest
