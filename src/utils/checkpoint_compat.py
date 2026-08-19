"""
PyTorch >=2.6 flipped torch.load's `weights_only` default to True.
Our checkpoints (and the official upstream MixFormerV2 checkpoint)
embed a pickled Python settings object alongside tensors, so they
require `weights_only=False` to load at all.

SECURITY: `weights_only=False` deserializes arbitrary pickled Python
objects and can execute code embedded in a malicious checkpoint file.
Only ever use this on checkpoints you trust: the official upstream
release, or a checkpoint this pipeline produced itself. Never point it
at a checkpoint downloaded from an untrusted source.
"""
import os

import torch


def set_torch_force_no_weights_only_load():
    """
    Sets the (real, PyTorch-native) TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    environment variable, which makes every torch.load() call in the
    process default to weights_only=False unless it explicitly
    overrides the argument itself. This is a process-wide fallback;
    the training subprocess and select_checkpoint.py additionally pass
    weights_only=False explicitly at every checkpoint-load call site
    (see patches/legacy_checkpoint_compat.patch) rather than relying on
    this alone.
    """
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def load_trusted_checkpoint(path, map_location="cpu"):
    """
    Load a checkpoint file this pipeline trusts (official upstream
    release, or one this pipeline produced). See module docstring for
    the security rationale — do not call this on an untrusted file.
    """
    return torch.load(str(path), map_location=map_location, weights_only=False)
