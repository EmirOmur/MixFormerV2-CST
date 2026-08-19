"""Loads configs/*.yaml with environment-variable overrides applied."""
import os
from pathlib import Path

import yaml

from .paths import CONFIGS_DIR


def _load(name: str) -> dict:
    with open(CONFIGS_DIR / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_train_config() -> dict:
    cfg = _load("train.yaml")

    env_batch_size = os.environ.get("BATCH_SIZE", "").strip()
    if env_batch_size:
        cfg["training"]["batch_size"] = int(env_batch_size)

    env_workers = os.environ.get("NUM_WORKERS", "").strip()
    if env_workers:
        cfg["dataloader"]["workers"] = int(env_workers)

    env_accum = os.environ.get("GRADIENT_ACCUMULATION_STEPS", "").strip()
    if env_accum:
        cfg["gradient_accumulation_steps"] = int(env_accum)

    return cfg


def load_eval_config() -> dict:
    return _load("eval.yaml")


def load_policy_config() -> dict:
    return _load("cst_policy.yaml")
