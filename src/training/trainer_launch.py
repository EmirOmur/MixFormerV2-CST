"""
Launches CST fine-tuning as a subprocess of the vendored (patched)
MixFormerV2 `lib/train/run_training.py` entrypoint — the same
subprocess-invocation approach the source notebook used, so the real,
unmodified upstream Trainer/epoch-loop/LR-scheduler machinery runs
byte-for-byte as upstream intended. This module's job is everything
*around* that: environment wiring, live stdout parsing into structured
JSON/CSV + MLflow metrics, best-checkpoint tracking, periodic
retention pruning, and the same "did training actually succeed"
invariant checks the source notebook used (crash-pattern scan,
backbone-freeze verification via regex over stdout, checkpoint-created
check).
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from . import checkpoint_manager

PHASE_RE = re.compile(r"\[(train|val):\s*(\d+)(?:,\s*(\d+)\s*/\s*(\d+))?\]")
METRIC_PAIR_RE = re.compile(r"([A-Za-z][A-Za-z0-9_/\-\. ]*?):\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")

CRASH_PATTERNS = [
    "Training crashed at epoch", "Traceback (most recent call last)",
    "TypeError:", "RuntimeError:", "KeyError:",
    "CUDA out of memory", "CUDA error:", "OutOfMemoryError", "Killed",
]

VERIFICATION_PATTERNS = {
    "parameter_tensors_total": r"Parameter tensors total\s*:\s*(\d+)",
    "parameter_tensors_trainable": r"Parameter tensors trainable\s*:\s*(\d+)",
    "parameter_tensors_frozen": r"Parameter tensors frozen\s*:\s*(\d+)",
    "total_parameters": r"Total parameters\s*:\s*(\d+)",
    "trainable_parameters": r"Trainable parameters\s*:\s*(\d+)",
    "frozen_parameters": r"Frozen parameters\s*:\s*(\d+)",
    "optimizer_trainable_tensors": r"Trainable tensors\s*:\s*(\d+)",
    "optimizer_tensors": r"Optimizer tensors\s*:\s*(\d+)",
    "optimizer_missing_tensors": r"Missing from optimizer\s*:\s*(\d+)",
    "optimizer_extra_tensors": r"Extra/non-trainable params\s*:\s*(\d+)",
    "optimizer_groups": r"Optimizer param groups\s*:\s*(\d+)",
}


def sanitize_metric_name(name: str) -> str:
    name = name.strip().replace(" ", "_").replace("/", "_")
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", name)


class TrainingMonitor:
    """Accumulates parsed metric rows and tracks the best val epoch by IoU."""

    def __init__(self):
        self.rows = []
        self.best_epoch = None
        self.best_val_iou = None
        self.last_epoch = 0

    def parse_line(self, line: str):
        pm = PHASE_RE.search(line)
        if not pm:
            return
        phase = pm.group(1)
        epoch = int(pm.group(2))
        iteration = int(pm.group(3) or 0)
        self.last_epoch = epoch

        row = {"phase": phase, "epoch": epoch, "iteration": iteration}
        for key, value in METRIC_PAIR_RE.findall(line):
            k = sanitize_metric_name(key)
            if k.lower() in {"train", "val"}:
                continue
            try:
                row[k] = float(value)
            except ValueError:
                continue
        self.rows.append(row)

        if phase == "val" and "IoU" in row:
            if self.best_val_iou is None or row["IoU"] > self.best_val_iou:
                self.best_val_iou = row["IoU"]
                self.best_epoch = epoch

    def as_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.rows)


def _retention_watcher(stop_event, ckpt_dir: Path, keep_last: int, keep_best: bool, monitor: TrainingMonitor,
                        interval_seconds=60):
    while not stop_event.wait(interval_seconds):
        try:
            checkpoint_manager.prune_checkpoints(ckpt_dir, keep_last, keep_best, monitor.best_epoch)
        except Exception as exc:
            print(f"[checkpoint-retention] warning: {exc!r}")


def build_train_env(base_env: dict, *, warmstart_checkpoint: Path, freeze_backbone: bool,
                     save_every_epoch: bool, amp_enabled: bool, grad_accum_steps: int,
                     generate_score_labels: bool, cst_data_root: Path) -> dict:
    env = dict(base_env)
    env["CST_DATASET_ROOT"] = str(cst_data_root)
    env["CST_WARMSTART_CHECKPOINT"] = str(warmstart_checkpoint)
    env["CST_FREEZE_BACKBONE"] = "1" if freeze_backbone else "0"
    env["CST_GENERATE_SCORE_LABELS"] = "1" if generate_score_labels else "0"
    env["CST_SAVE_EVERY_EPOCH"] = "1" if save_every_epoch else "0"
    env["CST_AMP_ENABLED"] = "1" if amp_enabled else "0"
    env["CST_GRAD_ACCUM_STEPS"] = str(grad_accum_steps)
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_training(mixformerv2_root: Path, config_name: str, save_dir: Path, env: dict,
                  log_path: Path, ckpt_dir: Path, keep_last: int, keep_best: bool):
    """
    Runs `python lib/train/run_training.py ...` as a subprocess, streams
    stdout to (a) this process's stdout, (b) log_path, (c) a live
    metrics parser, and (d) a background checkpoint-retention thread.
    Returns (returncode, elapsed_seconds, monitor).
    """
    cmd = [
        sys.executable, "lib/train/run_training.py",
        "--script", "mixformer2_vit_online",
        "--config", config_name,
        "--save_dir", str(save_dir),
        "--use_lmdb", "0",
        "--script_prv", "None",
        "--config_prv", "baseline",
        "--distill", "0",
        "--script_teacher", "None",
        "--config_teacher", "None",
        "--checkpoint_teacher_path", "None",
    ]

    monitor = TrainingMonitor()
    stop_event = threading.Event()
    watcher = threading.Thread(
        target=_retention_watcher,
        args=(stop_event, ckpt_dir, keep_last, keep_best, monitor),
        daemon=True,
    )
    watcher.start()

    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with open(log_path, "w", buffering=1, encoding="utf-8", errors="replace") as fout:
        proc = subprocess.Popen(
            cmd, cwd=str(mixformerv2_root), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="")
            fout.write(line)
            monitor.parse_line(line)
        rc = proc.wait()
    elapsed = time.perf_counter() - start

    stop_event.set()
    watcher.join(timeout=5)
    # Final prune pass in case the watcher missed the last interval.
    checkpoint_manager.prune_checkpoints(ckpt_dir, keep_last, keep_best, monitor.best_epoch)

    return rc, elapsed, monitor


def check_training_success(rc: int, stdout_text: str, checkpoint_created: bool) -> dict:
    """
    Mirrors the source notebook's 4-condition success gate: nonzero
    return code, crash-pattern substring match, zero checkpoints
    produced, or backbone-freeze verification failure all independently
    fail the run.
    """
    detected_crashes = [p for p in CRASH_PATTERNS if p in stdout_text]

    verification_values = {}
    for name, pattern in VERIFICATION_PATTERNS.items():
        m = re.search(pattern, stdout_text)
        verification_values[name] = int(m.group(1)) if m else -1

    v = verification_values
    backbone_freeze_ok = (
        v["parameter_tensors_total"] > 0 and v["parameter_tensors_trainable"] > 0
        and v["parameter_tensors_frozen"] > 0
        and (v["parameter_tensors_trainable"] + v["parameter_tensors_frozen"] == v["parameter_tensors_total"])
        and v["total_parameters"] > 0 and v["trainable_parameters"] > 0 and v["frozen_parameters"] > 0
        and (v["trainable_parameters"] + v["frozen_parameters"] == v["total_parameters"])
        and v["optimizer_trainable_tensors"] == v["parameter_tensors_trainable"]
        and v["optimizer_tensors"] == v["parameter_tensors_trainable"]
        and v["optimizer_missing_tensors"] == 0
        and v["optimizer_extra_tensors"] == 0
    )

    failure_reasons = []
    if rc != 0:
        failure_reasons.append(f"subprocess return code = {rc}")
    if detected_crashes:
        failure_reasons.append("crash/traceback pattern detected in training stdout: " + ", ".join(detected_crashes))
    if not checkpoint_created:
        failure_reasons.append("no training checkpoint created")
    if not backbone_freeze_ok:
        failure_reasons.append("backbone freeze / head trainability verification failed")

    return {
        "success": len(failure_reasons) == 0,
        "failure_reasons": failure_reasons,
        "backbone_freeze_ok": backbone_freeze_ok,
        "verification_values": verification_values,
    }


def write_structured_metrics(monitor: TrainingMonitor, out_csv: Path):
    df = monitor.as_dataframe()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
