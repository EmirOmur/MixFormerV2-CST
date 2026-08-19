"""
Pipeline state tracking under outputs/state/.

Each expensive pipeline stage writes a `<stage>.done` marker (JSON, with
a timestamp and a short summary) on success. `make pipeline` re-runs
skip any stage whose marker already exists, unless FORCE=1. This is
what makes `make pipeline` safely re-runnable after a crash without
redoing already-completed expensive work.
"""
import json
import time
from pathlib import Path
from typing import Optional

from .paths import Paths


def marker_path(paths: Paths, stage: str) -> Path:
    return paths.state_dir / f"{stage}.done"


def is_done(paths: Paths, stage: str) -> bool:
    return marker_path(paths, stage).exists()


def mark_done(paths: Paths, stage: str, summary: Optional[dict] = None):
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if summary:
        payload["summary"] = summary
    marker_path(paths, stage).write_text(json.dumps(payload, indent=2))


def clear_done(paths: Paths, stage: str):
    p = marker_path(paths, stage)
    if p.exists():
        p.unlink()


def read_done(paths: Paths, stage: str) -> Optional[dict]:
    p = marker_path(paths, stage)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def guard_stage(paths: Paths, stage: str, force: bool) -> bool:
    """
    Returns True if the caller should SKIP this stage (already done and
    not forced). Clears the marker first when force=True, so a
    subsequent mark_done() call reflects the fresh run.
    """
    if force:
        clear_done(paths, stage)
        return False
    if is_done(paths, stage):
        print(f"[state] '{stage}' already completed — skipping (use FORCE=1 to rerun).")
        return True
    return False
