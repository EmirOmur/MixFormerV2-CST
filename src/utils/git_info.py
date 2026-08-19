"""
Repository provenance: git commit SHA, branch, dirty/clean state, and
remote URL — logged to MLflow so every run is traceable back to the
exact source that produced it (user requirement: log repo version to
MLflow, not just to local files).
"""
import subprocess
from pathlib import Path

from .paths import REPO_ROOT


def _run(args, cwd):
    try:
        result = subprocess.run(
            args, cwd=str(cwd), capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()
    except Exception:
        return None


def get_repo_git_info(repo_root: Path = REPO_ROOT) -> dict:
    """Provenance of THIS repository (not the vendored MixFormerV2 tree)."""
    if not (repo_root / ".git").exists():
        return {
            "git_commit": "unknown", "git_branch": "unknown",
            "git_dirty": "unknown", "git_remote": "unknown",
        }

    commit = _run(["git", "rev-parse", "HEAD"], repo_root) or "unknown"
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo_root) or "unknown"
    remote = _run(["git", "remote", "get-url", "origin"], repo_root) or "unknown"
    status = _run(["git", "status", "--porcelain"], repo_root)
    dirty = "true" if status else "false" if status == "" else "unknown"

    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "git_remote": remote,
    }


def get_vendored_mixformerv2_git_info(mixformerv2_root: Path) -> dict:
    """Provenance of the vendored/patched upstream MixFormerV2 checkout."""
    if not (mixformerv2_root / ".git").exists():
        return {"mixformerv2_commit": "unknown", "mixformerv2_dirty": "unknown"}

    commit = _run(["git", "rev-parse", "HEAD"], mixformerv2_root) or "unknown"
    status = _run(["git", "status", "--porcelain"], mixformerv2_root)
    dirty = "true" if status else "false" if status == "" else "unknown"

    return {
        "mixformerv2_commit": commit,
        "mixformerv2_dirty": dirty,  # expected "true": patches are applied, uncommitted, on purpose
    }
