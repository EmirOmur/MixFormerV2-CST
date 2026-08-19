"""
Patch integrity tests: manifest well-formed, every listed patch file
exists and is a syntactically valid unified diff. Also (network
permitting) a real `git apply --check` dry-run against a fresh clone
of the pinned upstream commit — skipped gracefully if no network
access, since this suite must also pass in an offline CI sandbox.
"""
import shutil
import subprocess

import pytest
import yaml

from src.utils.paths import REPO_ROOT

PATCHES_DIR = REPO_ROOT / "patches"


@pytest.fixture(scope="module")
def manifest():
    with open(PATCHES_DIR / "manifest.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_manifest_has_required_patches(manifest):
    names = {p["file"] for p in manifest["patches"]}
    required = {
        "mixformer_forward_test.patch",
        "tracker_forward_test.patch",
        "legacy_checkpoint_compat.patch",
    }
    assert required.issubset(names)


def test_every_manifest_patch_file_exists(manifest):
    for entry in manifest["patches"]:
        p = PATCHES_DIR / entry["file"]
        assert p.exists(), f"Missing patch file: {entry['file']}"


def test_every_patch_is_a_unified_diff(manifest):
    for entry in manifest["patches"]:
        text = (PATCHES_DIR / entry["file"]).read_text(encoding="utf-8")
        assert text.startswith("diff --git"), f"{entry['file']} does not start with a unified diff header"
        assert "@@ " in text, f"{entry['file']} has no hunk header"


def test_upstream_commit_is_pinned(manifest):
    assert manifest.get("upstream_commit"), "manifest.yaml must pin an upstream commit"
    assert len(manifest["upstream_commit"]) == 40  # full git SHA


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_patches_apply_cleanly_against_pinned_commit(manifest, tmp_path):
    repo_url = "https://github.com/MCG-NJU/MixFormerV2.git"
    dest = tmp_path / "mfv2"
    try:
        subprocess.run(["git", "clone", "-q", repo_url, str(dest)], check=True, timeout=60, capture_output=True)
    except Exception:
        pytest.skip("No network access to clone upstream MixFormerV2 — skipping live patch-apply check.")

    subprocess.run(["git", "-C", str(dest), "checkout", "-q", manifest["upstream_commit"]], check=True)
    subprocess.run(["git", "-C", str(dest), "config", "core.autocrlf", "false"], check=True)

    for py_file in dest.rglob("*.py"):
        text = py_file.read_bytes().replace(b"\r\n", b"\n")
        py_file.write_bytes(text)

    for entry in manifest["patches"]:
        patch_path = PATCHES_DIR / entry["file"]
        result = subprocess.run(
            ["git", "-C", str(dest), "apply", str(patch_path.resolve())],
            capture_output=True, text=True,
        )
        assert result.returncode == 0, f"{entry['file']} failed to apply: {result.stderr}"
