#!/usr/bin/env python3
"""
Apply (or verify) the deterministic, versioned source patches in
patches/ against the vendored MixFormerV2 tree.

Idempotent: re-running --apply on an already-patched tree is a no-op
for patches already applied (detected via `git apply --reverse --check`).

Usage:
    python3 scripts/apply_patches.py --root <path-to-vendored-repo> --apply --verify
    python3 scripts/apply_patches.py --root <path-to-vendored-repo> --verify
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = REPO_ROOT / "patches"


def load_manifest():
    manifest_path = PATCHES_DIR / "manifest.yaml"
    with open(manifest_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True, text=True,
    )


def is_applied(root, patch_path):
    result = git(root, "apply", "--reverse", "--check", str(patch_path))
    return result.returncode == 0


def can_apply(root, patch_path):
    result = git(root, "apply", "--check", str(patch_path))
    return result.returncode == 0, result.stderr


def apply_patch(root, patch_path):
    result = git(root, "apply", str(patch_path))
    return result.returncode == 0, result.stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Path to the vendored MixFormerV2 checkout")
    parser.add_argument("--apply", action="store_true", help="Apply patches that are not yet applied")
    parser.add_argument("--verify", action="store_true", help="Verify every patch is applied; exit nonzero if not")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        print(f"ERROR: --root does not exist: {root}", file=sys.stderr)
        sys.exit(2)
    if not (root / ".git").exists():
        print(f"ERROR: {root} is not a git checkout (patches are applied via `git apply`).", file=sys.stderr)
        sys.exit(2)

    manifest = load_manifest()
    patches = manifest["patches"]

    if not args.apply and not args.verify:
        args.verify = True  # default action

    print("=" * 72)
    print(f"Patch root: {root}")
    print(f"Pinned upstream commit: {manifest.get('upstream_commit')}")
    print("=" * 72)

    results = []
    for entry in patches:
        patch_path = PATCHES_DIR / entry["file"]
        if not patch_path.exists():
            print(f"MISSING PATCH FILE: {patch_path}")
            results.append((entry["file"], "missing"))
            continue

        already = is_applied(root, patch_path)

        if already:
            print(f"[already applied] {entry['file']}")
            results.append((entry["file"], "applied"))
            continue

        if args.apply:
            ok, stderr = can_apply(root, patch_path)
            if not ok:
                print(f"[CANNOT APPLY] {entry['file']}\n{stderr}")
                results.append((entry["file"], "failed"))
                continue
            ok, stderr = apply_patch(root, patch_path)
            if ok:
                print(f"[applied]        {entry['file']}")
                results.append((entry["file"], "applied"))
            else:
                print(f"[APPLY FAILED]   {entry['file']}\n{stderr}")
                results.append((entry["file"], "failed"))
        else:
            print(f"[NOT APPLIED]    {entry['file']}")
            results.append((entry["file"], "not_applied"))

    print("=" * 72)
    bad = [name for name, status in results if status not in ("applied",)]
    if bad:
        print(f"Patch status FAILED for: {', '.join(bad)}")
        sys.exit(1)

    print(f"All {len(results)} patches applied and verified.")
    sys.exit(0)


if __name__ == "__main__":
    main()
