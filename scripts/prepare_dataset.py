#!/usr/bin/env python3
"""
make prepare-data — audits the CST Anti-UAV dataset mount: split
resolution, sequence/frame/annotation counts, corrupt images, invalid
bboxes, missing labels. Writes CSV + JSON summary + sample PNGs to
outputs/artifacts/dataset_audit/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import guard_stage, mark_done
from src.dataset.audit import run_full_audit

STAGE = "prepare_data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")  # accepted, no-op here
    parser.add_argument("--batch-size", type=int, default=None)  # accepted, no-op here
    parser.add_argument("--max-corrupt-check-frames", type=int, default=None,
                         help="Cap frames checked per sequence for corrupt-image detection (default: check all).")
    args = parser.parse_args()

    paths = get_paths()
    ensure_output_dirs(paths)

    if guard_stage(paths, STAGE, args.force):
        return

    audit_dir = paths.artifacts_dir / "dataset_audit"
    print(f"Auditing CST Anti-UAV dataset at {paths.cst_data_root} ...")
    results = run_full_audit(paths.cst_data_root, audit_dir, args.max_corrupt_check_frames)

    total_missing_labels = 0
    total_invalid_bbox = 0
    total_corrupt = 0
    for split, info in results.items():
        s = info["summary"]
        print(f"\n{split}: {s['sequences']} sequences, {s['frames']} frames, "
              f"{s['visible_frames']} visible, {s['absent_frames']} absent")
        print(f"  missing_label={s['sequences_missing_label']}, "
              f"invalid_bbox_frames={s['invalid_bbox_frames']}, corrupt_images={s['corrupt_images']}")
        total_missing_labels += s["sequences_missing_label"]
        total_invalid_bbox += s["invalid_bbox_frames"]
        total_corrupt += s["corrupt_images"]

    print(f"\nAudit written to {audit_dir}")

    if total_missing_labels or total_invalid_bbox or total_corrupt:
        print(f"\nWARNING: found {total_missing_labels} sequences with missing labels, "
              f"{total_invalid_bbox} invalid-bbox frames, {total_corrupt} corrupt images. "
              f"See {audit_dir}/summary.json for details.")

    mark_done(paths, STAGE, {
        "audit_dir": str(audit_dir),
        "missing_labels": total_missing_labels,
        "invalid_bbox_frames": total_invalid_bbox,
        "corrupt_images": total_corrupt,
    })


if __name__ == "__main__":
    main()
