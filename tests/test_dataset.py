"""
Lightweight tests for src/dataset/audit.py against a synthetic CST-like
directory structure (no real dataset required).
"""
import json

import cv2
import numpy as np
import pytest

from src.dataset.audit import audit_sequence, audit_split, resolve_split_root


def _make_sequence(seq_dir, n_frames=5, exist_pattern=None, corrupt_last=False, invalid_bbox_idx=None):
    seq_dir.mkdir(parents=True, exist_ok=True)
    gt = []
    exist = []
    for i in range(n_frames):
        img = np.full((32, 32, 3), 127, dtype=np.uint8)
        cv2.imwrite(str(seq_dir / f"{i:04d}.jpg"), img)
        gt.append([1.0, 1.0, 10.0, 10.0])
        is_visible = True if exist_pattern is None else exist_pattern[i]
        exist.append(bool(is_visible))

    if invalid_bbox_idx is not None:
        gt[invalid_bbox_idx] = [1.0, 1.0, 0.0, 0.0]  # zero-size, but still "exist"

    if corrupt_last:
        # Write an empty/corrupt file over the last frame.
        (seq_dir / f"{n_frames - 1:04d}.jpg").write_bytes(b"not an image")

    label = {"gt": gt, "exist": [int(e) for e in exist]}
    (seq_dir / "IR_label.json").write_text(json.dumps(label))


def test_resolve_split_root_direct(tmp_path):
    split_root = tmp_path / "val"
    _make_sequence(split_root / "seq1")
    resolved = resolve_split_root(tmp_path, "val")
    assert resolved == split_root


def test_resolve_split_root_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_split_root(tmp_path, "val")


def test_audit_sequence_basic_counts(tmp_path):
    seq_dir = tmp_path / "seq1"
    _make_sequence(seq_dir, n_frames=5, exist_pattern=[True, True, False, True, True])
    row = audit_sequence(seq_dir)
    assert row["frames"] == 5
    assert row["visible_frames"] == 4
    assert row["absent_frames"] == 1
    assert row["missing_label"] is False
    assert row["corrupt_images"] == 0


def test_audit_sequence_missing_label(tmp_path):
    seq_dir = tmp_path / "seq_no_label"
    seq_dir.mkdir()
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    cv2.imwrite(str(seq_dir / "0000.jpg"), img)
    row = audit_sequence(seq_dir)
    assert row["missing_label"] is True


def test_audit_sequence_detects_invalid_bbox(tmp_path):
    seq_dir = tmp_path / "seq_bad_bbox"
    _make_sequence(seq_dir, n_frames=4, invalid_bbox_idx=2)
    row = audit_sequence(seq_dir)
    assert row["invalid_bbox_frames"] == 1


def test_audit_sequence_detects_corrupt_image(tmp_path):
    seq_dir = tmp_path / "seq_corrupt"
    _make_sequence(seq_dir, n_frames=3, corrupt_last=True)
    row = audit_sequence(seq_dir)
    assert row["corrupt_images"] == 1


def test_audit_split_aggregates(tmp_path):
    split_root = tmp_path / "train"
    _make_sequence(split_root / "seq1", n_frames=3)
    _make_sequence(split_root / "seq2", n_frames=4, exist_pattern=[True, False, False, True])
    df, summary = audit_split(split_root)
    assert summary["sequences"] == 2
    assert summary["frames"] == 7
    assert summary["absent_frames"] == 2
