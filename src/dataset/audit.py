"""
CST Anti-UAV dataset audit: split resolution, sequence/frame/annotation
counts, corrupt-image detection, invalid-bbox detection, missing-label
detection. Writes CSV + JSON summary + sample overlay PNGs.

Ported and extended from the source notebook's dataset-audit cells.
`exist=False` frames are handled explicitly throughout (never treated
as tracking failures — they are correct "target absent" ground truth).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def resolve_split_root(root, split: str) -> Path:
    root = Path(root)
    direct = root / split
    if direct.exists() and list(direct.glob("*/IR_label.json")):
        return direct

    candidates = []
    for label in root.rglob("IR_label.json"):
        parts_lower = [p.lower() for p in label.parts]
        if split.lower() in parts_lower:
            candidates.append(label.parent.parent)

    if not candidates:
        raise FileNotFoundError(f"CST split '{split}' not found under {root}")

    counts = {}
    for c in candidates:
        counts[str(c)] = counts.get(str(c), 0) + 1
    return Path(max(counts, key=counts.get))


def list_frame_paths(seq_dir: Path):
    seq_dir = Path(seq_dir)
    return sorted(
        list(seq_dir.glob("*.jpg")) + list(seq_dir.glob("*.jpeg")) + list(seq_dir.glob("*.png"))
    )


def load_label(seq_dir: Path):
    with open(seq_dir / "IR_label.json", "r") as f:
        d = json.load(f)
    gt = np.asarray(d["gt"], dtype=np.float32)
    if "exist" in d:
        exist = np.asarray(d["exist"]).reshape(-1).astype(bool)
    else:
        exist = (gt[:, 2] > 0) & (gt[:, 3] > 0)
    return gt, exist


def audit_sequence(seq_dir: Path, max_corrupt_check_frames=None):
    """
    Returns a per-sequence audit row. Corrupt-image detection reads
    every frame unless max_corrupt_check_frames caps it (useful for a
    fast pass over a very large split).
    """
    seq_dir = Path(seq_dir)
    row = {"sequence": seq_dir.name, "missing_label": False}

    label_path = seq_dir / "IR_label.json"
    if not label_path.exists():
        row.update({
            "missing_label": True, "frames": 0, "visible_frames": 0,
            "absent_frames": 0, "invalid_bbox_frames": 0, "corrupt_images": 0,
            "mean_bbox_w": np.nan, "mean_bbox_h": np.nan, "median_bbox_area": np.nan,
        })
        return row

    frames = list_frame_paths(seq_dir)
    try:
        gt, exist = load_label(seq_dir)
    except Exception as exc:
        row.update({
            "missing_label": True, "frames": len(frames), "visible_frames": 0,
            "absent_frames": 0, "invalid_bbox_frames": 0, "corrupt_images": 0,
            "mean_bbox_w": np.nan, "mean_bbox_h": np.nan, "median_bbox_area": np.nan,
            "error": repr(exc),
        })
        return row

    n = min(len(frames), len(gt), len(exist))
    gt, exist, frames = gt[:n], exist[:n], frames[:n]

    # Invalid bbox: marked visible (exist=True) but non-positive width/height.
    invalid_bbox = exist & ((gt[:, 2] <= 0) | (gt[:, 3] <= 0))

    vis = gt[exist & ~invalid_bbox]

    check_frames = frames if max_corrupt_check_frames is None else frames[:max_corrupt_check_frames]
    corrupt_images = 0
    for fp in check_frames:
        img = cv2.imread(str(fp))
        if img is None:
            corrupt_images += 1

    row.update({
        "frames": int(n),
        "visible_frames": int(exist.sum()),
        "absent_frames": int(n - exist.sum()),
        "invalid_bbox_frames": int(invalid_bbox.sum()),
        "corrupt_images": int(corrupt_images),
        "mean_bbox_w": float(vis[:, 2].mean()) if len(vis) else np.nan,
        "mean_bbox_h": float(vis[:, 3].mean()) if len(vis) else np.nan,
        "median_bbox_area": float(np.median(vis[:, 2] * vis[:, 3])) if len(vis) else np.nan,
    })
    return row


def audit_split(split_root: Path, max_corrupt_check_frames=None):
    split_root = Path(split_root)
    seq_dirs = sorted([p for p in split_root.iterdir() if p.is_dir()])

    rows = [audit_sequence(d, max_corrupt_check_frames) for d in seq_dirs]
    df = pd.DataFrame(rows)

    summary = {
        "sequences": int(len(df)),
        "sequences_missing_label": int(df["missing_label"].sum()) if len(df) else 0,
        "frames": int(df["frames"].sum()) if len(df) else 0,
        "visible_frames": int(df["visible_frames"].sum()) if len(df) else 0,
        "absent_frames": int(df["absent_frames"].sum()) if len(df) else 0,
        "invalid_bbox_frames": int(df["invalid_bbox_frames"].sum()) if len(df) else 0,
        "corrupt_images": int(df["corrupt_images"].sum()) if len(df) else 0,
        "mean_bbox_w": float(df["mean_bbox_w"].mean()) if len(df) else np.nan,
        "mean_bbox_h": float(df["mean_bbox_h"].mean()) if len(df) else np.nan,
        "median_sequence_bbox_area": float(df["median_bbox_area"].median()) if len(df) else np.nan,
    }
    return df, summary


def _draw_gt_sample(frame_path, bbox, exists, title_text):
    bgr = cv2.imread(str(frame_path))
    if bgr is None:
        return None
    out = bgr.copy()
    if exists:
        x, y, w, h = [float(v) for v in bbox]
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
        cv2.putText(out, "GT UAV", (int(x), max(20, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    else:
        cv2.putText(out, "GT ABSENT", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(out, title_text, (15, out.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
    return out


def export_split_samples(split_root: Path, split_name: str, out_dir: Path, max_sequences=4):
    split_root = Path(split_root)
    seq_dirs = sorted([
        p for p in split_root.iterdir()
        if p.is_dir() and (p / "IR_label.json").exists()
    ])
    if not seq_dirs:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, len(seq_dirs) - 1, min(max_sequences, len(seq_dirs))).astype(int)

    exported = []
    for seq_idx in idxs:
        seq_dir = seq_dirs[int(seq_idx)]
        frames = list_frame_paths(seq_dir)
        gt, exist = load_label(seq_dir)
        n = min(len(frames), len(gt), len(exist))
        frames, gt, exist = frames[:n], gt[:n], exist[:n]

        valid = np.where(exist & (gt[:, 2] > 0) & (gt[:, 3] > 0))[0]
        frame_id = int(valid[len(valid) // 2]) if len(valid) else 0

        overlay = _draw_gt_sample(
            frames[frame_id], gt[frame_id], bool(exist[frame_id]),
            f"{split_name} | {seq_dir.name} | frame={frame_id}"
        )
        if overlay is None:
            continue
        out_path = out_dir / f"{split_name}_{seq_dir.name}_frame_{frame_id:05d}.png"
        cv2.imwrite(str(out_path), overlay)
        exported.append(out_path)
    return exported


def run_full_audit(cst_data_root: Path, audit_dir: Path, max_corrupt_check_frames=None):
    """Audits train/val/test splits, writes CSV + JSON summary + sample PNGs."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = audit_dir / "sample_images"

    results = {}
    for split in ("train", "val", "test"):
        split_root = resolve_split_root(cst_data_root, split)
        df, summary = audit_split(split_root, max_corrupt_check_frames)
        df.to_csv(audit_dir / f"{split}_sequences.csv", index=False)
        export_split_samples(split_root, split, sample_dir, max_sequences=4)
        results[split] = {"root": str(split_root), "summary": summary}

    (audit_dir / "summary.json").write_text(json.dumps(results, indent=2))
    return results
