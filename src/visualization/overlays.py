"""
Frame overlay drawing + selected-PNG export (first_eval/mid_eval/
worst_iou/best_iou per sequence). Colors: GT=green, prediction=red
(OpenCV BGR tuples), matching the source notebook exactly.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

GT_COLOR_BGR = (0, 255, 0)
PRED_COLOR_BGR = (0, 0, 255)
CAPTION_COLOR_BGR = (255, 255, 255)


def draw_tracking_overlay(bgr, row, split_name=""):
    out = bgr.copy()
    if bool(row["gt_exist"]):
        gx, gy, gw, gh = float(row["gt_x"]), float(row["gt_y"]), float(row["gt_w"]), float(row["gt_h"])
        cv2.rectangle(out, (int(gx), int(gy)), (int(gx + gw), int(gy + gh)), GT_COLOR_BGR, 2)
        cv2.putText(out, "GT", (int(gx), max(18, int(gy) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GT_COLOR_BGR, 2)

    pred = np.array([row["pred_x"], row["pred_y"], row["pred_w"], row["pred_h"]], dtype=float)
    if np.all(np.isfinite(pred)):
        x, y, w, h = pred
        cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), PRED_COLOR_BGR, 2)
        cv2.putText(out, "PRED", (int(x), max(18, int(y) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, PRED_COLOR_BGR, 2)

    iou_txt = "N/A" if pd.isna(row["iou"]) else f"{row['iou']:.3f}"
    score_txt = "N/A" if pd.isna(row["tracker_score"]) else f"{row['tracker_score']:.3f}"
    cv2.putText(
        out,
        f"{split_name} | {row['sequence']} | frame={int(row['frame_idx'])} | IoU={iou_txt} | score={score_txt}",
        (15, out.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, CAPTION_COLOR_BGR, 2,
    )
    return out


def export_selected_pngs(frame_df: pd.DataFrame, sequence_df: pd.DataFrame, split_name: str, out_dir: Path):
    """
    Per sequence: first_eval, mid_eval, worst_iou, best_iou frames,
    each an overlay PNG. "eval" frames = gt_exist & finite iou.
    """
    root = Path(out_dir) / "selected_frames"
    paths = []
    for seq_name in tqdm(sequence_df["sequence"].tolist(), desc=f"{split_name} selected PNG"):
        sdf = frame_df[frame_df["sequence"] == seq_name].sort_values("frame_idx").copy()
        eval_df = sdf[sdf["gt_exist"] & sdf["iou"].notna()].copy()
        if eval_df.empty:
            continue

        selected = {
            "first_eval": eval_df.iloc[0],
            "mid_eval": eval_df.iloc[len(eval_df) // 2],
            "worst_iou": eval_df.sort_values("iou").iloc[0],
            "best_iou": eval_df.sort_values("iou", ascending=False).iloc[0],
        }

        seq_out = root / seq_name
        seq_out.mkdir(parents=True, exist_ok=True)
        used = set()
        for tag, row in selected.items():
            fid = int(row["frame_idx"])
            if fid in used:
                continue
            used.add(fid)
            bgr = cv2.imread(row["frame_path"])
            if bgr is None:
                continue
            overlay = draw_tracking_overlay(bgr, row, split_name)
            p = seq_out / f"{seq_name}_{tag}_frame_{fid:05d}.png"
            cv2.imwrite(str(p), overlay)
            paths.append(p)
    return paths
