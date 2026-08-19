"""
Shared full-split evaluation procedure used by both `make val` (full
validation, selected policy) and `make test` (final test, selected
policy, exactly once). No sample/sequence cap in either case — only
the val-sweep uses a subsample.
"""
from pathlib import Path

from .runner import evaluate_cst_policy, get_split_seq_dirs, save_split_tables_and_manifest
from ..visualization.overlays import export_selected_pngs
from ..visualization.plots import save_split_plots
from ..visualization.video import export_tracking_videos


def run_full_split_evaluation(mixformerv2_root, config_name, checkpoint_path, policy,
                               split_root: Path, split_name: str, out_dir: Path,
                               num_videos: int, video_fps: int, ffmpeg_reencode: bool):
    out_dir = Path(out_dir)
    seq_dirs = get_split_seq_dirs(split_root)
    if not seq_dirs:
        raise RuntimeError(f"No sequences found for split '{split_name}' under {split_root}")

    per_seq_csv_dir = out_dir / "per_sequence_frames"

    frame_df, sequence_df, summary, failed_df = evaluate_cst_policy(
        mixformerv2_root, config_name, checkpoint_path, policy, seq_dirs,
        max_frames_per_seq=None, save_per_sequence_dir=per_seq_csv_dir,
        desc=f"FULL {split_name.upper()}",
    )

    manifest_path = save_split_tables_and_manifest(
        frame_df, sequence_df, summary, failed_df, split_name, out_dir, checkpoint_path, policy,
    )
    plot_paths = save_split_plots(frame_df, sequence_df, split_name, out_dir)
    png_paths = export_selected_pngs(frame_df, sequence_df, split_name, out_dir)
    video_paths = export_tracking_videos(
        frame_df, sequence_df, split_name, out_dir, num_videos, fps=video_fps, ffmpeg_reencode=ffmpeg_reencode,
    )

    return {
        "frame_df": frame_df, "sequence_df": sequence_df, "summary": summary, "failed_df": failed_df,
        "manifest_path": manifest_path, "plot_paths": plot_paths,
        "png_paths": png_paths, "video_paths": video_paths,
    }
