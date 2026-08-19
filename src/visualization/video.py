"""
Tracking video generation. OpenCV VideoWriter (mp4v) + optional ffmpeg
re-encode to H.264 for broad playback compatibility.

Improvement over the source notebook: `export_tracking_videos` there
had NO try/except around the per-sequence video call, so one bad frame
could abort the entire split's video export (and, transitively, lose
already-computed numeric results in the same cell). Here every video
is isolated — a failure is logged and skipped, never propagates.
"""
import shutil
import subprocess
from pathlib import Path

from .overlays import draw_tracking_overlay

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def create_tracking_video(frame_df, seq_name: str, split_name: str, out_path: Path, fps=20):
    sdf = frame_df[frame_df["sequence"] == seq_name].sort_values("frame_idx").copy()
    if sdf.empty:
        return None

    first = cv2.imread(sdf.iloc[0]["frame_path"])
    if first is None:
        return None
    h, w = first.shape[:2]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        return None
    try:
        for _, row in sdf.iterrows():
            bgr = cv2.imread(row["frame_path"])
            if bgr is None:
                continue
            overlay = draw_tracking_overlay(bgr, row, split_name)
            writer.write(overlay)
    finally:
        writer.release()

    return out_path


def reencode_with_ffmpeg(path: Path) -> bool:
    """
    Re-encodes in place (libx264/yuv420p) for broad playability. No-op
    (returns False) if ffmpeg isn't on PATH or the re-encode fails —
    the original mp4v file is left untouched either way.
    """
    if shutil.which("ffmpeg") is None:
        return False

    path = Path(path)
    tmp_out = path.with_suffix(".reencoded.mp4")
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(path),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(tmp_out),
            ],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0 or not tmp_out.exists():
            print(f"[video] ffmpeg re-encode failed for {path.name}: {result.stderr[-500:]}")
            tmp_out.unlink(missing_ok=True)
            return False
        tmp_out.replace(path)
        return True
    except Exception as exc:
        print(f"[video] ffmpeg re-encode error for {path.name}: {exc!r}")
        tmp_out.unlink(missing_ok=True)
        return False


def export_tracking_videos(frame_df, sequence_df, split_name: str, out_dir: Path, num_videos: int,
                            fps=20, ffmpeg_reencode=True):
    """
    Selects up to num_videos sequences split ~half worst / half best
    success_auc, renders each to MP4. A single sequence's video
    failure is caught and skipped — it never aborts the rest of the
    split's evaluation or artifact generation.
    """
    video_dir = Path(out_dir) / "videos"
    ranked = sequence_df.dropna(subset=["success_auc"]).sort_values("success_auc")
    if ranked.empty:
        return []

    k = min(int(num_videos), len(ranked))
    low_k = (k + 1) // 2
    high_k = k - low_k
    names = ranked.head(low_k)["sequence"].tolist()
    if high_k:
        names += ranked.tail(high_k)["sequence"].tolist()
    names = list(dict.fromkeys(names))

    paths = []
    for seq_name in names:
        p = video_dir / f"{seq_name}_tracking.mp4"
        try:
            result = create_tracking_video(frame_df, seq_name, split_name, p, fps=fps)
            if result is None:
                print(f"[video] skipped (empty/unopenable writer): {seq_name}")
                continue
            if ffmpeg_reencode:
                reencode_with_ffmpeg(result)
            paths.append(result)
        except Exception as exc:
            print(f"[video] FAILED for sequence {seq_name}: {exc!r}")
            continue
    return paths
