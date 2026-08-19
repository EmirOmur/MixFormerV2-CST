"""Static metric-curve plots for a validation/test split."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_split_plots(frame_df, sequence_df, split_name: str, out_dir: Path):
    out_dir = Path(out_dir) / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    valid = frame_df[frame_df["gt_exist"] & frame_df["iou"].notna()]
    if valid.empty:
        return paths

    iou = valid["iou"].to_numpy(float)
    ce = valid["center_error_px"].to_numpy(float)
    nce = valid["norm_center_error"].to_numpy(float)

    def save(fig, name):
        p = out_dir / name
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

    # Success curve
    thresholds = np.linspace(0.0, 1.0, 101)
    rates = np.array([(iou >= t).mean() for t in thresholds])
    auc = np.trapezoid(rates, thresholds)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(thresholds, rates, label=f"AUC={auc:.4f}")
    ax.set_xlabel("IoU threshold"); ax.set_ylabel("Success rate")
    ax.set_title(f"{split_name} success plot"); ax.legend()
    save(fig, "success_curve.png")

    # Precision curve
    px_thresholds = np.arange(0, 51)
    prec = np.array([(ce <= t).mean() for t in px_thresholds])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(px_thresholds, prec, label=f"P@20={(ce <= 20).mean():.4f}")
    ax.axvline(20, linestyle="--", color="gray")
    ax.set_xlabel("Center error threshold (px)"); ax.set_ylabel("Precision")
    ax.set_title(f"{split_name} precision plot"); ax.legend()
    save(fig, "precision_curve.png")

    # Normalized precision curve
    n_thresholds = np.linspace(0, 0.5, 101)
    nprec = np.array([(nce <= t).mean() for t in n_thresholds])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(n_thresholds, nprec, label=f"NP@.20={(nce <= 0.20).mean():.4f}")
    ax.axvline(0.20, linestyle="--", color="gray")
    ax.set_xlabel("Normalized center error threshold"); ax.set_ylabel("Precision")
    ax.set_title(f"{split_name} normalized precision plot"); ax.legend()
    save(fig, "normalized_precision.png")

    # IoU histogram
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(iou, bins=50, range=(0, 1))
    ax.axvline(0.5, linestyle="--", color="orange")
    ax.axvline(0.75, linestyle="--", color="red")
    ax.set_xlabel("IoU"); ax.set_ylabel("Frame count")
    ax.set_title(f"{split_name} IoU histogram")
    save(fig, "iou_histogram.png")

    # Residual histograms
    for col in ["residual_cx_px", "residual_cy_px", "residual_w_px", "residual_h_px"]:
        vals = valid[col].to_numpy(float)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.hist(vals, bins=60)
        ax.axvline(0, linestyle="--", color="gray")
        ax.set_title(f"{split_name} {col} (mean={vals.mean():.2f}, std={vals.std():.2f})")
        save(fig, f"{col}.png")

    # Per-sequence AUC bar chart
    ranked = sequence_df.dropna(subset=["success_auc"]).sort_values("success_auc")
    if not ranked.empty:
        fig_h = max(6, 0.28 * len(ranked))
        fig, ax = plt.subplots(figsize=(7, fig_h))
        ax.barh(ranked["sequence"], ranked["success_auc"])
        ax.set_xlabel("Success AUC"); ax.set_title(f"{split_name} per-sequence AUC")
        save(fig, "per_sequence_auc.png")

    # Latency histogram (full frame_df, including init-frame timing)
    lat = frame_df["inference_ms"].dropna().to_numpy(float)
    if len(lat):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.hist(lat, bins=50)
        ax.axvline(lat.mean(), linestyle="--", color="red", label=f"mean={lat.mean():.2f} ms")
        ax.set_xlabel("Inference latency (ms)"); ax.set_ylabel("Frame count")
        ax.set_title(f"{split_name} latency"); ax.legend()
        save(fig, "latency.png")

    return paths
