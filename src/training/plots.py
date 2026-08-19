"""Training-curve plots parsed from the live/structured metrics CSV."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CANDIDATE_METRICS = ["Loss_total", "Loss_ciou", "Loss_l1", "Loss_scores", "IoU", "FPS", "LearningRate_group0"]


def save_training_plots(metrics_df, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    if metrics_df.empty:
        return paths

    for metric in CANDIDATE_METRICS:
        if metric not in metrics_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for phase, group in metrics_df.groupby("phase"):
            g = group.dropna(subset=[metric])
            if g.empty:
                continue
            per_epoch = g.groupby("epoch")[metric].mean()
            ax.plot(per_epoch.index, per_epoch.values, label=phase)
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.legend()
        p = out_dir / f"{metric}.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)

    return paths
