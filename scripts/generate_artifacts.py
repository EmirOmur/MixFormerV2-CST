#!/usr/bin/env python3
"""
make evaluate — final consolidation: the train/val/test manifest and
the validation-vs-test comparison table. (Per-split CSVs, plots,
selected-frame PNGs, and tracking videos are already produced by
`make val` / `make test` themselves — this stage just ties everything
together into the top-level summary artifacts.)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.utils.paths import get_paths, ensure_output_dirs
from src.utils.state import guard_stage, mark_done, read_done
from src.mlflow_utils.tracking import is_mlflow_configured, init_mlflow, log_provenance, safe_log_artifact, pipeline_run
from src.training.config_gen import CST_CONFIG_NAME

STAGE = "artifacts"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    paths = get_paths()
    ensure_output_dirs(paths)

    if guard_stage(paths, STAGE, args.force):
        return

    train_meta = read_done(paths, "train")
    checkpoint_meta = read_done(paths, "checkpoint_selected")
    sweep_meta = read_done(paths, "val_sweep")
    val_meta = read_done(paths, "validation")
    test_meta = read_done(paths, "test")

    missing = [name for name, meta in [
        ("train", train_meta), ("checkpoint_selected", checkpoint_meta),
        ("val_sweep", sweep_meta), ("validation", val_meta), ("test", test_meta),
    ] if meta is None]
    if missing:
        print("Missing prior stage(s): " + ", ".join(missing) + " — run the full pipeline up to `make test` first.",
              file=sys.stderr)
        sys.exit(1)

    val_summary = val_meta["summary"]["summary"]
    test_summary = test_meta["summary"]["summary"]

    manifest = {
        "model": "MixFormerV2-S",
        "dataset": "CST Anti-UAV",
        "training": train_meta["summary"],
        "checkpoint": checkpoint_meta["summary"],
        "cst_policy": sweep_meta["summary"]["best_policy"],
        "validation_tracking": val_summary,
        "test_tracking": test_summary,
    }

    manifest_path = paths.artifacts_dir / "final_train_val_test_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))

    comparison_rows = []
    for split_name, summary in [("validation", val_summary), ("test", test_summary)]:
        row = {"split": split_name}
        row.update({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        comparison_rows.append(row)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_csv = paths.artifacts_dir / "validation_vs_test_summary.csv"
    comparison_df.to_csv(comparison_csv, index=False)

    print(f"Final manifest: {manifest_path}")
    print(f"Validation vs test summary: {comparison_csv}")
    print(comparison_df.to_string(index=False))

    if is_mlflow_configured():
        try:
            mlflow = init_mlflow()
            with pipeline_run(mlflow, paths.state_dir, run_name=f"cst_finetune_{CST_CONFIG_NAME}"):
                log_provenance(mlflow, paths.mixformerv2_root)
                safe_log_artifact(mlflow, manifest_path, "posttrain_evaluation")
                safe_log_artifact(mlflow, comparison_csv, "posttrain_evaluation")
        except Exception as exc:
            print(f"[mlflow] WARNING: artifact MLflow logging failed (local outputs are unaffected): {exc!r}")

    mark_done(paths, STAGE, {"manifest_path": str(manifest_path), "comparison_csv": str(comparison_csv)})


if __name__ == "__main__":
    main()
