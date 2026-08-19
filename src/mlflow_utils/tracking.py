"""
MLflow/DagsHub integration: run init, provenance logging (git, Docker
image, GPU/CUDA/PyTorch, configs), and the artifact directory structure
used throughout this pipeline:

    dataset_audit/
    training/
        metrics/  plots/  logs/
    checkpoints/
    posttrain_evaluation/
        checkpoint_selected/
        validation/  policy_sweep/ tables/ plots/ selected_frames/ videos/ metadata/
        test/        tables/ plots/ selected_frames/ videos/ metadata/
        final_train_val_test_manifest.json
        validation_vs_test_summary.csv

Local outputs under outputs/ are always the source of truth and are
never deleted after upload — if MLflow is unreachable, every stage
still completes and writes its artifacts locally; `make upload` can be
re-run at any time afterward to (re)push everything to MLflow.
"""
import os
import platform
from pathlib import Path

import torch

from ..utils.git_info import get_repo_git_info, get_vendored_mixformerv2_git_info


RUN_ID_FILE = "mlflow_run_id.txt"


def is_mlflow_configured() -> bool:
    return bool(os.environ.get("MLFLOW_TRACKING_URI") or (
        os.environ.get("DAGSHUB_USERNAME") and os.environ.get("DAGSHUB_REPO")
    ))


def pipeline_run(mlflow, state_dir: Path, run_name: str):
    """
    Every pipeline stage (train, val-sweep, val, test, evaluate, upload)
    logs into the SAME MLflow run, persisted across separate container
    invocations via outputs/state/mlflow_run_id.txt — mirrors the
    source notebook's single-run-per-experiment design without
    requiring a long-lived process (each `make <stage>` is a fresh
    `docker compose run --rm` container).

    Returns a context manager (mlflow.start_run(...)); the run_id is
    written to disk on first use and reused by every later call.
    """
    state_dir = Path(state_dir)
    run_id_path = state_dir / RUN_ID_FILE

    if run_id_path.exists():
        run_id = run_id_path.read_text().strip()
        try:
            return mlflow.start_run(run_id=run_id)
        except Exception:
            pass  # run_id stale/invalid (e.g. deleted run) — fall through and start a new one

    run = mlflow.start_run(run_name=run_name)
    state_dir.mkdir(parents=True, exist_ok=True)
    run_id_path.write_text(run.info.run_id)
    return run


def init_mlflow():
    import mlflow

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        dagshub_user = os.environ.get("DAGSHUB_USERNAME")
        dagshub_repo = os.environ.get("DAGSHUB_REPO")
        if dagshub_user and dagshub_repo:
            tracking_uri = f"https://dagshub.com/{dagshub_user}/{dagshub_repo}.mlflow"

    if not tracking_uri:
        raise RuntimeError(
            "No MLFLOW_TRACKING_URI and no DAGSHUB_USERNAME/DAGSHUB_REPO set. "
            "Fill these in .env (see .env.example)."
        )

    dagshub_token = os.environ.get("DAGSHUB_TOKEN")
    dagshub_user = os.environ.get("DAGSHUB_USERNAME")
    if dagshub_user and dagshub_token:
        os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_user
        os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "MixFormerV2_CST_Finetuning"))
    return mlflow


def log_provenance(mlflow, mixformerv2_root: Path):
    """Repo/Docker/GPU/CUDA/PyTorch provenance — always logged, run start."""
    repo_info = get_repo_git_info()
    vendored_info = get_vendored_mixformerv2_git_info(mixformerv2_root)

    params = {**repo_info, **vendored_info}
    params["python"] = platform.python_version()
    params["torch"] = torch.__version__
    params["cuda"] = str(torch.version.cuda)
    params["docker_image"] = os.environ.get("DOCKER_IMAGE_TAG", "unknown")

    if torch.cuda.is_available():
        params["gpu"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        params["gpu_memory_gb"] = round(props.total_memory / 1024 ** 3, 2)

    mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
    mlflow.set_tags({
        "task": "single_object_tracking",
        "model": "MixFormerV2-S",
        "dataset": "CST Anti-UAV",
        "training_type": "backbone_frozen_head_finetune",
    })


def safe_log_artifact(mlflow, local_path, artifact_path):
    """Never let an MLflow-down condition break the pipeline."""
    try:
        p = Path(local_path)
        if not p.exists():
            return False
        if p.is_dir():
            mlflow.log_artifacts(str(p), artifact_path=artifact_path)
        else:
            mlflow.log_artifact(str(p), artifact_path=artifact_path)
        return True
    except Exception as exc:
        print(f"[mlflow] WARNING: failed to log {local_path} -> {artifact_path}: {exc!r}")
        return False


def safe_log_metrics(mlflow, prefix, summary: dict, step=None):
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            try:
                fval = float(value)
            except (TypeError, ValueError):
                continue
            if fval == fval and abs(fval) != float("inf"):  # finite check without numpy dependency
                try:
                    mlflow.log_metric(f"{prefix}_{key}", fval, step=step)
                except Exception as exc:
                    print(f"[mlflow] WARNING: failed to log metric {prefix}_{key}: {exc!r}")
