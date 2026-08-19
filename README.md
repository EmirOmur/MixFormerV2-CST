# mixformerv2-cst

MixFormerV2-S fine-tuning, CST-specific tracking policy tuning, validation,
and final test for the **CST Anti-UAV** dataset — packaged as a
GitHub-first, Docker-based, Makefile-driven pipeline for a fresh Linux
NVIDIA GPU workstation. No Colab, no Google Drive, no notebook required
at runtime.

```
git clone <this repo>
    -> configure .env
    -> make build
    -> make verify
    -> make pipeline
    -> train -> checkpoint selection -> CST policy sweep
    -> full validation -> final test
    -> metrics + CSV + plots + PNGs + videos -> DagsHub/MLflow
```

> **Validation status of this repository itself:** this codebase was
> written and syntax/structure-validated (Python `ast` parsing, YAML
> parsing, `docker compose config`, `git apply --check` against the
> pinned upstream commit, and the offline pytest suite in `tests/`)
> without access to a real NVIDIA GPU, the CST Anti-UAV dataset, or the
> official pretrained checkpoint. **It has NOT been run end-to-end on
> real hardware.** `make verify` and the `tests/test_tracker_smoke.py`
> real-inference test are exactly what you should run first on your
> own workstation to close that gap — do not assume training/eval
> works until `make verify` passes on your machine.

---

## Contents

- [1. Fresh machine setup (Scenario A)](#1-fresh-machine-setup-scenario-a)
- [2. Updating an existing checkout (Scenario B)](#2-updating-an-existing-checkout-scenario-b)
- [3. Where things go](#3-where-things-go)
- [4. Repository layout](#4-repository-layout)
- [5. Training regime — what changed vs. the original notebook](#5-training-regime--what-changed-vs-the-original-notebook)
- [6. The Makefile interface](#6-the-makefile-interface)
- [7. Pipeline state / resume](#7-pipeline-state--resume)
- [8. CST tracking policy sweep](#8-cst-tracking-policy-sweep)
- [9. MLflow / DagsHub](#9-mlflow--dagshub)
- [10. Hardware sizing](#10-hardware-sizing)
- [11. Security notes](#11-security-notes)
- [12. Troubleshooting](#12-troubleshooting)
- [13. Source patches](#13-source-patches)

---

## 1. Fresh machine setup (Scenario A)

Prerequisites on the Linux workstation:

- Docker Engine ([install docs](https://docs.docker.com/engine/install/))
- NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (`sudo apt-get install -y nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`)
- `git`
- The CST Anti-UAV dataset already extracted somewhere on disk (train/val/test)
- The official `mixformerv2_small.pth.tar` checkpoint

```bash
git clone <MY_GITHUB_REPOSITORY_URL> mixformerv2-cst
cd mixformerv2-cst
cp .env.example .env
```

Edit `.env`:

```ini
HOST_CST_DATA_ROOT=/mnt/datasets/CST_AntiUAV
HOST_PRETRAINED_ROOT=/mnt/models/MixFormerV2
HOST_OUTPUT_ROOT=/mnt/experiments/mixformerv2-cst
DAGSHUB_USERNAME=...
DAGSHUB_REPO=...
DAGSHUB_TOKEN=...
```

Then:

```bash
make build     # deterministic image build; clones+patches MixFormerV2 at build time
make verify    # host GPU passthrough + in-container CUDA/imports/config/dataset/mlflow + real tracker smoke test
make pipeline  # verify -> prepare-data -> train -> select-checkpoint -> val-sweep -> val -> test -> evaluate -> upload
```

`make pipeline` stops immediately if any stage fails (it does not
silently continue). It's safe to re-run: completed expensive stages
are skipped (see [Pipeline state](#7-pipeline-state--resume)).

## 2. Updating an existing checkout (Scenario B)

```bash
git pull
make update    # git status -> rebuild image -> verify patches -> re-run verify
make pipeline  # resumes from wherever it left off; add FORCE=1 to redo a stage
```

`make update` rebuilds the Docker image from the pulled source — there
is never a need to manually edit files inside a running container.
Source code is baked into the image at build time (not bind-mounted),
so a stale running container never silently drifts from the repo.

## 3. Where things go

| What | Host location (yours) | In-container path | Configured via |
|---|---|---|---|
| CST Anti-UAV dataset (train/val/test) | `HOST_CST_DATA_ROOT` in `.env` | `/data/CST_AntiUAV` (read-only) | `.env` |
| Official `mixformerv2_small.pth.tar` | `HOST_PRETRAINED_ROOT` in `.env` | `/models` (read-only) | `.env` |
| All outputs (checkpoints, logs, CSVs, plots, videos, state) | `HOST_OUTPUT_ROOT` in `.env` | `/outputs` (read-write) | `.env` |

Nothing under dataset/model/output paths is ever copied into the
Docker image — they are bind-mounted volumes (see `docker-compose.yml`).

## 4. Repository layout

```
configs/     human-editable YAML: training, eval, CST policy sweep, paths
scripts/     one CLI entrypoint per pipeline stage (what the Makefile calls)
src/         the actual logic, organized by concern (dataset, training,
             tracking, evaluation, visualization, mlflow_utils, utils)
patches/     deterministic, versioned, idempotent git patches applied to
             the vendored MixFormerV2 tree at Docker build time
outputs/     everything the pipeline produces (git-ignored)
tests/       offline pytest suite + a real GPU/dataset tracker smoke test
```

The upstream [MCG-NJU/MixFormerV2](https://github.com/MCG-NJU/MixFormerV2)
source is vendored into the image at build time (pinned commit, see
`Dockerfile` `ARG MIXFORMERV2_COMMIT` and `patches/manifest.yaml`), not
committed into this repository.

## 5. Training regime — what changed vs. the original notebook

The notebook this repository was built from used a lighter, exploratory
training regime (20 epochs, 3000 train samples/epoch, 500 val
samples/epoch). This repository intentionally uses a heavier regime:

| | Notebook | This repo |
|---|---|---|
| Epochs | 20 | **40** |
| Train samples/epoch | 3000 | **12000** |
| Val samples/epoch (in-training) | 500 | **3000** |
| Batch size | 16 | 16 (override with `BATCH_SIZE=`) |
| LR | 5e-5 | 5e-5 |
| Weight decay | 1e-5 | 1e-5 |
| LR drop epoch | 10 | **20** (see below) |
| Val cadence (in-training) | every epoch | **every 2 epochs** (see below) |
| Checkpoint cadence | every 5 epochs (+ last 10) | **every epoch** |

Everything else (backbone frozen, box_head + score_head trainable,
score-label generation, search/template crop factors, gradient
clipping at 0.1) is preserved unchanged from the notebook/upstream
defaults — see `configs/train.yaml` for the full, individually
annotated list with `[NEW]` / `[NOTEBOOK]` / `[OFFICIAL]` provenance
tags on every value.

**LR schedule rationale:** the upstream scheduler is a `StepLR`
(`lib/train/base_functions.py get_optimizer_scheduler`), decaying by
10x every `LR_DROP_EPOCH` epochs. The notebook's `LR_DROP_EPOCH=10`
was tuned for its 20-epoch run (one decay at the halfway point).
Reusing it unchanged against 40 epochs would decay 4 times instead of
once, collapsing the LR to near-zero for the back half of training.
`LR_DROP_EPOCH=20` restores the "one decay at the halfway point"
behavior — and happens to be the exact upstream default for a 40-epoch
schedule (`experiments/mixformer2_vit_online/224_depth4_mlp1_score.yaml`).

**Validation cadence rationale:** 3000 val samples/epoch at batch 16 is
~188 iterations — done every epoch across 40 epochs, that's ~25% extra
compute on top of training. Every-2-epochs halves that overhead while
still giving checkpoint selection plenty of signal. This ONLY affects
the cheap in-training validation loop; it does **not** reduce the CST
tracking policy sweep, full validation, or final test, which always
run on the complete split with no sample cap. Edit
`configs/train.yaml: training.val_epoch_interval` if you disagree.

**Checkpoint cadence + retention:** every-epoch checkpointing (crash
safety) would otherwise accumulate 40 full checkpoints (`net` +
`optimizer` state each). `src/training/checkpoint_manager.py` prunes
down to the most recent `keep_last` epochs plus the single best
validation-IoU epoch (`configs/train.yaml: checkpoint.keep_last`,
`.keep_best`) — running as a background thread during training and
once more after it ends. The final selected checkpoint
(`make select-checkpoint`) is always additionally preserved regardless
of this policy.

## 6. The Makefile interface

```bash
make help              # list every target
make build              make update            make up        make down
make shell              make verify             make status    make logs
make prepare-data       make train              make resume
make select-checkpoint  make val-sweep          make val        make test
make evaluate           make upload             make pipeline
make unit-tests         make clean              make clean-outputs
```

Overrides (pass on the command line):

```bash
make train BATCH_SIZE=8         # OOM? drop batch size
make train FORCE=1              # wipe checkpoints, start fresh
make train RESUME=1             # explicit resume (errors if nothing to resume)
make pipeline FORCE=1           # redo every stage from scratch
```

- **`make shell`** — interactive shell in a disposable container, for
  debugging. Source is baked into the image; if you edit files on the
  host, `make build` (or `make update`) to pick them up.
- **`make logs`** — tails the most recent file under `outputs/logs/`.
- **`make status`** — git commit, image, GPU, training/checkpoint/policy/
  validation/test status, MLflow run ID, output path.

## 7. Pipeline state / resume

Every expensive stage writes a marker under `outputs/state/*.done` on
success (JSON, with a timestamp and summary). `make pipeline` re-runs
skip any stage whose marker exists — pass `FORCE=1` (globally, or to a
single `make <target>`) to redo it.

**Training crash / closed terminal / SSH drop:** the upstream trainer
always auto-resumes from the latest on-disk checkpoint
(`trainer.train(..., load_latest=True)` — this is native upstream
behavior, not something this repo bolted on). A plain `make train` is
therefore already safe to re-run after any interruption. `RESUME=1`
just asserts that a checkpoint actually exists first; `FORCE=1` wipes
the checkpoint directory and starts over.

**Repeating the CST policy sweep:** `make val-sweep FORCE=1` — it does
not touch the checkpoint or the training state.

**Running test standalone:** `make test` (requires `make
select-checkpoint` and `make val-sweep` to have completed first — it
will tell you which is missing).

**Opening a shell / watching logs:**

```bash
make shell         # interactive shell in the container
make logs          # tail the most recent log file
```

## 8. CST tracking policy sweep

Candidates (`configs/cst_policy.yaml`), swept on a random ~10-sequence
subsample of the **validation** split only — the test split is never
used for policy selection:

| name | search_factor | update_interval | online_size |
|---|---|---|---|
| sf4.6_ui200_os3 | 4.6 | 200 | 3 |
| sf4.6_ui100_os3 | 4.6 | 100 | 3 |
| sf4.6_ui50_os3  | 4.6 | 50  | 3 |
| sf4.0_ui100_os3 | 4.0 | 100 | 3 |
| sf5.0_ui100_os3 | 5.0 | 100 | 3 |

`online_size=1` is deliberately excluded — it crashes the online
template-update path (`TypeError: expected Tensor as element 0 in
argument 0, but got NoneType`) because no online memory has
accumulated yet on the first update-interval boundary.

Selection order: **Success AUC** (primary), then **Precision@20px**,
then **Mean IoU** (tie-breaks). One candidate's failure never aborts
the sweep — see `src/evaluation/runner.run_policy_sweep`.

## 9. MLflow / DagsHub

Fill in `.env`:

```ini
DAGSHUB_USERNAME=
DAGSHUB_REPO=
DAGSHUB_TOKEN=
MLFLOW_EXPERIMENT=MixFormerV2_CST_Finetuning
```

Every pipeline stage logs into the **same** MLflow run — the run ID is
persisted to `outputs/state/mlflow_run_id.txt` and reused across every
separate `make <stage>` container invocation.

Local `outputs/` is always the source of truth: if MLflow is
unreachable, every stage still completes and writes its results
locally. `make upload` re-pushes everything already on disk and is
safe to run any number of times.

Logged: git commit/branch/dirty state + remote (this repo, and the
vendored MixFormerV2 checkout), Docker/GPU/CUDA/PyTorch info, configs,
training params + curves, checkpoints (selected + best only — not
every epoch), checkpoint selection reason, CST policy sweep + selected
policy, full validation, final test, tables, plots, PNGs, videos,
manifests, logs.

## 10. Hardware sizing

`make verify` reports your GPU name and memory. Starting-point
guidance (`BATCH_SIZE=` override; actual OOM behavior is what should
decide this, not the table):

| VRAM | Suggested batch size |
|---|---|
| 8-12 GB | 4-8 (try 8, drop to 4 on OOM) |
| 16 GB | 8-16 |
| 24+ GB | 16 |
| 40+ GB | 16, or scale up after measuring headroom |

`GRADIENT_ACCUMULATION_STEPS=` (default 1, no-op) lets you keep the
effective batch size while lowering the per-step memory footprint.

## 11. Security notes

- **`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`** (`.env`) and the explicit
  `weights_only=False` calls in `patches/legacy_checkpoint_compat.patch`
  are required because PyTorch >=2.6 flipped `torch.load`'s
  `weights_only` default to `True`, and this pipeline's checkpoints
  embed a pickled Python settings object alongside tensors.
  `weights_only=False` can execute arbitrary code embedded in a
  malicious checkpoint file. **Only ever point this pipeline at the
  official upstream checkpoint or a checkpoint it produced itself.**
  Never load a checkpoint from an untrusted source with this pipeline.
- Secrets (`DAGSHUB_TOKEN`, etc.) live only in `.env`, which is
  git-ignored. `.env.example` is the versioned template.

## 12. Troubleshooting

**`make verify` fails at `_preflight-gpu`** — NVIDIA Container Toolkit
isn't installed/configured on the host. See the install command in
[Section 1](#1-fresh-machine-setup-scenario-a).

**Training crashed** — just run `make train` again; it auto-resumes
(see [Section 7](#7-pipeline-state--resume)). Check
`outputs/logs/train_stdout.log` for the actual traceback.

**OOM (CUDA out of memory)** — `make train BATCH_SIZE=8` (or 4). Also
consider `GRADIENT_ACCUMULATION_STEPS=2` to keep effective batch size.

**Repeating the val sweep / a single stage** — `make val-sweep FORCE=1`,
or any other single target with `FORCE=1`.

**`make upload` says something was skipped** — that artifact hasn't
been produced locally yet (run the stage that produces it first), or
the previous upload attempt failed (network) — just run `make upload`
again.

## 13. Source patches

`patches/` contains deterministic, versioned, idempotent `git apply`
patches against the pinned upstream MixFormerV2 commit (see
`patches/manifest.yaml`), applied at Docker build time by
`scripts/apply_patches.py` — never via runtime `str.replace()`. Notably:

- **`mixformer_forward_test.patch`** / **`tracker_forward_test.patch`** —
  fixes two real upstream bugs in the online tracker's test-time path:
  `forward_test()` never passed `run_score_head` into `forward_head()`
  and tried to unpack a single dict return as a 2-tuple; the tracker's
  `track()` called the model's training-mode `forward()` with explicit
  template tensors instead of the cached-state `forward_test()` path.
- **`legacy_checkpoint_compat.patch`** — see [Security notes](#11-security-notes).
- **`cst_base_functions.patch`**, **`cst_actor_loss.patch`**,
  **`cst_train_script_warmstart_freeze.patch`**,
  **`cst_dataset_adapter.patch`** — the CST Anti-UAV dataset adapter,
  backbone-frozen warm-start, and the combined box+score loss needed
  because upstream's actor discards box-regression loss entirely
  whenever the score head is active.
- **`dataloader_py310_compat.patch`** — `collections.Mapping`/`Sequence`
  were removed in Python 3.10 (this image's Python version); upstream's
  batch collate function crashes without this fix.
- **`gradient_accumulation.patch`** — optional, off by default.
- **`jpeg4py_fallback.patch`** — defensive import fallback.

`make verify` checks patch status; `scripts/apply_patches.py --verify`
can be run directly for a from-scratch check.
