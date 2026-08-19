# ==============================================================
# mixformerv2-cst — primary operator interface
#
# Usage: `make help`
# ==============================================================

SHELL := /bin/bash
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

COMPOSE     := docker compose
SERVICE     := mixformerv2-cst
ENV_FILE    := .env
STATE_DIR   := outputs/state

# `docker compose run` starts a fresh, disposable container for one command.
RUN := $(COMPOSE) run --rm $(SERVICE)

# Overridable flags — pass on the command line, e.g.:
#   make train FORCE=1
#   make train BATCH_SIZE=8
#   make train RESUME=1
FORCE       ?= 0
RESUME      ?= 0
BATCH_SIZE  ?=
FLAGS       :=
ifeq ($(FORCE),1)
FLAGS += --force
endif
ifeq ($(RESUME),1)
FLAGS += --resume
endif
ifneq ($(BATCH_SIZE),)
FLAGS += --batch-size $(BATCH_SIZE)
endif

.PHONY: help build update up down shell verify prepare-data train resume \
        select-checkpoint val-sweep val test evaluate upload pipeline \
        logs status clean clean-outputs unit-tests check-env _preflight-gpu

## help: Show this help.
help:
	@echo "mixformerv2-cst — available targets:"
	@echo ""
	@grep -E '^## ' $(MAKEFILE_LIST) | sed -E 's/^## /  /'
	@echo ""
	@echo "Overrides: FORCE=1  RESUME=1  BATCH_SIZE=<n>"

## check-env: Verify .env exists (internal dependency of most targets).
check-env:
	@test -f $(ENV_FILE) || { \
		echo "Missing .env — run: cp .env.example .env   (then fill in dataset/model/MLflow paths)"; \
		exit 1; \
	}

## build: Build (or rebuild) the Docker image. Deterministic — no dataset/checkpoints baked in.
build:
	$(COMPOSE) build

## update: Sync repository + image after a `git pull`. Rebuilds image, re-verifies patches/config, runs verify.
update: check-env
	@echo "== git status =="
	@git status --short || true
	@echo "== pulling latest =="
	git pull --ff-only
	@echo "== rebuilding image (source is baked into the image; no manual in-container edits needed) =="
	$(MAKE) build
	@echo "== verifying patch status inside the fresh image =="
	$(RUN) -c "python3 scripts/apply_patches.py --root \$$MIXFORMERV2_ROOT --verify"
	@echo "== re-running full verification =="
	$(MAKE) verify

## up: Start the service in the background (container stays alive for `exec`/`shell`).
up: check-env
	$(COMPOSE) up -d

## down: Stop and remove the service container.
down:
	$(COMPOSE) down

## shell: Open an interactive shell in a disposable container.
shell: check-env
	$(RUN)

## _preflight-gpu: Host-side sanity check that Docker can see the GPU (internal).
_preflight-gpu:
	@command -v docker >/dev/null 2>&1 || { echo "docker is not installed or not on PATH."; exit 1; }
	@docker info >/dev/null 2>&1 || { echo "Docker daemon is not reachable (permissions? daemon not running?)."; exit 1; }
	@docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1 || { \
		echo "docker run --gpus all failed — NVIDIA Container Toolkit is missing or misconfigured on the host."; \
		echo "See README.md 'Fresh machine setup' for install steps."; \
		exit 1; \
	}
	@echo "Host GPU passthrough OK."

## verify: Full environment verification (host GPU passthrough + in-container CUDA/torch/imports/config/patches/dataset/mlflow + tracker smoke test).
verify: check-env _preflight-gpu
	$(RUN) -c "python3 scripts/verify_env.py"

## prepare-data: Audit the CST Anti-UAV dataset mount (splits, sequences, frames, corrupt/missing labels) and write dataset_audit CSV/JSON/PNG.
prepare-data: check-env
	$(RUN) -c "python3 scripts/prepare_dataset.py $(FLAGS)"

## train: Run (or resume) the 40-epoch CST fine-tune. Auto-detects the last checkpoint. Use RESUME=1 to be explicit, FORCE=1 to restart from scratch, BATCH_SIZE=<n> to override.
train: check-env
	$(RUN) -c "python3 scripts/train.py $(FLAGS)"

## resume: Alias for `make train RESUME=1`.
resume: check-env
	$(MAKE) train RESUME=1

## select-checkpoint: Pick the checkpoint for downstream eval (best validation IoU, falling back to latest).
select-checkpoint: check-env
	$(RUN) -c "python3 scripts/select_checkpoint.py $(FLAGS)"

## val-sweep: CST-specific tracking policy sweep on the validation split (search_factor / update_interval / online_size).
val-sweep: check-env
	$(RUN) -c "python3 scripts/val_sweep.py $(FLAGS)"

## val: Full validation tracking evaluation using the policy selected by val-sweep.
val: check-env
	$(RUN) -c "python3 scripts/validate.py $(FLAGS)"

## test: Final test-set evaluation (single pass, selected policy only — never used for policy selection).
test: check-env
	$(RUN) -c "python3 scripts/test.py $(FLAGS)"

## evaluate: Generate CSVs/plots/PNGs/tracking videos/manifests for validation + test.
evaluate: check-env
	$(RUN) -c "python3 scripts/generate_artifacts.py $(FLAGS)"

## upload: Upload/re-upload all local outputs to DagsHub/MLflow (safe to re-run if MLflow was down).
upload: check-env
	$(RUN) -c "python3 scripts/upload_mlflow.py $(FLAGS)"

## pipeline: Run the full pipeline end-to-end. Stops immediately on the first failing step. Resumable — completed expensive steps are skipped unless FORCE=1.
pipeline: check-env
	@set -e; \
	$(MAKE) verify; \
	$(MAKE) prepare-data FORCE=$(FORCE); \
	$(MAKE) train FORCE=$(FORCE) RESUME=$(RESUME) BATCH_SIZE=$(BATCH_SIZE); \
	$(MAKE) select-checkpoint FORCE=$(FORCE); \
	$(MAKE) val-sweep FORCE=$(FORCE); \
	$(MAKE) val FORCE=$(FORCE); \
	$(MAKE) test FORCE=$(FORCE); \
	$(MAKE) evaluate FORCE=$(FORCE); \
	$(MAKE) upload FORCE=$(FORCE); \
	echo "== pipeline complete =="

## logs: Tail the most recent log file under outputs/logs/.
logs:
	@f=$$(ls -t outputs/logs/*.log 2>/dev/null | head -1); \
	if [ -z "$$f" ]; then echo "No logs yet under outputs/logs/."; else echo "Tailing $$f"; tail -f "$$f"; fi

## status: Show git/image/GPU/training/checkpoint/policy/validation/test/MLflow pipeline status.
status: check-env
	$(RUN) -c "python3 scripts/status.py"

## unit-tests: Run the lightweight pytest suite (no GPU/dataset required) inside the container.
unit-tests: check-env
	$(RUN) -c "pytest -q tests/"

## clean: Remove local Python/test caches. Never touches outputs/ (checkpoints, logs, results).
clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache

## clean-outputs: DESTRUCTIVE — wipe outputs/ (checkpoints, logs, results, state). Requires FORCE=1.
clean-outputs:
	@if [ "$(FORCE)" != "1" ]; then \
		echo "Refusing to delete outputs/ without FORCE=1 (this deletes checkpoints/results/state)."; \
		exit 1; \
	fi
	rm -rf outputs/checkpoints/* outputs/logs/* outputs/training/* outputs/validation/* outputs/test/* outputs/artifacts/* outputs/state/*
