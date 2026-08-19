# ==============================================================
# mixformerv2-cst — training / evaluation image
#
# Deterministic, GPU-ready image for MixFormerV2-S + CST Anti-UAV
# fine-tuning. Built once, reused for train / val-sweep / validate
# / test / artifact generation / mlflow upload via the Makefile.
#
# Design rules:
#   - no `pip install` at container runtime (all deps baked in)
#   - dataset is NEVER copied into the image (bind-mounted volume)
#   - pretrained checkpoints are NEVER copied into the image
#     (bind-mounted volume)
#   - CUDA / PyTorch / Python versions are pinned for reproducibility
# ==============================================================

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

LABEL org.opencontainers.image.title="mixformerv2-cst" \
      org.opencontainers.image.description="MixFormerV2-S + CST Anti-UAV fine-tuning/eval pipeline"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# ------------------------------------------------------------
# System packages
#   - python3.10 (Ubuntu 22.04 default)      : runtime
#   - build-essential, python3-dev, ninja    : native extension builds
#     (pycocotools, jpeg4py's turbojpeg bindings)
#   - git                                     : provenance + repo ops
#   - p7zip-full                              : CST split-archive extraction
#   - ffmpeg                                  : tracking video encode
#   - libturbojpeg0(-dev)                     : jpeg4py fast JPEG decode
#   - libgl1, libglib2.0-0                    : OpenCV runtime deps
#   - curl, ca-certificates                   : misc
# ------------------------------------------------------------
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        python3.10 \
        python3.10-dev \
        python3-pip \
        build-essential \
        ninja-build \
        git \
        p7zip-full \
        ffmpeg \
        libturbojpeg0 \
        libturbojpeg0-dev \
        libgl1 \
        libglib2.0-0 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

RUN python3 -m pip install --upgrade pip==24.2 setuptools==74.1.2 wheel==0.44.0

# ------------------------------------------------------------
# PyTorch — pinned to match CUDA 12.4 base image.
# Pinning here (rather than requirements.txt) keeps the CUDA wheel
# index isolated from the rest of the dependency resolution.
# ------------------------------------------------------------
RUN python3 -m pip install \
        torch==2.6.0 \
        torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cu124

WORKDIR /workspace

# ------------------------------------------------------------
# Python dependencies (deterministic, no runtime pip installs)
# ------------------------------------------------------------
COPY requirements.txt /workspace/requirements.txt
RUN python3 -m pip install -r /workspace/requirements.txt

# ------------------------------------------------------------
# Vendor the upstream MixFormerV2 source tree at build time so the
# image is self-contained and reproducible without a runtime clone.
# Pinned to the exact commit patches/manifest.yaml's patches were
# generated and verified against — MUST stay in sync with
# `upstream_commit` there. Do not default this to a branch name
# (e.g. "main"): that would make the build non-deterministic and
# could silently break patch application on a future upstream commit.
# ------------------------------------------------------------
ARG MIXFORMERV2_REPO_URL=https://github.com/MCG-NJU/MixFormerV2.git
ARG MIXFORMERV2_COMMIT=10414383d20de5587b74ffcc07f4b5cc2bec2449
RUN git clone --filter=blob:none "${MIXFORMERV2_REPO_URL}" /workspace/third_party/MixFormerV2 && \
    cd /workspace/third_party/MixFormerV2 && \
    git checkout "${MIXFORMERV2_COMMIT}" && \
    git config core.autocrlf false && \
    find . -name "*.py" -exec sh -c 'tr -d "\r" < "$1" > "$1.tmp" && mv "$1.tmp" "$1"' _ {} \;
    # ^ defensive LF normalization: the patches in patches/ were
    # generated (and git-apply verified) against LF line endings.
    # A Linux git clone already checks out LF-only, so this is a
    # no-op in the normal case — it only matters if it's ever built
    # from a base image with a global core.autocrlf=true.

ENV MIXFORMERV2_ROOT=/workspace/third_party/MixFormerV2
ENV PYTHONPATH=/workspace:/workspace/third_party/MixFormerV2:${PYTHONPATH}

# ------------------------------------------------------------
# Copy repository source (code only — dataset/checkpoints/outputs
# are bind-mounted volumes, never baked into the image).
# ------------------------------------------------------------
COPY configs /workspace/configs
COPY patches /workspace/patches
COPY scripts /workspace/scripts
COPY src /workspace/src
COPY tests /workspace/tests
COPY Makefile /workspace/Makefile

RUN mkdir -p /outputs/checkpoints /outputs/logs /outputs/training \
             /outputs/validation /outputs/test /outputs/artifacts /outputs/state

# ------------------------------------------------------------
# Apply deterministic source patches to the vendored MixFormerV2
# tree at build time (see patches/ and scripts/apply_patches.py).
# Patch application is idempotent and verified — build fails if a
# patch cannot be applied cleanly.
# ------------------------------------------------------------
RUN python3 scripts/apply_patches.py --root "${MIXFORMERV2_ROOT}" --apply --verify

ENTRYPOINT ["/bin/bash"]
