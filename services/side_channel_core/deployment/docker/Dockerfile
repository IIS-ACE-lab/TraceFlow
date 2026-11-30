# services/side_channel_core/deployment/docker/Dockerfile
# ---------------------------------------
# SCA Side Channel MLOps Dockerfile (Production-grade)
# Ubuntu 24.04 (Python 3.12) + PyTorch 2.9.1 cu128
#
# The base is plain Ubuntu, not nvidia/cuda: PyTorch's cu128 wheels bring every CUDA library they load
# (nvidia-cublas-cu12, nvidia-cudnn-cu12, ... under /venv, 4.3 GB) and torch links only those; the
# CUDA runtime base added a second copy under /usr/local/cuda (cublas, cusparse, cusolver, nccl, npp,
# ... 3.2 GB) that nothing loaded. The GPU and its driver (libcuda, nvidia-smi) are mounted from the host
# at start, as make run-stack passes them to podman run (deployment/docker/gpu_flags.py).
#
# Targets:
#   - dev     : fast iteration (no repo COPY; expects bind mounts)
#   - staging : standalone, copies only required trees
#   - prod    : standalone, copies full repo
# ---------------------------------------

FROM ubuntu:24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PATH="/venv/bin:$PATH"

# One ARG per line: podman (buildah) reads only the first name of a multi-name ARG line.
ARG USER_ID=1000
ARG GROUP_ID=1000

LABEL \
    version="2.0" \
    description="Side Channel Analysis MLOps" \
    maintainer="Shraddha Mishra <its.shraddha.mishra@gmail.com>"

# 1) Create group & user ONCE (idempotent, fail-proof)
# - Handles blank / non-numeric USER_ID/GROUP_ID build arguments
# - Falls back to 1000/1000 deterministically
# - Ubuntu 24.04 images ship a default `ubuntu` user (uid/gid 1000); remove it
#   so scauser/scagroup get the host's ids as on 22.04
RUN set -eux; \
    if id -u ubuntu >/dev/null 2>&1; then userdel -r ubuntu || true; fi; \
    if getent group ubuntu >/dev/null 2>&1; then groupdel ubuntu; fi; \
    gid="${GROUP_ID:-1000}"; \
    uid="${USER_ID:-1000}"; \
    case "$gid" in (''|*[!0-9]*) gid=1000;; esac; \
    case "$uid" in (''|*[!0-9]*) uid=1000;; esac; \
    getent group "$gid" >/dev/null 2>&1 || groupadd -g "$gid" scagroup; \
    id -u "$uid" >/dev/null 2>&1 || useradd -ms /bin/bash -u "$uid" -g "$gid" scauser

# 2) OS packages (Ubuntu 24.04 names; python3 is 3.12)
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        wget gnupg tzdata \
        python3 python3-pip python3-venv python3-dev \
        build-essential libcurl4-openssl-dev libcares2 hdf5-tools gettext jq \
        bzip2 ca-certificates curl expat git libxml2 openssl sqlite3 tk zstd; \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 3) Python deps (cacheable)
# Copy only requirements first so this layer is stable.
COPY /services/side_channel_core/infra/environment/requirements.txt /tmp/requirements.txt


# /venv keeps pip off Ubuntu 24.04's system Python (PEP 668).
# One pip resolution for PyTorch and requirements.txt, as infra/environment/requirements.yaml and
# setup_sca_env.sh do: every pin of requirements.txt (numpy, pillow, Jinja2, ...) is installed
# once at its pinned version, nothing is uninstalled and installed again. The +cu128 local
# versions exist only on the PyTorch index, so torch, torchvision and torchaudio come from there
# (CUDA 12.8 wheels), and captum's torch requirement is met by that torch, not by one from PyPI.
# The venv's own pip is used as it comes (an upgrade uninstalled and reinstalled pip on every build).
# The BuildKit cache mount keeps the downloaded wheels (about 3 GB with PyTorch's CUDA libraries)
# between builds and outside the image: a rebuild installs from it instead of downloading again
# (--no-cache-dir had made the mount useless).
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eux; \
    python3 -m venv /venv; \
    /venv/bin/pip install \
        -r /tmp/requirements.txt \
        torch==2.9.1+cu128 torchvision==0.24.1+cu128 torchaudio==2.9.1+cu128 \
        --extra-index-url https://download.pytorch.org/whl/cu128; \
    rm -f /tmp/requirements.txt

# 3b) The image's clock: the IANA zone the Makefile resolves from master.yaml's timezone block with
# utils/timestamps.py (TRACEFLOW_TZ, e.g. Asia/Taipei), passed as a build argument: an edit of
# master.yaml that keeps the zone no longer invalidates this layer. After the pip layer, so a changed
# zone rebuilds only this step. At run time podman run (make run-stack) also passes TZ, from the same resolver.
ARG TZ_NAME=UTC
RUN set -eux; \
    test -f "/usr/share/zoneinfo/$TZ_NAME"; \
    cp --remove-destination "/usr/share/zoneinfo/$TZ_NAME" /etc/localtime; \
    echo "$TZ_NAME" > /etc/timezone

# 4) Create runtime dirs with correct ownership WITHOUT recursive chown
# Avoid chown -R (touches many files and makes exports huge).
RUN set -eux; \
    gid="${GROUP_ID:-1000}"; \
    uid="${USER_ID:-1000}"; \
    case "$gid" in (''|*[!0-9]*) gid=1000;; esac; \
    case "$uid" in (''|*[!0-9]*) uid=1000;; esac; \
    install -d -o "$uid" -g "$gid" /app/services/side_channel_core/deployment/docker/tmp

# Common runtime env
# KERAS_BACKEND=torch: deep_learning.framework: keras trains Keras 3 models on
# Keras' PyTorch backend inside the PyTorch training loop (core/framework_switch.py).
# PYTHONPATH and SCC_MASTER_YAML as make run-stack sets them (the code lives under /app).
ENV PYTHONPATH="/app/services/side_channel_core:/app/services/side_channel_core/src" \
    SCC_MASTER_YAML="/app/services/side_channel_core/config/master.yaml" \
    KERAS_BACKEND="torch"

# ---------------------------------------------------------
# DEV TARGET
# - No COPY of repo (fast export)
# - Designed for the bind mounts of make run-stack (podman run)
# ---------------------------------------------------------
FROM base AS dev
USER scauser
# Use bind-mounted scripts path (make run-stack mounts /app/services/side_channel_core)
CMD ["bash", "/app/services/side_channel_core/scripts/orchestrator_auto_mlops.sh"]

# ---------------------------------------------------------
# STAGING TARGET
# - Standalone image
# - Copies only needed trees (faster/smaller than full repo)
# - Adjust COPY list if your runtime needs more
# ---------------------------------------------------------
FROM base AS staging

# Copy only what is required at runtime (tune these paths as needed)
COPY services/side_channel_core /app/services/side_channel_core
COPY services/mlops /app/services/mlops


# Ensure scripts executable
RUN set -eux; \
    chmod +x /app/services/side_channel_core/scripts/*.sh || true

USER scauser
CMD ["bash", "/app/services/side_channel_core/scripts/orchestrator_auto_mlops.sh"]

# ---------------------------------------------------------
# PROD TARGET
# - Fully standalone
# - Copies full repo (maximum compatibility)
# ---------------------------------------------------------
FROM base AS prod

COPY . /app

RUN set -eux; \
    chmod +x /app/services/side_channel_core/scripts/*.sh || true

USER scauser
CMD ["bash", "/app/services/side_channel_core/scripts/orchestrator_auto_mlops.sh"]
