#!/bin/bash
# Shared environment for every iLab script and Slurm job. Source it; do not execute it.
#
#   export GG_SCRATCH=/path/to/your/scratch/gg   # in ~/.bashrc, after checking `quota -s`
#   source ilab/env.sh
#
# Everything large (venv, HF models, caches, results, logs) lives under $GG_SCRATCH.
# GG_DRY_RUN=1 makes the helpers print commands instead of running them.

if [ -z "${GG_SCRATCH:-}" ]; then
    echo "ilab/env.sh: GG_SCRATCH is not set. Pick a directory with ~100 GB free (see 'quota -s')," >&2
    echo "  then add to ~/.bashrc:   export GG_SCRATCH=/your/scratch/dir/gg" >&2
    # shellcheck disable=SC2317
    return 1 2>/dev/null || exit 1
fi
if [ ! -d "$GG_SCRATCH" ] || [ ! -w "$GG_SCRATCH" ]; then
    echo "ilab/env.sh: GG_SCRATCH=$GG_SCRATCH is not a writable directory (mkdir -p it first)" >&2
    # shellcheck disable=SC2317
    return 1 2>/dev/null || exit 1
fi

# Repo root: explicit GG_ROOT, else the Slurm submit dir (submit.sh cds there), else this file.
if [ -z "${GG_ROOT:-}" ]; then
    if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/ilab/env.sh" ]; then
        GG_ROOT="$SLURM_SUBMIT_DIR"
    else
        GG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    fi
fi
export GG_ROOT
export GG_SCRATCH
export VENV="$GG_SCRATCH/venv"
export HF_HOME="$GG_SCRATCH/hf"
export XDG_CACHE_HOME="$GG_SCRATCH/cache"
export PIP_CACHE_DIR="$GG_SCRATCH/cache/pip"
export TRITON_CACHE_DIR="$GG_SCRATCH/cache/triton"
export VLLM_CACHE_ROOT="$GG_SCRATCH/cache/vllm"
# The nodes have no CUDA compiler (nvcc) matching vLLM's torch, so nothing may build kernels at
# start-up. FlashInfer JIT-compiles its sampler: use vLLM's PyTorch sampler instead. Its
# all-reduce (tensor parallelism on newer GPUs) would compile too: use NCCL. Both can be
# overridden. Any cache FlashInfer still writes goes to $GG_SCRATCH/cache/.cache/flashinfer.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_ALLREDUCE_USE_FLASHINFER="${VLLM_ALLREDUCE_USE_FLASHINFER:-0}"
export FLASHINFER_WORKSPACE_BASE="$GG_SCRATCH/cache"
export TMPDIR="$GG_SCRATCH/tmp"
export GG_RESULTS_ROOT="$GG_SCRATCH/results"
export GG_LOG_DIR="$GG_SCRATCH/logs"
export PYTHONUNBUFFERED=1
export GG_DRY_RUN="${GG_DRY_RUN:-0}"
export GG_LAYOUT="${GG_LAYOUT:-a6000}"  # Stage 2 GPU layout: a6000 | split | split3 (serve.sh)

mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" \
    "$TMPDIR" "$GG_RESULTS_ROOT" "$GG_LOG_DIR"

# Compute nodes may have no internet: jobs only use models pre-downloaded on the login node.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
fi

if [ -f "$VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
fi

# run_cmd CMD...: run, or print with GG_DRY_RUN=1.
run_cmd() {
    if [ "$GG_DRY_RUN" = "1" ]; then
        printf '+'
        printf ' %q' "$@"
        echo
    else
        "$@"
    fi
}

# job_info: print what/where/when for the job log.
job_info() {
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) job=${SLURM_JOB_NAME:-local} id=${SLURM_JOB_ID:-none}" \
        "array=${SLURM_ARRAY_TASK_ID:-none} node=${SLURM_JOB_NODELIST:-$(hostname)}"
    echo "== GG_ROOT=$GG_ROOT commit=$(git -C "$GG_ROOT" rev-parse --short HEAD 2>/dev/null || echo ?)"
    echo "== CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} dry_run=$GG_DRY_RUN"
    if [ "$GG_DRY_RUN" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv || true
    fi
}
