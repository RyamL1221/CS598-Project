#!/bin/bash -l
#SBATCH --job-name=gg_stage3_tiny
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
# Smoke test on 1 GPU: Qwen2.5-0.5B serves both roles (with LoRA enabled), the judge is the
# fake client, and training shares the same GPU.
set -euo pipefail
source "${GG_ROOT:-${SLURM_SUBMIT_DIR:-.}}/ilab/env.sh"
source "$GG_ROOT/ilab/serve.sh"
trap stop_all_vllm EXIT
cd "$GG_ROOT"
job_info
: "${STAGE2_RUN:?set STAGE2_RUN to a finished Stage 2 run dir, e.g. $GG_RESULTS_ROOT/stage2_<ts>}"

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True  # load new adapters without restarting
start_vllm policy Qwen/Qwen2.5-0.5B-Instruct 0 0.30 --enable-lora --max-lora-rank 16
GG_TRAIN_GPU="$(map_gpus 0)"
export GG_TRAIN_GPU

run_cmd python scripts/run_stage3.py --config configs/stage3.yaml --stage2-run "$STAGE2_RUN" --tiny \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker_server_url=$GG_URL_policy" \
    --set "defender_server_url=$GG_URL_policy" \
    --set "judge.backend=fake" --set "judge.model=fake-judge" \
    "$@"
