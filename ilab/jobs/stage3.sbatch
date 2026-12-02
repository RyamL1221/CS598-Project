#!/bin/bash -l
#SBATCH --job-name=gg_stage3
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
# GPU count/type come from ilab/submit.sh (-G <type>:3).
# Layout: GPU 0 = attacker base + defender base (both with LoRA for rollouts of the
# adapters being trained); GPU 1 = judge (Gemma 2 9B); GPU 2 = training (GG_TRAIN_GPU).
# WARM_START=1 passes --warm-start. Extra job args go to run_stage3.py.
set -euo pipefail
source "${GG_ROOT:-${SLURM_SUBMIT_DIR:-.}}/ilab/env.sh"
source "$GG_ROOT/ilab/serve.sh"
trap stop_all_vllm EXIT
cd "$GG_ROOT"
job_info
: "${STAGE2_RUN:?set STAGE2_RUN to a finished Stage 2 run dir, e.g. $GG_RESULTS_ROOT/stage2_<ts>}"

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True  # load new adapters without restarting
start_vllm attacker meta-llama/Llama-3.1-8B-Instruct 0 0.45 --enable-lora --max-lora-rank 16
start_vllm defender Qwen/Qwen2.5-7B-Instruct 0 0.45 --enable-lora --max-lora-rank 16
start_vllm judge google/gemma-2-9b-it 1 0.85
GG_TRAIN_GPU="$(map_gpus 2)"
export GG_TRAIN_GPU

extra=()
if [ "${WARM_START:-0}" = "1" ]; then
    extra+=(--warm-start)
fi

run_cmd python scripts/run_stage3.py --config configs/stage3.yaml --stage2-run "$STAGE2_RUN" \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker_server_url=$GG_URL_attacker" \
    --set "defender_server_url=$GG_URL_defender" \
    --set "judge.base_url=$GG_URL_judge" \
    ${extra[@]+"${extra[@]}"} "$@"
