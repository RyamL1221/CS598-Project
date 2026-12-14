#!/bin/bash -l
#SBATCH --job-name=gg_stage3
#SBATCH --time=3-00:00:00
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
# Start from a finished Stage 2 run (STAGE2_RUN=<dir>), or WARM_START=1 to start from the
# library game before Stage 2 has finished. IMPORT_FROM="<stage3 run> ..." merges the tuned
# checkpoints of earlier (e.g. warm-start) Stage 3 runs without retraining them.
start=()
if [ -n "${STAGE2_RUN:-}" ]; then
    start+=(--stage2-run "$STAGE2_RUN")
elif [ "${WARM_START:-0}" != "1" ]; then
    echo "set STAGE2_RUN=<finished stage2 run dir> or WARM_START=1" >&2
    exit 1
fi
for imp in ${IMPORT_FROM:-}; do
    start+=(--import-from "$imp")
done

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True  # load new adapters without restarting
# 8192 tokens, as in Stage 2: a judge call can reach 4.5k at k=5 (same overrides too)
player_len="${GG_PLAYER_MAX_LEN:-8192}"
GG_SERVE_MAX_LEN="$player_len" start_vllm attacker meta-llama/Llama-3.1-8B-Instruct 0 0.45 \
    --enable-lora --max-lora-rank 16
GG_SERVE_MAX_LEN="$player_len" start_vllm defender Qwen/Qwen2.5-7B-Instruct 0 0.45 \
    --enable-lora --max-lora-rank 16
GG_SERVE_MAX_LEN="${GG_JUDGE_MAX_LEN:-8192}" start_vllm judge google/gemma-2-9b-it 1 0.85
GG_TRAIN_GPU="$(map_gpus 2)"
export GG_TRAIN_GPU

extra=()
if [ "${WARM_START:-0}" = "1" ]; then
    extra+=(--warm-start)
fi

run_cmd python scripts/run_stage3.py --config configs/stage3.yaml ${start[@]+"${start[@]}"} \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker_server_url=$GG_URL_attacker" \
    --set "defender_server_url=$GG_URL_defender" \
    --set "judge.base_url=$GG_URL_judge" \
    ${extra[@]+"${extra[@]}"} "$@"
