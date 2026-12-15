#!/bin/bash -l
#SBATCH --job-name=gg_stage3_tiny
#SBATCH --time=01:00:00
#SBATCH --mem=40G
# Smoke test on 1 GPU: Qwen2.5-0.5B serves both roles (with LoRA enabled), the judge is a
# fake that reads the transcript (tiny=true sets judge.extra.kind=judge), and training shares
# the same GPU.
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
if [ "${WARM_START:-0}" = "1" ]; then
    start+=(--warm-start)
fi
for imp in ${IMPORT_FROM:-}; do
    start+=(--import-from "$imp")
done

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True  # load new adapters without restarting
start_vllm policy Qwen/Qwen2.5-0.5B-Instruct 0 0.30 --enable-lora --max-lora-rank 16
GG_TRAIN_GPU="$(map_gpus 0)"
export GG_TRAIN_GPU

run_cmd python scripts/run_stage3.py --config configs/stage3.yaml ${start[@]+"${start[@]}"} --tiny \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker_server_url=$GG_URL_policy" \
    --set "defender_server_url=$GG_URL_policy" \
    --set "judge.backend=fake" --set "judge.model=fake-judge" \
    "$@"
