#!/bin/bash -l
#SBATCH --job-name=gg_stage2_sweep
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# Array job: SWEEP_KEY and SWEEP_VALUES (space-separated) come from the environment; task i
# runs stage 2 with --set SWEEP_KEY=<i-th value>. submit.sh sets --array and -G <type>:2.
#   SWEEP_KEY=tau SWEEP_VALUES="0.6 0.7 0.8 0.9" ilab/submit.sh stage2_sweep
set -euo pipefail
source "${GG_ROOT:-${SLURM_SUBMIT_DIR:-.}}/ilab/env.sh"
source "$GG_ROOT/ilab/serve.sh"
trap stop_all_vllm EXIT
cd "$GG_ROOT"
job_info

: "${SWEEP_KEY:?set SWEEP_KEY, e.g. tau}"
: "${SWEEP_VALUES:?set SWEEP_VALUES, e.g. \"0.6 0.7 0.8\"}"
# shellcheck disable=SC2206
values=($SWEEP_VALUES)
task="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$task" -ge "${#values[@]}" ]; then
    echo "array task $task but only ${#values[@]} sweep values" >&2
    exit 1
fi
value="${values[$task]}"
echo "sweep: $SWEEP_KEY=$value (task $task of ${#values[@]})"

start_vllm attacker meta-llama/Llama-3.1-8B-Instruct 0 0.45
start_vllm defender Qwen/Qwen2.5-7B-Instruct 0 0.45
start_vllm judge google/gemma-2-9b-it 1 0.85

run_cmd python scripts/run_stage2.py --config configs/stage2_ilab.yaml \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker.base_url=$GG_URL_attacker" \
    --set "defender.base_url=$GG_URL_defender" \
    --set "judge.base_url=$GG_URL_judge" \
    --set "oracle.base_url=$GG_URL_attacker" \
    --set "$SWEEP_KEY=$value" \
    "$@"
