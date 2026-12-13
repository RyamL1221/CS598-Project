#!/bin/bash -l
#SBATCH --job-name=gg_stage2_sweep
#SBATCH --time=2-00:00:00
#SBATCH --mem=96G
# Array job: SWEEP_KEY and SWEEP_VALUES (space-separated) come from the environment; task i
# runs stage 2 with --set SWEEP_KEY=<i-th value>. submit.sh sets --array and -G
# (2 GPUs; 4 or 3 with GG_LAYOUT=split / split3, see start_stage2_vllm in ilab/serve.sh).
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

# k > 10 needs longer contexts than the 24 GB layouts' default 8192 (14.5k tokens at k=20).
if [ "$SWEEP_KEY" = k ] && [ "$GG_LAYOUT" != a6000 ] && [ "$value" -gt 10 ]; then
    export GG_PLAYER_MAX_LEN="${GG_PLAYER_MAX_LEN:-16384}"
fi
start_stage2_vllm

run_cmd python scripts/run_stage2.py --config configs/stage2_ilab.yaml \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker.base_url=$GG_URL_attacker" \
    --set "defender.base_url=$GG_URL_defender" \
    --set "judge.base_url=$GG_URL_judge" \
    --set "oracle.base_url=$GG_URL_attacker" \
    --set "$SWEEP_KEY=$value" \
    "$@"
