#!/bin/bash -l
#SBATCH --job-name=gg_stage2
#SBATCH --time=2-00:00:00
#SBATCH --mem=96G
# GPU count/type come from ilab/submit.sh (-G <type>:2; 4 or 3 with GG_LAYOUT=split / split3).
# Attacker (Llama 3.1 8B), defender (Qwen2.5 7B) and judge (Gemma 2 9B) are placed on the GPUs
# by GG_LAYOUT: see start_stage2_vllm in ilab/serve.sh.
# The prompt oracle reuses the attacker endpoint. Extra job args go to run_stage2.py.
set -euo pipefail
source "${GG_ROOT:-${SLURM_SUBMIT_DIR:-.}}/ilab/env.sh"
source "$GG_ROOT/ilab/serve.sh"
trap stop_all_vllm EXIT
cd "$GG_ROOT"
job_info

start_stage2_vllm

run_cmd python scripts/run_stage2.py --config configs/stage2_ilab.yaml \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker.base_url=$GG_URL_attacker" \
    --set "defender.base_url=$GG_URL_defender" \
    --set "judge.base_url=$GG_URL_judge" \
    --set "oracle.base_url=$GG_URL_attacker" \
    ${GG_STAGE2_ARGS[@]+"${GG_STAGE2_ARGS[@]}"} \
    "$@"
