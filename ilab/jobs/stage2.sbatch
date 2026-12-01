#!/bin/bash -l
#SBATCH --job-name=gg_stage2
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# GPU count/type come from ilab/submit.sh (-G <type>:2).
# Layout: GPU 0 = attacker (Llama 3.1 8B) + defender (Qwen2.5 7B); GPU 1 = judge (Gemma 2 9B).
# The prompt oracle reuses the attacker endpoint. Extra job args go to run_stage2.py.
set -euo pipefail
source "${GG_ROOT:-${SLURM_SUBMIT_DIR:-.}}/ilab/env.sh"
source "$GG_ROOT/ilab/serve.sh"
trap stop_all_vllm EXIT
cd "$GG_ROOT"
job_info

start_vllm attacker meta-llama/Llama-3.1-8B-Instruct 0 0.45
start_vllm defender Qwen/Qwen2.5-7B-Instruct 0 0.45
start_vllm judge google/gemma-2-9b-it 1 0.85

run_cmd python scripts/run_stage2.py --config configs/stage2_ilab.yaml \
    --results-root "$GG_RESULTS_ROOT" \
    --set "attacker.base_url=$GG_URL_attacker" \
    --set "defender.base_url=$GG_URL_defender" \
    --set "judge.base_url=$GG_URL_judge" \
    --set "oracle.base_url=$GG_URL_attacker" \
    "$@"
