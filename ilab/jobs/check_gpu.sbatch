#!/bin/bash -l
#SBATCH --job-name=gg_check_gpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
# GPU count/type come from ilab/submit.sh (-G <type>:1).
set -euo pipefail
source "${GG_ROOT:-${SLURM_SUBMIT_DIR:-.}}/ilab/env.sh"
source "$GG_ROOT/ilab/serve.sh"
trap stop_all_vllm EXIT
cd "$GG_ROOT"
job_info

run_cmd nvidia-smi
run_cmd python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
run_cmd python -c "import vllm, transformers, peft, trl; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'trl', trl.__version__)"

start_vllm tiny Qwen/Qwen2.5-0.5B-Instruct 0 0.30
run_cmd python scripts/llm_smoke.py --backend openai --model Qwen/Qwen2.5-0.5B-Instruct \
    --base-url "$GG_URL_tiny"
stop_all_vllm

# The HF client has never run anywhere else: exercise it on the real GPU.
run_cmd python -m pytest -m gpu -k hf -v tests/test_llm_clients.py
# Both LoRA training paths (attacker SFT and defender SFT) on a tiny model.
run_cmd python -m pytest -m gpu -v tests/test_stage3_train_gpu.py
echo "check_gpu: all OK"
