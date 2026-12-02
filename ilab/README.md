# iLab runbook (run phase R2 onward)

Everything runs through these scripts; add `GG_DRY_RUN=1` in front of any of them to print the
commands without running anything. Compute jobs are offline: download models on the login
node first.

1. **Log in and clone** (login node, not a compute node):
   ```bash
   ssh <netid>@ilab1.cs.rutgers.edu
   git clone https://github.com/RyamL1221/CS598-Project.git && cd CS598-Project
   ```
2. **Choose scratch space.** Run `quota -s`, pick a directory with ~100 GB free (venv ≈ 15 GB,
   models ≈ 50 GB, results), then add to `~/.bashrc` and re-login:
   ```bash
   export GG_SCRATCH=/path/with/space/gg && mkdir -p "$GG_SCRATCH"
   ```
3. **Python environment** (idempotent, ~15 min; installs uv + Python 3.11 if needed):
   ```bash
   bash ilab/setup_env.sh          # prints python/torch/transformers/peft/trl/vllm versions
   ```
4. **Hugging Face access.** Create a read token at huggingface.co/settings/tokens, accept the
   licenses for `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-2-9b-it`, then:
   ```bash
   source ilab/env.sh && huggingface-cli login
   ```
5. **Download models** (~50 GB, list in `ilab/models.txt`):
   ```bash
   bash ilab/download_models.sh
   ```
6. **Check the GPU stack** (1 GPU, 30 min): nvidia-smi, torch CUDA, vllm import, a vLLM
   server for Qwen2.5-0.5B with `scripts/llm_smoke.py`, and the HF client GPU test.
   ```bash
   sinfo -o "%25N %50f"            # find the GPU type name; default GG_GPU_TYPE=a6000
   ilab/submit.sh check_gpu
   ```
   If Gemma 2 misbehaves in later jobs, see the attention-backend note in `ilab/serve.sh`.
7. **Smoke runs**:
   ```bash
   ilab/submit.sh stage2 --set n_selection=2 --set n_eval=2 --set do_max_rounds=2
   STAGE2_RUN=<that stage2 run dir> ilab/submit.sh stage3_tiny # 1 GPU, ~1 h
   ```
8. **Full runs**:
   ```bash
   ilab/submit.sh stage2                                       # 2 GPUs, up to 2 days
   SWEEP_KEY=tau SWEEP_VALUES="0.6 0.7 0.8 0.9" ilab/submit.sh stage2_sweep
   STAGE2_RUN=$GG_SCRATCH/results/stage2_<ts> ilab/submit.sh stage3   # 3 GPUs, up to 3 days
   WARM_START=1 ilab/submit.sh stage3                          # start before Stage 2 ends
   STAGE2_RUN=... IMPORT_FROM=<warm stage3 run> ilab/submit.sh stage3   # merge it later
   ```
   Optional: `export GG_MAIL=<netid>@rutgers.edu` for end/fail emails.
9. **Monitor**: `squeue --me`, `scancel <jobid>`, logs in `$GG_SCRATCH/logs/`
   (`<job>_<id>.out/.err`; vLLM server logs in `$GG_SCRATCH/logs/<id>/vllm_<role>.log`).
10. **Copy results to the Mac** (run on the Mac):
    ```bash
    ILAB_USER=<netid> REMOTE_RESULTS=<GG_SCRATCH>/results ilab/pull_results.sh
    #   --dry-run to preview, --with-adapters to include LoRA weights
    ```

GPU layouts: **stage2** GPU 0 attacker + defender (0.45 each), GPU 1 judge (0.85); the oracle
reuses the attacker server. **stage3** GPU 0 attacker + defender with LoRA, GPU 1 judge,
GPU 2 training. **stage3_tiny** and **check_gpu**: 1 GPU. Ports are picked per job and bound
to 127.0.0.1.
