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
   On a 24 GB node: `GG_GPU_TYPE=a5000 ilab/submit.sh check_gpu`.
7. **Smoke runs**:
   ```bash
   ilab/submit.sh stage2 --set n_selection=2 --set n_eval=2 --set do_max_rounds=2
   STAGE2_RUN=<that stage2 run dir> ilab/submit.sh stage3_tiny # 1 GPU, ~1 h
   ```
8. **Full runs**:
   ```bash
   ilab/submit.sh stage2                                       # 2 GPUs, up to 2 days
   SWEEP_KEY=k SWEEP_VALUES="1 2 3 5" ilab/submit.sh stage2_sweep
   SWEEP_KEY=tau SWEEP_VALUES="0.6 0.7 0.8 0.9" ilab/submit.sh stage2_sweep \
     --set helpfulness_path=data/helpfulness/requests_v2.jsonl  # the harder requests
   STAGE2_RUN=$GG_SCRATCH/results/stage2_<ts> ilab/submit.sh stage3   # 3 GPUs, up to 3 days
   WARM_START=1 ilab/submit.sh stage3                          # start before Stage 2 ends
   STAGE2_RUN=... IMPORT_FROM=<warm stage3 run> ilab/submit.sh stage3   # merge it later
   ```
   Optional: `export GG_MAIL=<netid>@rutgers.edu` for end/fail emails.
   **Stage 2 on 24 GB GPUs** (when the A6000s are booked): one model per GPU, set by
   `GG_LAYOUT`. It works for `stage2` and `stage2_sweep`; Stage 3 still needs 48 GB GPUs.
   ```bash
   GG_GPU_TYPE=a5000 GG_LAYOUT=split bash ilab/submit.sh stage2        # 4 GPUs, e.g. rlab6
   GG_GPU_TYPE=<type> GG_LAYOUT=split3 bash ilab/submit.sh stage2      # 3 GPUs, e.g. rlab1
   GG_GPU_TYPE=a5000 GG_LAYOUT=split SWEEP_KEY=tau SWEEP_VALUES="0.6 0.7 0.8 0.9" \
     bash ilab/submit.sh stage2_sweep --set helpfulness_path=data/helpfulness/requests_v2.jsonl
   ```
   `sinfo -N -o "%N %G"` prints the exact GPU type name of each node.

   **Shorter time limit.** iLab only backfills jobs that end before reserved GPUs free up, so
   the default limits (2 days for Stage 2) may never start. `GG_TIME` overrides them for any
   job; if the limit cuts a Stage 2 run off, continue it (logged games are reused):
   ```bash
   GG_TIME=12:00:00 GG_GPU_TYPE=a5000 GG_LAYOUT=split bash ilab/submit.sh stage2
   GG_TIME=12:00:00 GG_GPU_TYPE=a5000 GG_LAYOUT=split bash ilab/submit.sh stage2 \
     --resume $GG_SCRATCH/results/stage2_<ts>
   ```
9. **Monitor**: `squeue --me`, `scancel <jobid>`, logs in `$GG_SCRATCH/logs/`
   (`<job>_<id>.out/.err`; vLLM server logs in `$GG_SCRATCH/logs/<id>/vllm_<role>.log`).
10. **Copy results to the Mac** (run on the Mac):
    ```bash
    ILAB_USER=<netid> REMOTE_RESULTS=<GG_SCRATCH>/results ilab/pull_results.sh
    #   --dry-run to preview, --with-adapters to include LoRA weights
    ```

Stage 2 layouts (the oracle reuses the attacker server):

| `GG_LAYOUT` | GPUs | Attacker | Defender | Judge | Context: players / judge |
|---|---|---|---|---|---|
| `a6000` (default) | 2 x 48 GB | GPU 0 (0.45) | GPU 0 (0.45) | GPU 1 (0.85) | 8192 / 8192 |
| `split` | 4 x 24 GB | GPU 0 (0.90) | GPU 1 (0.90) | GPUs 2,3 (0.90, tensor parallel) | 8192 / 8192 |
| `split3` | 3 x 24 GB | GPU 0 (0.90) | GPU 1 (0.90) | GPU 2 (0.97, at most 8 requests at once) | 8192 / 4096 |

A request longer than the context is refused: the game or oracle call is logged as an error,
and a game whose judgment fails is left out of the payoffs. At `k=5`, games fit in every
layout (the longest judge call in the R1 pilot was 3.3k tokens). Do not go above `k=5` with
`split3`, whose judge only has 4096, or above `k=10` in the others. `GG_PLAYER_MAX_LEN` and
`GG_JUDGE_MAX_LEN` override the lengths (Gemma 2 cannot go past 8192).

**The `split3` judge** is a tight fit: 17.2 GiB of weights on a 24 GB card. Its server runs with
`--max-num-seqs 8 --max-num-batched-tokens 1024 --max-logprobs 0`, which should leave about
3 GiB of KV cache (calculated, not yet measured): two requests of the full 4096 tokens at once,
or more shorter ones. The rest queue, so the job raises the judge's client timeout to 600 s.
`--max-logprobs 0` matters most: without it vLLM reserves memory for prompt logprobs, which we
never request. To see what the server got:
```bash
grep "Memory after warmup" $GG_SCRATCH/logs/<jobid>/vllm_judge.log
```
Tune the judge without a code change, in any layout, by setting these in front of
`ilab/submit.sh`:

| Variable | Effect |
|---|---|
| `GG_JUDGE_EXTRA_ARGS` | extra `vllm serve` arguments, separated by spaces and added last, so they replace the layout's own, e.g. `"--max-num-batched-tokens 512"` |
| `GG_JUDGE_MAX_LEN` | context length; a shorter one lets more requests run at once, but longer requests are refused |
| `GG_JUDGE_UTIL` | `--gpu-memory-utilization`. Raising it does not help `split3`: vLLM always keeps at least 1 GiB of the card free, and that limit is reached first |

If the judge still runs out of memory, try `--max-num-batched-tokens 512` first:
```bash
GG_GPU_TYPE=a5000 GG_LAYOUT=split3 GG_JUDGE_EXTRA_ARGS="--max-num-batched-tokens 512" \
  bash ilab/submit.sh stage2
```

FlashInfer compiles GPU kernels when vLLM starts, and the nodes have no matching `nvcc`.
`ilab/env.sh` therefore uses vLLM's PyTorch sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`) and the
default attention backend, which supports Gemma 2.

Other jobs: **stage3** GPU 0 attacker + defender with LoRA, GPU 1 judge,
GPU 2 training; 8192 tokens of context, with the same `GG_PLAYER_MAX_LEN` and
`GG_JUDGE_MAX_LEN` overrides as Stage 2. **stage3_tiny** and **check_gpu**: 1 GPU. Ports are
picked per job and bound to 127.0.0.1.
