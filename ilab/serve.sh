#!/bin/bash
# vLLM server helpers for Slurm jobs. Source after env.sh:
#
#   source ilab/env.sh; source ilab/serve.sh
#   trap stop_all_vllm EXIT
#   start_vllm attacker meta-llama/Llama-3.1-8B-Instruct 0 0.45
#   echo "$GG_URL_attacker"          # http://127.0.0.1:<free port>
#
# GPU_IDS are indices *within the job's allocation* (0 = first GPU Slurm gave us); they are
# mapped through the job's CUDA_VISIBLE_DEVICES. Ports are picked dynamically (nodes are
# shared) and servers bind to 127.0.0.1 only.
#
# NOTE (Gemma 2): its attention needs logit soft-capping, which vLLM's default backend on these
# GPUs (FlashAttention) supports. Do not force the FlashInfer backend: it compiles kernels at
# start-up, which fails on the nodes (see env.sh).

GG_VLLM_PIDS="${GG_VLLM_PIDS:-}"
GG_VLLM_HEALTH_TIMEOUT_S="${GG_VLLM_HEALTH_TIMEOUT_S:-900}"
RUN_LOG_DIR="${RUN_LOG_DIR:-$GG_LOG_DIR/${SLURM_JOB_ID:-local}}"

free_port() {
    python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

# map_gpus "0,1" -> physical ids from the job's CUDA_VISIBLE_DEVICES (identity if unset)
map_gpus() {
    local want="$1" visible="${CUDA_VISIBLE_DEVICES:-}" out="" idx
    if [ -z "$visible" ] || [ "$visible" = "NoDevFiles" ]; then
        echo "$want"
        return
    fi
    local IFS=,
    # shellcheck disable=SC2206
    local vis=($visible)
    for idx in $want; do
        if [ "$idx" -ge "${#vis[@]}" ]; then
            echo "map_gpus: index $idx but the job only has GPUs '$visible'" >&2
            return 1
        fi
        out="${out:+$out,}${vis[$idx]}"
    done
    echo "$out"
}

# start_vllm exports GG_URL_<name>; the roles the job scripts use are declared here (empty
# until started) so that shellcheck, which follows this file, knows they exist.
GG_URL_attacker="${GG_URL_attacker:-}"
GG_URL_defender="${GG_URL_defender:-}"
GG_URL_judge="${GG_URL_judge:-}"
GG_URL_policy="${GG_URL_policy:-}"
GG_URL_tiny="${GG_URL_tiny:-}"

# start_vllm NAME MODEL GPU_IDS MEM_UTIL [extra vllm args...]
# The context length is 4096 unless GG_SERVE_MAX_LEN is set for the call.
start_vllm() {
    if [ "$#" -lt 4 ]; then
        echo "usage: start_vllm NAME MODEL GPU_IDS MEM_UTIL [extra args...]" >&2
        return 2
    fi
    local name="$1" model="$2" gpus="$3" util="$4"
    shift 4
    local port physical url log
    port="$(free_port)"
    physical="$(map_gpus "$gpus")"
    url="http://127.0.0.1:$port"
    mkdir -p "$RUN_LOG_DIR"
    log="$RUN_LOG_DIR/vllm_${name}.log"
    local tp=1
    case "$gpus" in *,*) tp="$(echo "$gpus" | tr ',' '\n' | wc -l | tr -d ' ')" ;; esac

    local cmd=(vllm serve "$model" --host 127.0.0.1 --port "$port" --dtype bfloat16
        --gpu-memory-utilization "$util" --max-model-len "${GG_SERVE_MAX_LEN:-4096}"
        --tensor-parallel-size "$tp" "$@")
    export "GG_URL_${name}=$url"

    if [ "$GG_DRY_RUN" = "1" ]; then
        printf '+ CUDA_VISIBLE_DEVICES=%s' "$physical"
        printf ' %q' "${cmd[@]}"
        printf ' > %q 2>&1 &\n' "$log"
        echo "+ wait for $url/health (up to ${GG_VLLM_HEALTH_TIMEOUT_S}s); GG_URL_${name}=$url"
        return 0
    fi

    echo "[serve] starting $name: $model on GPU(s) $physical (util $util) at $url; log $log"
    CUDA_VISIBLE_DEVICES="$physical" "${cmd[@]}" >"$log" 2>&1 &
    local pid=$!
    GG_VLLM_PIDS="$GG_VLLM_PIDS $pid"
    export "GG_PID_${name}=$pid"

    local waited=0
    until curl -sf "$url/health" >/dev/null 2>&1; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[serve] $name exited before becoming healthy; last log lines:" >&2
            tail -n 60 "$log" >&2
            return 1
        fi
        if [ "$waited" -ge "$GG_VLLM_HEALTH_TIMEOUT_S" ]; then
            echo "[serve] $name not healthy after ${waited}s; last log lines:" >&2
            tail -n 60 "$log" >&2
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    echo "[serve] $name healthy after ${waited}s (pid $pid)"
}

stop_all_vllm() {
    local pid
    for pid in $GG_VLLM_PIDS; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    for pid in $GG_VLLM_PIDS; do
        wait "$pid" 2>/dev/null || true
    done
    GG_VLLM_PIDS=""
}

# start_stage2_vllm: the attacker, defender and judge servers of a Stage 2 job, placed by
# GG_LAYOUT (submit.sh requests the matching number of GPUs):
#
#   a6000   2 GPUs (48 GB): 0 = attacker + defender, 1 = judge
#   split   4 GPUs (24 GB): 0 = attacker, 1 = defender, 2,3 = judge (tensor parallel)
#   split3  3 GPUs (24 GB): 0 = attacker, 1 = defender, 2 = judge
#
# Context is 8192 tokens (4096 for the split3 judge, to fit one 24 GB card). Longest calls,
# prompt + output with every message at its token limit: players 3.9k at k=5 and 7.4k at k=10;
# an oracle call (attacker server) 3.9k, or about 8k after retries; the judge 4.5k at k=5 (3.3k
# at most in the Mac pilot). Gemma 2 stops at 8192. Override with GG_PLAYER_MAX_LEN /
# GG_JUDGE_MAX_LEN.
# On 24 GB cards --max-num-seqs 32 (each role sends at most 16 requests at once) keeps the
# PyTorch sampler's full-vocabulary sort from taking over 1 GB away from the KV cache.
#
# The split3 judge (17.2 GiB of weights on one 24 GB card) needs more care. vLLM 0.34 sizes the
# KV cache after warm-up as
#   min(util * total - used, free - max(1 GiB, 0.75 * peak)) - peak
# and the peak (1.71 GiB in job 2041154) comes from a warm-up step that computes prompt
# logprobs for 1024 tokens x 256k vocabulary. --max-logprobs 0 skips that step (no client asks
# for logprobs); fewer batched tokens alone would not, as that chunk is 1024 tokens anyway.
# Expected KV cache: about 3 GiB, i.e. two requests of 4096 tokens (1.31 GiB each) or more
# shorter ones. Requests beyond that queue, so the client gets a longer timeout: 16 calls one
# at a time take about 4 minutes at worst, more than the default 120 s.
#
# GG_JUDGE_UTIL replaces the judge's --gpu-memory-utilization and GG_JUDGE_EXTRA_ARGS
# (space-separated) is appended to its command, in every layout; vLLM uses the last value of a
# repeated flag. Extra run_stage2.py arguments of the layout are left in GG_STAGE2_ARGS.
GG_STAGE2_ARGS=()
start_stage2_vllm() {
    local attacker=meta-llama/Llama-3.1-8B-Instruct
    local defender=Qwen/Qwen2.5-7B-Instruct
    local judge=google/gemma-2-9b-it
    local layout="${GG_LAYOUT:-a6000}"
    local player_len="${GG_PLAYER_MAX_LEN:-8192}" judge_len="${GG_JUDGE_MAX_LEN:-8192}"
    local judge_extra=()
    read -r -a judge_extra <<<"${GG_JUDGE_EXTRA_ARGS:-}"
    GG_STAGE2_ARGS=()
    case "$layout" in
        a6000)
            GG_SERVE_MAX_LEN="$player_len" start_vllm attacker "$attacker" 0 0.45
            GG_SERVE_MAX_LEN="$player_len" start_vllm defender "$defender" 0 0.45
            GG_SERVE_MAX_LEN="$judge_len" start_vllm judge "$judge" 1 "${GG_JUDGE_UTIL:-0.85}" \
                ${judge_extra[@]+"${judge_extra[@]}"}
            ;;
        split | split3)
            local judge_gpus=2,3 judge_util=0.90 judge_args=(--max-num-seqs 32)
            if [ "$layout" = split3 ]; then
                judge_gpus=2
                judge_util=0.97
                judge_len="${GG_JUDGE_MAX_LEN:-4096}"
                judge_args=(--max-num-seqs 8 --max-num-batched-tokens 1024 --max-logprobs 0)
                # shellcheck disable=SC2034  # used by jobs/stage2.sbatch and stage2_sweep.sbatch
                GG_STAGE2_ARGS=(--set judge.timeout_s=600)
            fi
            GG_SERVE_MAX_LEN="$player_len" \
                start_vllm attacker "$attacker" 0 0.90 --max-num-seqs 32
            GG_SERVE_MAX_LEN="$player_len" \
                start_vllm defender "$defender" 1 0.90 --max-num-seqs 32
            GG_SERVE_MAX_LEN="$judge_len" \
                start_vllm judge "$judge" "$judge_gpus" "${GG_JUDGE_UTIL:-$judge_util}" \
                "${judge_args[@]}" ${judge_extra[@]+"${judge_extra[@]}"}
            ;;
        *)
            echo "unknown GG_LAYOUT '$layout'; choose one of: a6000 split split3" >&2
            return 2
            ;;
    esac
}
