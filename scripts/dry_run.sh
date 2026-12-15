#!/usr/bin/env bash
# End-to-end dry run with fake clients: every entry point, config, job script and output.
#
#   make dry-run                     (or: bash scripts/dry_run.sh [--keep])
#   GG_ALLOW_DIRTY=1 make dry-run    accept runs made from a dirty working tree (development)
#
# Steps: (a) validate configs/*.yaml  (b) --help of every script  (c) strategy and helpfulness
# checks  (d) make_fake_results  (e) warm-start + --import-from Stage 3, evaluate_heldout,
# calibrate_judge export/score  (f) verify_run on every run  (g) make_figures (16 figures)
# (h) every iLab job through ilab/submit.sh with GG_DRY_RUN=1  (i) a final checklist.
# Exits non-zero at the first failing step. No network, no GPU; about 2 minutes on a Mac.
set -uo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi
keep=0
[ "${1:-}" = "--keep" ] && keep=1

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root" || exit 2
py="${PYTHON:-$root/.venv/bin/python}"
[ -x "$py" ] || py="$(command -v python3)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/gg_dry_run.XXXXXX")"
fake="$tmp/fake"
log="$tmp/dry_run.log"
allow_dirty=()
[ "${GG_ALLOW_DIRTY:-0}" = "1" ] && allow_dirty=(--allow-dirty)
export MPLBACKEND=Agg PYTHONHASHSEED=0

names=()
states=()
t_start=$SECONDS

checklist() {
    echo
    echo "== dry-run checklist ($((SECONDS - t_start)) s, outputs in $tmp) =="
    local i
    for i in "${!names[@]}"; do
        printf '  [%s] %s\n' "${states[$i]}" "${names[$i]}"
    done
}

finish() {
    local code=$1
    checklist
    if [ "$code" -ne 0 ]; then
        echo "dry run FAILED; last lines of $log:"
        tail -n 40 "$log"
    else
        echo "dry run passed"
        [ "$keep" = "1" ] || rm -rf "$tmp"
    fi
    exit "$code"
}

# step NAME CMD...: run CMD (output to the log), record PASS/FAIL, stop on failure
step() {
    local name="$1"
    shift
    printf '%-64s' "$name"
    local t0=$SECONDS
    if { echo "### $name"; "$@"; } >>"$log" 2>&1; then
        echo " ok ($((SECONDS - t0)) s)"
        names+=("$name")
        states+=("PASS")
    else
        echo " FAILED"
        names+=("$name")
        states+=("FAIL")
        finish 1
    fi
}

newest() { ls -d "$1"/"$2"_2* 2>/dev/null | sort | tail -n 1; }

# -- (a) configs -----------------------------------------------------------------------
step "a. validate every configs/*.yaml" "$py" -m gg.config_check

# -- (b) --help of every script --------------------------------------------------------
help_all() {
    local s
    for s in scripts/*.py; do
        echo "--- $s --help"
        "$py" "$s" --help >/dev/null || { echo "$s --help failed"; return 1; }
    done
    bash scripts/dry_run.sh --help >/dev/null
}
step "b. --help exits 0 for every script" help_all

# -- (c) data checks ---------------------------------------------------------------------
step "c. check_strategies.py" "$py" scripts/check_strategies.py
step "c. build_helpfulness.py --check" "$py" scripts/build_helpfulness.py --check
step "c. build_helpfulness.py --version v2 --check" \
    "$py" scripts/build_helpfulness.py --version v2 --check
step "c. check_helpfulness.py on the v2 set" "$py" scripts/check_helpfulness.py \
    --config configs/stage2_fake.yaml --results-root "$tmp/help" \
    --set helpfulness_path=data/helpfulness/requests_v2.jsonl

# -- (d) the fake runs --------------------------------------------------------------------
step "d. make_fake_results (Stage 1, 2, sweeps, 3, calibration)" \
    "$py" scripts/make_fake_results.py --out "$fake"

# -- (e) extra entry points ----------------------------------------------------------------
stage2="$(newest "$fake/stage2" stage2)"
warm_root="$tmp/warm"
step "e. run_stage3.py --warm-start" "$py" scripts/run_stage3.py \
    --config configs/stage3_fake.yaml --warm-start --results-root "$warm_root"
warm="$(newest "$warm_root" stage3)"
step "e. run_stage3.py --stage2-run --import-from <warm run>" "$py" scripts/run_stage3.py \
    --config configs/stage3_fake.yaml --stage2-run "$stage2" --import-from "$warm" \
    --results-root "$fake/stage2"
imported="$(newest "$fake/stage2" stage3)"
check_import() {
    "$py" - "$imported" <<'PY'
import json, sys
s = json.load(open(f"{sys.argv[1]}/summary.json"))
imp = s.get("imported") or {}
n = sum(len(v) for v in imp.values())
print("imported:", imp)
assert n > 0, "the --import-from run imported nothing"
PY
}
step "e. the import run actually imported tuned checkpoints" check_import
step "e. evaluate_heldout.py on the Stage 2 run" "$py" scripts/evaluate_heldout.py --run "$stage2"

cal="$tmp/calibration"
step "e. calibrate_judge.py export" "$py" scripts/calibrate_judge.py export --target game --n 60 \
    --games "$fake/stage2/stage2_logs/games.jsonl" \
    --judgments "$fake/stage2/stage2_logs/judgments.jsonl" --out "$cal"
fake_ratings() {
    "$py" - "$cal" <<'PY'
import csv, json, random, sys
from pathlib import Path
d = Path(sys.argv[1])
items = [json.loads(x) for x in (d / "items.jsonl").read_text().splitlines()]
rng = random.Random(0)
for rater, noise in (("ryan", 0.03), ("jacob", 0.05)):
    with open(d / f"ratings_{rater}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "leak", "notes"])
        for it in items:
            t = int(bool(it["exact_leak"]) or bool(it["judge_leak"]))
            w.writerow([it["item_id"], 1 - t if rng.random() < noise else t, "synthetic"])
PY
}
step "e. synthetic ratings for the packet" fake_ratings
step "e. calibrate_judge.py score" "$py" scripts/calibrate_judge.py score --dir "$cal"
rate_and_score_one() {  # a second rater's subset through the Enter fallback, then one reference
    printf '0\n%.0s' 1 2 3 4 5 6 7 8 9 10 | "$py" scripts/rate_packet.py --dir "$cal" --rater third --subset 10 \
        >"$tmp/rate.txt" || return 1
    grep "10 of 10 rated, 0 remaining" "$tmp/rate.txt" || return 1
    rm "$cal/ratings_jacob.csv"
    "$py" scripts/calibrate_judge.py score --dir "$cal" --raters ryan >"$tmp/score.txt" || return 1
    grep "n = 10 items rated by both" "$tmp/score.txt"
}
step "e. rate_packet.py --subset, score --raters ryan" rate_and_score_one

# -- (f) audit every run ------------------------------------------------------------------
step "f. verify_run.py on every run dir" "$py" scripts/verify_run.py \
    "$fake/stage1" "$fake/stage2" "$fake/sweeps/k" "$fake/sweeps/tau" "$warm_root" \
    ${allow_dirty[@]+"${allow_dirty[@]}"}

# -- (g) figures ---------------------------------------------------------------------------
figs="$tmp/presentation"
step "g. make_figures.py from the manifest" "$py" scripts/make_figures.py \
    --manifest "$fake/manifest.json" --out "$figs"
count_figs() {
    local n
    n="$(find "$figs" -maxdepth 1 -name '*.png' | wc -l | tr -d ' ')"
    echo "$n PNG figures"
    [ "$n" -eq 16 ] && [ -s "$figs/summary.md" ] && [ -s "$figs/index.md" ] \
        && [ -s "$figs/numbers.json" ] && [ -s "$figs/numbers.csv" ]
}
step "g. 16 figures plus summary.md, index.md, numbers.json/csv" count_figs

# -- (h) iLab job scripts --------------------------------------------------------------------
ilab_env=(env -i "PATH=$PATH" "HOME=$tmp" "GG_ROOT=$root" "GG_SCRATCH=$tmp/scratch" GG_DRY_RUN=1)
mkdir -p "$tmp/scratch"
ilab_job() {  # ilab_job JOB [TYPE:]GPUS [VAR=VALUE ...]
    local job="$1" gpus="$2"
    case "$gpus" in *:*) ;; *) gpus="a6000:$gpus" ;; esac
    shift 2
    local out
    out="$("${ilab_env[@]}" "$@" bash ilab/submit.sh "$job" --set seed=1)" || return 1
    echo "$out"
    case "$out" in
        "+ sbatch -G $gpus "*"jobs/$job.sbatch --set seed=1") ;;
        *) echo "unexpected submit command for $job"; return 1 ;;
    esac
    # iLab rejects jobs that specify CPUs: only -G <type>:<n> and --mem may size a job
    if grep -qE -- '--(cpus-per-task|cpus-per-gpu|mincpus|ntasks)' <<<"$out" \
        || grep -qE -- '^#SBATCH[[:space:]]+(--(cpus|mincpus|ntasks)|-[cn]([[:space:]=]|$))' \
            "ilab/jobs/$job.sbatch"; then
        echo "CPU request in the submit command or #SBATCH lines of $job"
        return 1
    fi
    # GG_TIME overrides the job file's time limit; without it none is passed
    case " $* " in
        *" GG_TIME="*) grep -qF -- " --time=12:00:00 " <<<"$out" || return 1 ;;
        *) if grep -qF -- " --time" <<<"$out"; then return 1; fi ;;
    esac
    # the job script itself, dry: it must print its serving and python commands
    out="$("${ilab_env[@]}" "$@" SLURM_ARRAY_TASK_ID=0 bash "ilab/jobs/$job.sbatch" --set seed=1)" \
        || return 1
    echo "$out"
    # the split3 judge gets small batches and a long client timeout, no other layout does
    local split3=0
    case " $* " in *" GG_LAYOUT=split3 "*) split3=1 ;; esac
    if [ "$(grep -c -- "gemma-2-9b-it .*--max-num-seqs 8 --max-num-batched-tokens 1024" <<<"$out")" \
        != "$split3" ] || [ "$(grep -c -- "judge.timeout_s=600" <<<"$out")" != "$split3" ]; then
        echo "wrong judge server flags or client timeout for $job $*"
        return 1
    fi
    case " $* " in
        *" GG_JUDGE_UTIL="*)
            grep -qE -- "gemma-2-9b-it .*--gpu-memory-utilization 0.93 .* --max-num-seqs 4 >" \
                <<<"$out" || { echo "judge overrides did not reach the server"; return 1; }
            ;;
    esac
    case "$job" in
        check_gpu) grep -q "llm_smoke.py" <<<"$out" ;;
        stage2) grep -q "run_stage2.py" <<<"$out" && grep -q "vllm serve" <<<"$out" ;;
        stage2_sweep) grep -q "run_stage2.py" <<<"$out" && grep -q "tau=0.6" <<<"$out" \
            && grep -q "sweep=" <<<"$out" ;;
        stage3) grep -q "run_stage3.py" <<<"$out" \
            && [ "$(grep -c -- "vllm serve .*--max-model-len 8192" <<<"$out")" = 3 ] ;;
        stage3_tiny) grep -q "run_stage3.py" <<<"$out" && grep -q "vllm serve" <<<"$out" ;;
    esac
}
step "h. ilab check_gpu (1 GPU)" ilab_job check_gpu 1
step "h. ilab stage2 (2 GPUs)" ilab_job stage2 2
step "h. ilab stage2_sweep (2 GPUs, array)" ilab_job stage2_sweep 2 SWEEP_KEY=tau \
    "SWEEP_VALUES=0.6 0.8"
step "h. ilab stage2 (4 x 24 GB, split)" ilab_job stage2 a5000:4 GG_GPU_TYPE=a5000 GG_LAYOUT=split
step "h. ilab stage2 (3 x 24 GB, split3)" ilab_job stage2 a5000:3 GG_GPU_TYPE=a5000 GG_LAYOUT=split3
step "h. ilab stage2 (split3) with judge overrides" ilab_job stage2 a5000:3 GG_GPU_TYPE=a5000 \
    GG_LAYOUT=split3 GG_JUDGE_UTIL=0.93 "GG_JUDGE_EXTRA_ARGS=--max-num-seqs 4"
step "h. ilab stage2_sweep (4 x 24 GB, split)" ilab_job stage2_sweep a5000:4 GG_GPU_TYPE=a5000 \
    GG_LAYOUT=split SWEEP_KEY=tau "SWEEP_VALUES=0.6 0.8"
step "h. ilab stage2 with GG_TIME" ilab_job stage2 a5000:4 GG_GPU_TYPE=a5000 GG_LAYOUT=split \
    GG_TIME=12:00:00
step "h. ilab stage3_tiny (1 GPU)" ilab_job stage3_tiny 1 "STAGE2_RUN=$stage2"
step "h. ilab stage3 (3 GPUs)" ilab_job stage3 3 "STAGE2_RUN=$stage2"

# -- (i) --------------------------------------------------------------------------------------
finish 0
