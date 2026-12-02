#!/bin/bash
# Submit an iLab job. The only supported way to submit (it sets GPUs, logs and arrays).
#
#   ilab/submit.sh JOB [job args...]        JOB = check_gpu | stage2 | stage2_sweep |
#                                                 stage3_tiny | stage3
#   GG_GPU_TYPE=a6000 (default)   GG_MAIL=you@rutgers.edu (optional)   GG_DRY_RUN=1 (print only)
#   SWEEP_KEY=tau SWEEP_VALUES="0.6 0.7 0.8" ilab/submit.sh stage2_sweep
#   STAGE2_RUN=$GG_RESULTS_ROOT/stage2_<ts> ilab/submit.sh stage3
#   WARM_START=1 ilab/submit.sh stage3        (before Stage 2 finishes; later merge with
#   STAGE2_RUN=... IMPORT_FROM="$GG_RESULTS_ROOT/stage3_<ts>" ilab/submit.sh stage3)
set -euo pipefail

usage() {
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'HELP'

GPU type names differ per cluster. To list the GPU features of each node, run:
    sinfo -o "%25N %50f"
and set GG_GPU_TYPE to one of them (e.g. a6000, a100, l40s).
Watch jobs with:  squeue --me      Cancel with:  scancel <jobid>
HELP
}

if [ "$#" -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    usage
    exit 0
fi
job="$1"
shift

gpus_for() {
    case "$1" in
        check_gpu) echo 1 ;;
        stage2) echo 2 ;;
        stage2_sweep) echo 2 ;;
        stage3_tiny) echo 1 ;;
        stage3) echo 3 ;;
        *) return 1 ;;
    esac
}
if ! n_gpus="$(gpus_for "$job")"; then
    echo "unknown job '$job'; choose one of: check_gpu stage2 stage2_sweep stage3_tiny stage3" >&2
    exit 2
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GG_ROOT="${GG_ROOT:-$(cd "$here/.." && pwd)}"
# shellcheck source=ilab/env.sh
source "$GG_ROOT/ilab/env.sh"

script="$GG_ROOT/ilab/jobs/$job.sbatch"
[ -f "$script" ] || { echo "missing $script" >&2; exit 2; }

log_name="%x_%j"
array=()
if [ "$job" = "stage2_sweep" ]; then
    : "${SWEEP_KEY:?set SWEEP_KEY (e.g. tau)}"
    : "${SWEEP_VALUES:?set SWEEP_VALUES (space-separated, e.g. \"0.6 0.7 0.8\")}"
    # shellcheck disable=SC2206
    values=($SWEEP_VALUES)
    array=("--array=0-$((${#values[@]} - 1))")
    log_name="%x_%A_%a"  # job name, array job id, task id
fi

cmd=(sbatch -G "${GG_GPU_TYPE:-a6000}:$n_gpus"
    "--chdir=$GG_ROOT"
    "--output=$GG_LOG_DIR/$log_name.out"
    "--error=$GG_LOG_DIR/$log_name.err")
if [ -n "${GG_MAIL:-}" ]; then
    cmd+=("--mail-type=END,FAIL" "--mail-user=$GG_MAIL")
fi
cmd+=(${array[@]+"${array[@]}"} "$script" "$@")

if [ "$GG_DRY_RUN" = "1" ]; then
    printf '+'
    printf ' %q' "${cmd[@]}"
    echo
    exit 0
fi
cd "$GG_ROOT"
"${cmd[@]}"
