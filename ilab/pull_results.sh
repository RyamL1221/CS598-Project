#!/bin/bash
# Run on the MAC: copy iLab results into ./results (adapters and weights excluded).
#   ILAB_USER=netid REMOTE_RESULTS=/path/to/scratch/gg/results ilab/pull_results.sh
#   options: --with-adapters (also copy LoRA adapters / *.safetensors), --dry-run (print only)
#   ILAB_HOST defaults to ilab1.cs.rutgers.edu
set -euo pipefail
with_adapters=0
dry_run=0
for arg in "$@"; do
    case "$arg" in
        --with-adapters) with_adapters=1 ;;
        --dry-run) dry_run=1 ;;
        -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option $arg" >&2; exit 2 ;;
    esac
done
: "${ILAB_USER:?set ILAB_USER (your NetID)}"
: "${REMOTE_RESULTS:?set REMOTE_RESULTS (the \$GG_RESULTS_ROOT path on iLab)}"
host="${ILAB_HOST:-ilab1.cs.rutgers.edu}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cmd=(rsync -avz)
if [ "$with_adapters" = "0" ]; then
    cmd+=(--exclude "*.safetensors" --exclude "adapters/" --exclude "*_adapter/" --exclude "adapter_*/")
fi
cmd+=("$ILAB_USER@$host:${REMOTE_RESULTS%/}/" "$root/results/")

if [ "$dry_run" = "1" ]; then
    printf '+'
    printf ' %q' "${cmd[@]}"
    echo
    exit 0
fi
mkdir -p "$root/results"
"${cmd[@]}"
