#!/bin/bash
# Download every model in ilab/models.txt into $HF_HOME (run on a LOGIN node: compute nodes
# are treated as offline). Needs a Hugging Face token with the gated licenses accepted.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GG_ROOT="${GG_ROOT:-$(cd "$here/.." && pwd)}"
# shellcheck source=ilab/env.sh
source "$GG_ROOT/ilab/env.sh"

REQUIRED_GB="${GG_REQUIRED_GB:-70}"
if command -v hf >/dev/null 2>&1; then
    hfcli=(hf)
    whoami=(hf auth whoami)
else
    hfcli=(huggingface-cli)
    whoami=(huggingface-cli whoami)
fi

if [ "$GG_DRY_RUN" != "1" ] && ! "${whoami[@]}" >/dev/null 2>&1; then
    cat >&2 <<'MSG'
Not logged in to Hugging Face. Do this once:
  1. Create a read token at https://huggingface.co/settings/tokens
  2. Accept the licenses (same account) at:
       https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
       https://huggingface.co/google/gemma-2-9b-it
  3. Run:  huggingface-cli login     (or: hf auth login)
MSG
    exit 1
fi

avail_kb="$(df -Pk "$GG_SCRATCH" | awk 'NR == 2 {print $4}')"
avail_gb=$((avail_kb / 1024 / 1024))
echo "[models] $avail_gb GB free on $GG_SCRATCH (need ~$REQUIRED_GB GB)"
if [ "$avail_gb" -lt "$REQUIRED_GB" ] && [ "$GG_DRY_RUN" != "1" ]; then
    echo "[models] not enough space; free some or set GG_REQUIRED_GB to override" >&2
    exit 1
fi

grep -vE '^\s*(#|$)' "$GG_ROOT/ilab/models.txt" | while read -r model; do
    echo "[models] $model"
    # original/* holds Meta's duplicate consolidated weights: skip them.
    run_cmd "${hfcli[@]}" download "$model" --exclude "original/*"
done

if [ "$GG_DRY_RUN" != "1" ]; then
    du -sh "$HF_HOME"/hub/models--* 2>/dev/null || true
    du -sh "$HF_HOME" 2>/dev/null || true
fi
