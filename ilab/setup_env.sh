#!/bin/bash
# One-time environment setup on an iLab LOGIN node (idempotent; no GPU calls).
#   export GG_SCRATCH=...; bash ilab/setup_env.sh
# Creates $VENV with Python 3.11 and installs gg with [dev,train,serve]. vllm is installed
# first so that it chooses the torch build; override the pin with VLLM_VERSION=x.y.z.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GG_ROOT="${GG_ROOT:-$(cd "$here/.." && pwd)}"
# shellcheck source=ilab/env.sh
source "$GG_ROOT/ilab/env.sh"
cd "$GG_ROOT"

# vllm pin: read from pyproject's `serve` extra unless overridden.
pinned="$(grep -oE 'vllm==[0-9][0-9.]*' pyproject.toml | head -n 1 | cut -d= -f3 || true)"
VLLM_VERSION="${VLLM_VERSION:-$pinned}"
if [ -z "$VLLM_VERSION" ]; then
    echo "[setup] no vllm==X pin in pyproject.toml and VLLM_VERSION unset" >&2
    exit 1
fi

find_python() {
    if command -v python3.11 >/dev/null 2>&1; then
        command -v python3.11
        return
    fi
    if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
        echo "[setup] python3.11 not found; installing uv into ~/.local/bin" >&2
        run_cmd sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh' >&2
    fi
    local uv
    uv="$(command -v uv || echo "$HOME/.local/bin/uv")"
    run_cmd "$uv" python install 3.11 >&2
    if [ "$GG_DRY_RUN" = "1" ]; then
        echo "python3.11"
    else
        "$uv" python find 3.11
    fi
}

if [ ! -x "$VENV/bin/python" ]; then
    py="$(find_python)"
    echo "[setup] creating venv at $VENV with $py"
    run_cmd "$py" -m venv "$VENV"
else
    echo "[setup] venv exists: $VENV"
fi
pip="$VENV/bin/pip"
run_cmd "$pip" install --upgrade pip wheel
echo "[setup] installing vllm==$VLLM_VERSION first (it pins torch)"
run_cmd "$pip" install "vllm==$VLLM_VERSION"
run_cmd "$pip" install -e ".[dev,train,serve]"

run_cmd "$VENV/bin/python" - <<'PY'
import importlib, sys
print("python", sys.version.split()[0])
for name in ("torch", "transformers", "peft", "trl", "vllm", "gg"):
    try:
        mod = importlib.import_module(name)
        print(f"{name:13s}", getattr(mod, "__version__", "installed"))
    except Exception as exc:  # report, keep going
        print(f"{name:13s} MISSING ({type(exc).__name__}: {exc})")
PY
echo "[setup] done. Next: huggingface login + bash ilab/download_models.sh"
