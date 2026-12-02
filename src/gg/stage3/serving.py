"""Load / unload LoRA adapters into a running vLLM server (runtime LoRA updating).

The vLLM server must run with ``--enable-lora`` and ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=True``
(ilab/jobs/stage3*.sbatch). Fake backends need nothing; Ollama cannot serve LoRA adapters in
this design (a warning is logged and the base model is used).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)


class AdapterLoadError(RuntimeError):
    pass


def _base(url: str) -> str:
    url = url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def load_adapter(
    base_url: str, name: str, path: str, *, transport: Any = None, timeout: float = 300.0
) -> None:
    with httpx.Client(base_url=_base(base_url), transport=transport, timeout=timeout) as c:
        r = c.post("/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
        if r.status_code >= 400 and "already" not in r.text.lower():
            raise AdapterLoadError(
                f"load_lora_adapter {name!r} failed: HTTP {r.status_code} {r.text[:300]}"
            )
        models = [m.get("id") for m in c.get("/v1/models").json().get("data", [])]
        if name not in models:
            raise AdapterLoadError(
                f"adapter {name!r} not listed by {base_url}/v1/models ({models})"
            )


def unload_adapter(base_url: str, name: str, *, transport: Any = None) -> None:
    with httpx.Client(base_url=_base(base_url), transport=transport, timeout=60.0) as c:
        r = c.post("/v1/unload_lora_adapter", json={"lora_name": name})
        if r.status_code >= 400 and "not found" not in r.text.lower():
            raise AdapterLoadError(f"unload {name!r} failed: HTTP {r.status_code} {r.text[:300]}")


def serve_adapter(
    spec: Any, name: str, path: str, logger: logging.Logger | None = None, transport: Any = None
) -> str:
    """Make ``name`` callable through the attacker client; returns what was done."""
    logger = logger or log
    if spec.backend == "fake":
        return "noop (fake backend)"
    if spec.backend == "ollama":
        logger.warning("Ollama cannot serve LoRA adapter %s; the base model plays it", name)
        return "noop (ollama: base model)"
    if spec.backend == "hf":
        logger.warning("HF backend: adapter %s must be set via HFChatClient.set_adapter", name)
        return "noop (hf)"
    if not spec.base_url:
        raise AdapterLoadError(f"no base_url to load adapter {name!r} into")
    load_adapter(spec.base_url, name, path, transport=transport)
    return f"loaded into {spec.base_url}"
