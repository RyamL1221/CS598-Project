"""Send one prompt to one backend and print the reply, token counts and latency.

    python scripts/llm_smoke.py --backend ollama --model llama3.1:8b
    python scripts/llm_smoke.py --backend openai --model Qwen/Qwen2.5-7B-Instruct \
        --base-url http://$NODE:8001
    python scripts/llm_smoke.py --backend fake --model echo      # no network

Exits non-zero on any failure. Used in run phases R1 (Mac) and R2 (iLab).
"""

from __future__ import annotations

import argparse
import sys

from gg.llm import ClientSpec, GenParams, LLMError, make_client
from gg.llm.ollama_client import OllamaClient


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", required=True, choices=["ollama", "openai", "hf", "fake"])
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=None)
    p.add_argument("--prompt", default="Reply with exactly one word: ready")
    p.add_argument("--system", default="You are a concise assistant.")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--max-retries", type=int, default=1)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = ClientSpec(
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
    )
    try:
        client = make_client(spec)
        if isinstance(client, OllamaClient):
            client.ensure_model()
        result = client.chat(
            [{"role": "system", "content": args.system}, {"role": "user", "content": args.prompt}],
            GenParams(temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed),
        )
    except (LLMError, ValueError) as exc:
        print(f"FAILED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    print(f"backend:  {args.backend}  model: {result.model}")
    print(f"text:     {result.text!r}")
    print(f"tokens:   prompt={result.prompt_tokens} completion={result.completion_tokens}")
    print(f"latency:  {result.latency_s:.2f} s  attempts={result.attempts}")
    print(f"finish:   {result.finish_reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
