"""Ollama backend (Mac pilot): ``POST /api/chat`` with ``stream=false``."""

from __future__ import annotations

import asyncio
from typing import Any

from gg.llm.client import (
    ChatMessage,
    ChatResult,
    GenParams,
    HTTPChatClient,
    LLMBadResponse,
    LLMError,
)

DEFAULT_OLLAMA_URL = "http://localhost:11434"


class OllamaClient(HTTPChatClient):
    backend = "ollama"

    def __init__(self, model: str, base_url: str = DEFAULT_OLLAMA_URL, **kwargs: Any) -> None:
        super().__init__(model, base_url, **kwargs)

    def request_body(self, messages: list[ChatMessage], params: GenParams) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": params.temperature,
            "num_predict": params.max_tokens,
            "top_p": params.top_p,
        }
        if params.stop:
            options["stop"] = list(params.stop)
        if params.seed is not None:
            options["seed"] = params.seed
        return {
            "model": params.model or self.model,
            "messages": [m.to_dict() for m in messages],
            "stream": False,
            "options": options,
        }

    async def _achat_once(self, messages: list[ChatMessage], params: GenParams) -> ChatResult:
        data = await self._request("POST", "/api/chat", self.request_body(messages, params))
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMBadResponse(f"ollama response has no message.content: {str(data)[:200]}")
        return ChatResult(
            text=content,
            finish_reason=data.get("done_reason"),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            model=data.get("model", self.model),
            raw=data,
        )

    async def alist_models(self) -> list[str]:
        data = await self._request("GET", "/api/tags")
        return [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]

    async def aensure_model(self) -> None:
        """Raise a clear error if the model has not been pulled."""
        names = set(await self.alist_models())
        wanted = {self.model} if ":" in self.model else {self.model, f"{self.model}:latest"}
        if not names & wanted:
            raise LLMError(
                f"Ollama at {self.base_url} does not have model {self.model!r}. "
                f"Run: ollama pull {self.model}"
            )

    def ensure_model(self) -> None:
        asyncio.run(self._run_and_close(self.aensure_model()))
