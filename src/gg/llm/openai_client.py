"""OpenAI-compatible backend: ``POST {base_url}/v1/chat/completions``.

Works with vLLM (iLab) and Ollama's ``/v1`` endpoint. ``model`` may be a base model or a
LoRA adapter name registered with vLLM (``--enable-lora --lora-modules name=path``).

``system_role="merge"`` (automatic for Gemma) folds system messages into the next user
message: vLLM applies the model's own chat template, and Gemma's answers a system message
with HTTP 400 "System role not supported".
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from gg.llm.client import (
    SYSTEM_ROLES,
    ChatMessage,
    ChatResult,
    GenParams,
    HTTPChatClient,
    LLMBadResponse,
    LLMError,
    default_system_role,
    merge_system,
)


class OpenAIClient(HTTPChatClient):
    backend = "openai"

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        api_key: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        system_role: str | None = None,
        **kwargs: Any,
    ) -> None:
        system_role = system_role or default_system_role(model)
        if system_role not in SYSTEM_ROLES:
            raise ValueError(f"system_role must be one of {SYSTEM_ROLES}, got {system_role!r}")
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        super().__init__(model, base, headers=headers, **kwargs)
        self.extra_body = dict(extra_body or {})
        self.system_role = system_role

    def request_body(self, messages: list[ChatMessage], params: GenParams) -> dict[str, Any]:
        if self.system_role == "merge":
            messages = merge_system(messages)
        body: dict[str, Any] = {
            "model": params.model or self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
            "top_p": params.top_p,
        }
        if params.stop:
            body["stop"] = list(params.stop)
        if params.seed is not None:
            body["seed"] = params.seed
        body.update(self.extra_body)  # e.g. vLLM's repetition_penalty, guided_json
        return body

    async def _achat_once(self, messages: list[ChatMessage], params: GenParams) -> ChatResult:
        data = await self._request(
            "POST", "/v1/chat/completions", self.request_body(messages, params)
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMBadResponse(f"openai response has no choices: {str(data)[:200]}")
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMBadResponse(f"openai response has no message content: {str(choice)[:200]}")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return ChatResult(
            text=content,
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            model=data.get("model", self.model),
            raw=data,
        )

    async def alist_models(self) -> list[str]:
        data = await self._request("GET", "/v1/models")
        return [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]

    async def ahealth(self) -> bool:
        """vLLM's ``/health``; falls back to ``/v1/models`` for servers without it."""
        try:
            resp = await self._client().get("/health")
            if resp.status_code == 200:
                return True
        except Exception:  # noqa: BLE001 - any failure means "try the fallback"
            pass
        try:
            await self.alist_models()
        except LLMError:
            return False
        return True

    def list_models(self) -> list[str]:
        return asyncio.run(self._run_and_close(self.alist_models()))

    def health(self) -> bool:
        return asyncio.run(self._run_and_close(self.ahealth()))
