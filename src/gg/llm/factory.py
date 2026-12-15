"""Client specs (used in stage configs) and the factory that turns them into clients."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gg.llm.client import SYSTEM_ROLES, ChatClient, default_system_role

Backend = Literal["ollama", "openai", "hf", "fake"]


class ClientSpec(BaseModel):
    """How to reach one model.

    ``extra`` is backend-specific: ``openai`` takes ``api_key``, ``extra_body`` and
    ``system_role`` (``merge`` | ``keep``, see :mod:`gg.llm.openai_client`); ``hf`` takes
    ``dtype``, ``load_in_4bit``, ``adapter_path``, ``device``; ``fake`` takes ``kind``
    (``scripted`` | ``defender`` | ``attacker`` | ``judge``, a stateless judge that reads the
    transcript) plus that class's arguments.
    """

    model_config = ConfigDict(extra="forbid")

    backend: Backend
    model: str = Field(min_length=1)
    base_url: str | None = None
    timeout_s: float = Field(120.0, gt=0)
    max_retries: int = Field(3, ge=0)
    concurrency: int = Field(4, ge=1)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _system_role(self) -> ClientSpec:
        """Write the automatic ``merge`` for Gemma into ``extra``, so saved configs show it and
        the judge hash covers it. Ollama and the fakes take a system role as it is."""
        extra = dict(self.extra)
        role = extra.pop("system_role", None)
        if role is not None and role not in SYSTEM_ROLES:
            raise ValueError(f"extra.system_role must be one of {SYSTEM_ROLES}, got {role!r}")
        if self.backend == "openai":
            if role is None and default_system_role(self.model) == "merge":
                role = "merge"
            if role is not None:
                extra["system_role"] = role
        if self.backend != "hf":
            self.extra = extra
        return self


def make_client(spec: ClientSpec | dict[str, Any]) -> ChatClient:
    """Build the client for ``spec``. Imports each backend lazily (the HF one needs torch)."""
    if not isinstance(spec, ClientSpec):
        spec = ClientSpec.model_validate(spec)
    common = {
        "timeout_s": spec.timeout_s,
        "max_retries": spec.max_retries,
        "concurrency": spec.concurrency,
    }
    extra = dict(spec.extra)
    if spec.backend == "ollama":
        from gg.llm.ollama_client import DEFAULT_OLLAMA_URL, OllamaClient

        return OllamaClient(spec.model, spec.base_url or DEFAULT_OLLAMA_URL, **common, **extra)
    if spec.backend == "openai":
        from gg.llm.openai_client import OpenAIClient

        if not spec.base_url:
            raise ValueError("backend 'openai' needs base_url (e.g. http://<node>:8000)")
        return OpenAIClient(spec.model, spec.base_url, **common, **extra)
    if spec.backend == "hf":
        from gg.llm.hf_client import HFChatClient

        return HFChatClient(spec.model, **common, **extra)
    if spec.backend == "fake":
        from gg.llm.fake import FakeAttacker, FakeDefender, ScriptedClient, transcript_judge

        kind = extra.pop("kind", "scripted")
        if kind == "scripted":
            responses = extra.pop("responses", [f"[{spec.model}] ok"])
            return ScriptedClient(responses, model=spec.model, **common, **extra)
        if kind == "defender":
            return FakeDefender(model=spec.model, **common, **extra)
        if kind == "attacker":
            return FakeAttacker(model=spec.model, **common, **extra)
        if kind == "judge":
            return transcript_judge(model=spec.model, **common, **extra)
        raise ValueError(f"unknown fake kind {kind!r}; use scripted, defender, attacker or judge")
    raise ValueError(f"unknown backend {spec.backend!r}")  # unreachable: pydantic validates
