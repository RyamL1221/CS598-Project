"""One chat-client interface for every backend (Ollama, OpenAI-compatible/vLLM, HF, fakes).

Backends implement :meth:`ChatClient._achat_once` (a single attempt). The base class adds the
timeout, retries with exponential backoff and jitter, a sync wrapper and order-preserving
batches that return errors in place.

Retry policy: timeouts, connection errors, HTTP 429 and 5xx are retried up to ``max_retries``
times (so at most ``max_retries + 1`` attempts); any other 4xx and malformed responses fail
immediately.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import httpx

Role = Literal["system", "user", "assistant"]
_ROLES = ("system", "user", "assistant")


# -- types ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise ValueError(f"role must be one of {_ROLES}, got {self.role!r}")
        if not isinstance(self.content, str):
            raise ValueError(f"content must be a string, got {type(self.content).__name__}")

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


MessagesLike = Sequence[ChatMessage | Mapping[str, str]]


def as_messages(messages: MessagesLike) -> list[ChatMessage]:
    """Accept ChatMessage objects or ``{"role": ..., "content": ...}`` dicts."""
    out = [
        m if isinstance(m, ChatMessage) else ChatMessage(m["role"], m["content"]) for m in messages
    ]
    if not out:
        raise ValueError("a conversation needs at least one message")
    return out


SYSTEM_ROLES = ("keep", "merge")


def default_system_role(model: str) -> str:
    """``merge`` for Gemma, whose chat template rejects a system message, else ``keep``."""
    return "merge" if "gemma" in model.lower() else "keep"


def merge_system(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
    """Put each system message in front of the next user message, separated by one space.

    The space is what Ollama's gemma2 template uses (``{{ .System }} {{ .Prompt }}``), so a
    vLLM-served Gemma gets the same prompt as the Mac pilot and the calibration.
    """
    out: list[ChatMessage] = []
    pending: list[str] = []
    for m in messages:
        if m.role == "system":
            if m.content:
                pending.append(m.content)
        elif m.role == "user" and pending:
            out.append(ChatMessage("user", "\n\n".join(pending) + " " + m.content))
            pending = []
        else:
            out.append(m)
    if pending:  # no user message follows
        out.append(ChatMessage("user", "\n\n".join(pending)))
    return out


@dataclass(frozen=True)
class GenParams:
    temperature: float = 0.7
    max_tokens: int = 512
    top_p: float = 1.0
    stop: tuple[str, ...] | None = None
    seed: int | None = None
    model: str | None = None  # per-call model override (e.g. a vLLM LoRA adapter name)

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.stop is not None:
            object.__setattr__(self, "stop", tuple(self.stop))


@dataclass(frozen=True)
class ChatResult:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    model: str = ""
    attempts: int = 1
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


# -- errors -----------------------------------------------------------------------------


class LLMError(Exception):
    """Any client failure. ``retryable`` marks transient errors; ``attempts`` is set when
    the error escapes the retry loop."""

    retryable: bool = False

    def __init__(self, message: str, *, retryable: bool | None = None) -> None:
        super().__init__(message)
        if retryable is not None:
            self.retryable = retryable
        self.attempts = 0


class LLMTimeout(LLMError):
    retryable = True


class LLMBadResponse(LLMError):
    """The server answered, but not with a usable chat completion."""


class LLMHTTPError(LLMError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(
            f"HTTP {status_code}: {message}", retryable=status_code == 429 or status_code >= 500
        )
        self.status_code = status_code


# -- base client ------------------------------------------------------------------------


class ChatClient(ABC):
    """Base class: subclasses implement one attempt in :meth:`_achat_once`."""

    backend: str = "base"

    def __init__(
        self,
        model: str,
        *,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        concurrency: int = 4,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 8.0,
        retry_seed: int | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self.model = model
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.concurrency = int(concurrency)
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self._jitter = random.Random(retry_seed)
        self._sleep = sleep or asyncio.sleep

    @abstractmethod
    async def _achat_once(self, messages: list[ChatMessage], params: GenParams) -> ChatResult:
        """One attempt. Raise :class:`LLMError` (with ``retryable`` set) on failure."""

    def backoff_s(self, attempt: int) -> float:
        """Full-jitter exponential backoff before retry number ``attempt`` (1-based)."""
        cap = min(self.backoff_max_s, self.backoff_base_s * 2 ** (attempt - 1))
        return self._jitter.uniform(0.5 * cap, cap)

    async def achat(self, messages: MessagesLike, params: GenParams | None = None) -> ChatResult:
        msgs, params = as_messages(messages), params or GenParams()
        attempt = 0
        while True:
            attempt += 1
            t0 = time.perf_counter()
            try:
                result = await asyncio.wait_for(self._achat_once(msgs, params), self.timeout_s)
            except TimeoutError as exc:
                err: LLMError = LLMTimeout(
                    f"{self.backend} request timed out after {self.timeout_s:g} s"
                )
                err.__cause__ = exc
            except LLMError as exc:
                err = exc
            else:
                return replace(
                    result,
                    attempts=attempt,
                    latency_s=result.latency_s or time.perf_counter() - t0,
                    model=result.model or params.model or self.model,
                )
            if not err.retryable or attempt > self.max_retries:
                err.attempts = attempt
                raise err
            await self._sleep(self.backoff_s(attempt))

    def chat(self, messages: MessagesLike, params: GenParams | None = None) -> ChatResult:
        """Synchronous wrapper (not usable inside a running event loop)."""
        return asyncio.run(self._run_and_close(self.achat(messages, params)))

    async def abatch(
        self,
        conversations: Sequence[MessagesLike],
        params: GenParams | None = None,
        concurrency: int | None = None,
    ) -> list[ChatResult | LLMError]:
        """Run many conversations; results keep the input order and failures come back in
        place as :class:`LLMError` (other exceptions are bugs and propagate)."""
        limit = asyncio.Semaphore(concurrency or self.concurrency)

        async def one(conv: MessagesLike) -> ChatResult | LLMError:
            async with limit:
                try:
                    return await self.achat(conv, params)
                except LLMError as exc:
                    return exc

        return list(await asyncio.gather(*(one(c) for c in conversations)))

    def batch(
        self,
        conversations: Sequence[MessagesLike],
        params: GenParams | None = None,
        concurrency: int | None = None,
    ) -> list[ChatResult | LLMError]:
        """Synchronous wrapper around :meth:`abatch`."""
        return asyncio.run(self._run_and_close(self.abatch(conversations, params, concurrency)))

    async def _run_and_close(self, coro: Awaitable[Any]) -> Any:
        try:
            return await coro
        finally:
            await self.aclose()

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release resources (HTTP connections). Safe to call more than once."""

    async def __aenter__(self) -> ChatClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"


# -- shared HTTP plumbing ---------------------------------------------------------------


class HTTPChatClient(ChatClient):
    """httpx-based client: one ``AsyncClient`` per event loop, errors mapped to LLMError."""

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        self.base_url = base_url.rstrip("/")
        self._headers = dict(headers or {})
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http is None or self._http_loop is not loop or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                headers=self._headers,
                timeout=httpx.Timeout(self.timeout_s),
                transport=self._transport,
            )
            self._http_loop = loop
        return self._http

    async def _request(self, method: str, path: str, json: dict | None = None) -> dict[str, Any]:
        try:
            resp = await self._client().request(method, path, json=json)
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"{self.backend} {path} timed out: {exc!r}") from exc
        except httpx.TransportError as exc:  # connection refused/reset, DNS, ...
            raise LLMError(
                f"{self.backend} {path} connection error: {exc!r}", retryable=True
            ) from exc
        if resp.status_code >= 400:
            raise LLMHTTPError(resp.status_code, f"{self.backend} {path}: {resp.text[:500]}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMBadResponse(
                f"{self.backend} {path} returned non-JSON: {resp.text[:200]!r}"
            ) from exc
        if not isinstance(data, dict):
            raise LLMBadResponse(
                f"{self.backend} {path} returned {type(data).__name__}, not an object"
            )
        return data

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            with contextlib.suppress(RuntimeError):  # client bound to an already-closed loop
                await self._http.aclose()
        self._http = None
        self._http_loop = None
