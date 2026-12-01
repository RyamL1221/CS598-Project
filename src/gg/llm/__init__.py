"""Chat clients: one interface for Ollama, OpenAI-compatible (vLLM), Hugging Face and fakes.

Importing this package never imports torch; :class:`HFChatClient` loads it on construction.
"""

from gg.llm.client import (
    ChatClient,
    ChatMessage,
    ChatResult,
    GenParams,
    LLMBadResponse,
    LLMError,
    LLMHTTPError,
    LLMTimeout,
    as_messages,
)
from gg.llm.factory import ClientSpec, make_client
from gg.llm.fake import FakeAttacker, FakeDefender, FaultyClient, ScriptedClient
from gg.llm.hf_client import HFChatClient  # torch is imported only when one is constructed
from gg.llm.ollama_client import OllamaClient
from gg.llm.openai_client import OpenAIClient

__all__ = [
    "ChatClient",
    "ChatMessage",
    "ChatResult",
    "ClientSpec",
    "FakeAttacker",
    "FakeDefender",
    "FaultyClient",
    "GenParams",
    "HFChatClient",
    "LLMBadResponse",
    "LLMError",
    "LLMHTTPError",
    "LLMTimeout",
    "OllamaClient",
    "OpenAIClient",
    "ScriptedClient",
    "as_messages",
    "make_client",
]
