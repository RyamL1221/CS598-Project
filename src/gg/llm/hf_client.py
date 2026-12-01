"""In-process Hugging Face backend (training side and offline evaluation).

torch / transformers / peft are imported lazily inside methods: ``import gg.llm`` never
imports torch, so the Mac (no torch) can use every other backend.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Sequence
from typing import Any

from gg.llm.client import (
    ChatClient,
    ChatMessage,
    ChatResult,
    GenParams,
    LLMError,
    MessagesLike,
    as_messages,
)

_DTYPES = ("bfloat16", "float16", "float32")


class HFChatClient(ChatClient):
    """``transformers`` generation with an optional, swappable LoRA adapter.

    ``achat`` runs ``generate`` in a worker thread; ``abatch`` groups up to ``concurrency``
    conversations into one padded ``generate`` call. A lock serializes GPU access.
    """

    backend = "hf"

    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        adapter_path: str | None = None,
        device: str = "cuda",
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, **kwargs)
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {_DTYPES}, got {dtype!r}")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMError(
                "HFChatClient needs torch and transformers: pip install -e '.[train]'"
            ) from exc
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise LLMError(
                f"HFChatClient(device={device!r}) but CUDA is not available on this machine; "
                "use device='cpu' for tiny models or run on an iLab GPU node"
            )
        self._torch = torch
        self.device = device
        self._lock = threading.Lock()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, Any] = {"torch_dtype": getattr(torch, dtype)}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, dtype),
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = {"": device}
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        if not load_in_4bit:
            model = model.to(device)
        model.eval()
        self.base_model = model
        self.model_obj = model
        self.adapter_path: str | None = None
        self._adapters: dict[str, str] = {}  # path -> adapter name
        if adapter_path is not None:
            self.set_adapter(adapter_path)

    # -- adapters ---------------------------------------------------------------------

    def set_adapter(self, path: str | None) -> None:
        """Activate the LoRA adapter at ``path`` (loading it once), or ``None`` for the base."""
        with self._lock:
            if path is None:
                self.adapter_path = None
                return
            from peft import PeftModel

            name = self._adapters.get(path) or f"adapter_{len(self._adapters)}"
            if path not in self._adapters:
                if isinstance(self.model_obj, PeftModel):
                    self.model_obj.load_adapter(path, adapter_name=name)
                else:
                    self.model_obj = PeftModel.from_pretrained(
                        self.base_model, path, adapter_name=name
                    )
                    self.model_obj.eval()
                self._adapters[path] = name
            self.model_obj.set_adapter(name)
            self.adapter_path = path

    # -- generation -------------------------------------------------------------------

    def _generate(
        self, conversations: Sequence[list[ChatMessage]], params: GenParams
    ) -> list[ChatResult]:
        torch = self._torch
        prompts = [
            self.tokenizer.apply_chat_template(
                [m.to_dict() for m in conv], tokenize=False, add_generation_prompt=True
            )
            for conv in conversations
        ]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": params.max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": params.temperature > 0,
        }
        if params.temperature > 0:
            gen_kwargs.update(temperature=params.temperature, top_p=params.top_p)
        if params.stop:
            gen_kwargs.update(stop_strings=list(params.stop), tokenizer=self.tokenizer)
        t0 = time.perf_counter()
        with self._lock:
            if params.seed is not None:
                torch.manual_seed(params.seed)
            with torch.inference_mode():
                if self.adapter_path is None and hasattr(self.model_obj, "disable_adapter"):
                    with self.model_obj.disable_adapter():
                        out = self.model_obj.generate(**enc, **gen_kwargs)
                else:
                    out = self.model_obj.generate(**enc, **gen_kwargs)
        latency = time.perf_counter() - t0
        n_prompt = enc["input_ids"].shape[1]
        results = []
        for i in range(len(prompts)):
            new_tokens = out[i, n_prompt:]
            n_new = int((new_tokens != self.tokenizer.pad_token_id).sum())
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            if params.stop:
                for s in params.stop:
                    cut = text.find(s)
                    if cut >= 0:
                        text = text[:cut]
            results.append(
                ChatResult(
                    text=text,
                    finish_reason="length" if n_new >= params.max_tokens else "stop",
                    prompt_tokens=int(enc["attention_mask"][i].sum()),
                    completion_tokens=n_new,
                    latency_s=latency,
                    model=self.model + (f"+{self.adapter_path}" if self.adapter_path else ""),
                )
            )
        return results

    async def _achat_once(self, messages: list[ChatMessage], params: GenParams) -> ChatResult:
        return (await asyncio.to_thread(self._generate, [messages], params))[0]

    async def abatch(
        self,
        conversations: Sequence[MessagesLike],
        params: GenParams | None = None,
        concurrency: int | None = None,
    ) -> list[ChatResult | LLMError]:
        """Padded batches of ``concurrency`` conversations; a failing batch falls back to
        one-by-one so errors stay in place."""
        params = params or GenParams()
        size = concurrency or self.concurrency
        convs = [as_messages(c) for c in conversations]
        out: list[ChatResult | LLMError] = []
        for start in range(0, len(convs), size):
            chunk = convs[start : start + size]
            try:
                out.extend(await asyncio.to_thread(self._generate, chunk, params))
            except Exception:  # noqa: BLE001 - e.g. OOM on one batch: retry individually
                for conv in chunk:
                    try:
                        out.append(await self.achat(conv, params))
                    except LLMError as exc:
                        out.append(exc)
        return out
