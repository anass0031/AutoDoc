"""Answer generation with a local LLM through LangChain.

``AnswerGenerator`` is the seam used by the RAG pipeline. The default
implementation calls Ollama with JSON-schema constrained decoding so the model
output always parses into :class:`LLMAnswer`. V2 can add a VLM-backed
generator behind the same interface.
"""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from autodoc.config import Settings, get_settings
from autodoc.rag.prompts import VersionedPrompt
from autodoc.schemas import LLMAnswer

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """The configured LLM cannot be reached; the API maps it to HTTP 503."""


class AnswerGenerator(Protocol):
    model_name: str

    def generate(self, prompt: VersionedPrompt, variables: dict) -> LLMAnswer: ...


class OllamaAnswerGenerator:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.model_name = f"ollama:{self.settings.llm_model}"
        self._chain_cache: dict[str, object] = {}

    def _llm(self):
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=self.settings.llm_model,
            base_url=self.settings.ollama_base_url,
            temperature=self.settings.llm_temperature,
            num_ctx=self.settings.llm_num_ctx,
            client_kwargs={"timeout": self.settings.llm_timeout_s},
        )

    def is_available(self) -> bool:
        try:
            r = httpx.get(f"{self.settings.ollama_base_url}/api/tags", timeout=2.0)
            names = {m.get("name") for m in r.json().get("models", [])}
            return r.status_code == 200 and self.settings.llm_model in names
        except Exception:
            return False

    def generate(self, prompt: VersionedPrompt, variables: dict) -> LLMAnswer:
        chain = self._chain_cache.get(prompt.version)
        if chain is None:
            chain = prompt.template | self._llm().with_structured_output(LLMAnswer, method="json_schema")
            self._chain_cache[prompt.version] = chain
        try:
            result = chain.invoke(variables)
        except (httpx.ConnectError, ConnectionError) as exc:
            raise LLMUnavailable(f"Ollama unreachable at {self.settings.ollama_base_url}: {exc}") from exc
        except Exception as exc:
            if "not found" in str(exc).lower() and "model" in str(exc).lower():
                raise LLMUnavailable(f"model {self.settings.llm_model} not available in Ollama") from exc
            raise
        if isinstance(result, dict):  # defensive: some versions return dicts
            result = LLMAnswer(**result)
        return result


class OllamaAnswerGeneratorV2:
    """V2 answer generator (answer_v2 prompt, LLMAnswerV2 schema).

    Uses the VLM model by default (``answer_model_v2`` unset): on the target
    machine Ollama keeps a single model loaded and a swap costs ~100 s. When
    ``answer_with_image`` is set, the photo is also given to the model (Cahier:
    "le VLM reçoit les 5 meilleurs éléments et la photo").
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.model = self.settings.answer_model_v2 or self.settings.vlm_model          # photo questions
        self.text_model = getattr(self.settings, "answer_model_text", None) or self.model  # text questions
        self.model_name = f"ollama:{self.model}" if self.text_model == self.model else             f"ollama:{self.model} (photo) / {self.text_model} (texte)"
        self._chains: dict[str, object] = {}

    def _structured(self, model: str | None = None):
        model = model or self.model
        if model not in self._chains:
            from langchain_ollama import ChatOllama

            from autodoc.schemas import LLMAnswerV2

            llm = ChatOllama(
                model=model, base_url=self.settings.ollama_base_url, temperature=0,
                num_ctx=self.settings.answer_num_ctx_v2, keep_alive=self.settings.vlm_keep_alive,
                client_kwargs={"timeout": self.settings.vlm_timeout_s},
            )
            self._chains[model] = llm.with_structured_output(LLMAnswerV2, method="json_schema")
        return self._chains[model]

    def generate(self, prompt: VersionedPrompt, variables: dict, image_jpeg: bytes | None = None):
        import base64

        from langchain_core.messages import HumanMessage

        from autodoc.schemas import LLMAnswerV2

        messages = prompt.template.format_messages(**variables)
        if image_jpeg is not None and self.settings.answer_with_image:
            last = messages[-1]
            b64 = base64.b64encode(image_jpeg).decode()
            messages[-1] = HumanMessage(content=[{"type": "text", "text": last.content},
                                                 {"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"}])
        model = self.model if image_jpeg is not None else self.text_model
        try:
            result = self._structured(model).invoke(messages)
        except (httpx.ConnectError, ConnectionError) as exc:
            raise LLMUnavailable(f"Ollama unreachable at {self.settings.ollama_base_url}: {exc}") from exc
        return LLMAnswerV2(**result) if isinstance(result, dict) else result
