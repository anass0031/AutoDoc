"""Visual analysis with an open-weight VLM (Qwen2.5-VL served by Ollama).

Model selection was benchmarked on the target machine (RTX 3060 Laptop 6 GB),
see docs/V2_MODEL_BENCHMARK.md: Ollama runs Qwen2.5-VL on CPU there; the 3B
model at 512 px is the only configuration close to the 60 s budget.

The output is a :class:`VisualAnalysis` (JSON schema constrained) holding
*observations* only; meanings come from the manuals, never from the VLM.
"""

from __future__ import annotations

import base64
import logging
from typing import Protocol

import httpx
import yaml
from langchain_core.messages import HumanMessage, SystemMessage

from autodoc.config import Settings, get_settings
from autodoc.rag.llm import LLMUnavailable
from autodoc.rag.prompts import sanitize_untrusted
from autodoc.schemas import VisualAnalysis

log = logging.getLogger(__name__)


class VisualAnalyzer(Protocol):
    model_name: str
    prompt_version: str

    def analyze(self, jpeg: bytes, question: str) -> VisualAnalysis: ...


class OllamaVisualAnalyzer:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.model_name = f"ollama:{self.settings.vlm_model}"
        data = yaml.safe_load((self.settings.prompts_dir / f"{self.settings.visual_prompt}.yaml").read_text(encoding="utf-8"))
        self.prompt_version = data.get("version", self.settings.visual_prompt)
        self._system = data["system"]
        self._human = data["human"]
        self._chain = None

    def _structured(self):
        if self._chain is None:
            from langchain_ollama import ChatOllama

            llm = ChatOllama(
                model=self.settings.vlm_model, base_url=self.settings.ollama_base_url, temperature=0,
                num_ctx=self.settings.vlm_num_ctx, keep_alive=self.settings.vlm_keep_alive,
                num_predict=self.settings.vlm_num_predict, repeat_penalty=self.settings.vlm_repeat_penalty,
                client_kwargs={"timeout": self.settings.vlm_timeout_s},
            )
            self._chain = llm.with_structured_output(VisualAnalysis, method="json_schema")
        return self._chain

    def is_available(self) -> bool:
        try:
            r = httpx.get(f"{self.settings.ollama_base_url}/api/tags", timeout=2.0)
            return self.settings.vlm_model in {m.get("name") for m in r.json().get("models", [])}
        except Exception:
            return False

    def analyze(self, jpeg: bytes, question: str) -> VisualAnalysis:
        b64 = base64.b64encode(jpeg).decode()
        messages = [
            SystemMessage(content=self._system),
            HumanMessage(content=[
                {"type": "text", "text": self._human.format(question=sanitize_untrusted(question)[:500])},
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"},
            ]),
        ]
        try:
            result = self._structured().invoke(messages)
        except (httpx.ConnectError, ConnectionError) as exc:
            raise LLMUnavailable(f"Ollama unreachable: {exc}") from exc
        if isinstance(result, dict):
            result = VisualAnalysis(**result)
        return result
