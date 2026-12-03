"""Cross-encoder reranking (V2.1, promptV3 §3 and §6).

Three configurations, selected with ``AUTODOC_RERANKER``:

    none       A. baseline: vector retrieval (+ RRF) order is kept
    original   B. multilingual cross-encoder ``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`` as published
    finetuned  C. the same model adapted on AutoDoc triplets (models/reranker/finetuned/<version>)

The reranker reorders the top ``rerank_top_k`` candidates (20) and the pipelines keep the best
``context_top_n`` (5). Models are loaded once per (path, device) and shared by the text and
multimodal pipelines — no duplicated weights in memory.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from autodoc.config import PROJECT_ROOT, Settings, get_settings
from autodoc.ingestion.chunker import embedding_text
from autodoc.schemas import RetrievedChunk

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str          # "none" | "original" | "finetuned"
    version: str | None

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


@dataclass
class NoReranker:
    name: str = "none"
    version: str | None = None

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return list(candidates)


_MODELS: dict[tuple[str, str], object] = {}
_LOCK = threading.Lock()


def _load_cross_encoder(path: str, device: str, max_length: int):
    key = (path, device)
    with _LOCK:
        if key not in _MODELS:
            from sentence_transformers import CrossEncoder

            log.info("loading reranker %s on %s", path, device)
            _MODELS[key] = CrossEncoder(path, device=device, max_length=max_length)
        return _MODELS[key]


def passage_text(r: RetrievedChunk) -> str:
    return embedding_text(r.chunk)


class CrossEncoderReranker:
    def __init__(self, name: str, path: str, version: str, *, device: str = "cpu", max_length: int = 384,
                 batch_size: int = 16):
        self.name = name
        self.path = path
        self.version = version
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.last_latency_ms: float | None = None

    @property
    def model(self):
        return _load_cross_encoder(self.path, self.device, self.max_length)

    def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        out = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size,
                                 show_progress_bar=False, convert_to_numpy=True)
        return [float(x) for x in out]

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        t0 = time.perf_counter()
        scores = self.scores(query, [passage_text(c) for c in candidates])
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        ranked = sorted(zip(candidates, scores), key=lambda cs: -cs[1])
        return [RetrievedChunk(chunk=c.chunk, score=round(s, 5)) for c, s in ranked]


def finetuned_dir(settings: Settings) -> Path:
    p = Path(settings.reranker_finetuned_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def current_finetuned(settings: Settings) -> tuple[Path, str] | None:
    """Resolve models/reranker/finetuned/current -> (model dir, version)."""
    base = finetuned_dir(settings)
    pointer = base / "CURRENT"
    if not pointer.exists():
        return None
    version = pointer.read_text(encoding="utf-8").strip()
    path = base / version
    return (path, version) if (path / "config.json").exists() else None


def build_reranker(settings: Settings | None = None, name: str | None = None) -> Reranker:
    s = settings or get_settings()
    name = (name or s.reranker).lower()
    if name == "none":
        return NoReranker()
    if name == "original":
        return CrossEncoderReranker("original", s.reranker_original_model, "published", device=s.reranker_device,
                                    max_length=s.reranker_max_length)
    if name == "finetuned":
        found = current_finetuned(s)
        if found is None:
            raise RuntimeError("no fine-tuned reranker found: run `python -m finetune.train` "
                               f"(expected {finetuned_dir(s) / 'CURRENT'})")
        path, version = found
        meta = path / "autodoc_reranker.json"
        if meta.exists():
            version = json.loads(meta.read_text(encoding="utf-8")).get("version", version)
        return CrossEncoderReranker("finetuned", str(path), version, device=s.reranker_device,
                                    max_length=s.reranker_max_length)
    raise ValueError(f"unknown reranker {name!r} (none | original | finetuned)")


def reranker_label(r: Reranker) -> str | None:
    return None if r.name == "none" else f"{r.name}:{r.version}"
