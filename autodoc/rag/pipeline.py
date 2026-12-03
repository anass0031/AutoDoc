"""The V1 RAG pipeline.

    question -> access groups -> vehicle resolution -> filtered retrieval (Qdrant)
             -> relevance gate (abstain) -> versioned prompt -> LLM (JSON schema)
             -> validation (citations / status) -> AnswerResponse

Only metadata is logged (user, status, number of citations, latency), never the
question or the answer text (Cahier des charges §5.2).
"""

from __future__ import annotations

import logging
import time

from autodoc.config import Settings, get_settings
from autodoc.embeddings import Embedder
from autodoc.rag.llm import AnswerGenerator
from autodoc.rag.prompts import format_sources, load_prompt
from autodoc.rag.retriever import AutoDocRetriever, from_document
from autodoc.rag.validation import NO_SOURCE_MESSAGE, validate_answer
from autodoc.rag.vehicle import resolve_vehicle
from autodoc.registry import DocumentRegistry
from autodoc.schemas import AnswerResponse, AskRequest, DocumentStatus, RetrievedChunk, User, Versions
from autodoc.security import can_read
from autodoc.vectorstore import QdrantStore

log = logging.getLogger("autodoc.rag")

MAX_MODEL_CALLS = 6  # Cahier des charges §5.1 — V1 uses exactly one call per question.


class RAGPipeline:
    def __init__(self, store: QdrantStore, embedder: Embedder, generator: AnswerGenerator,
                 registry: DocumentRegistry, settings: Settings | None = None, reranker=None):
        from autodoc.rerank import NoReranker

        self.store = store
        self.embedder = embedder
        self.generator = generator
        self.registry = registry
        self.settings = settings or get_settings()
        self.reranker = reranker or NoReranker()
        self.prompt = load_prompt(self.settings.prompts_dir, self.settings.answer_prompt)

    def versions(self) -> Versions:
        from autodoc.rerank import reranker_label

        return Versions(
            model=self.generator.model_name, prompt=self.prompt.version, reranker=reranker_label(self.reranker),
            index=self.settings.index_version, embedding=self.settings.embedding_model,
        )

    def readable_vehicle_tags(self, user: User) -> list[str]:
        return sorted({
            t for d in self.registry.list()
            if d.status == DocumentStatus.indexed and can_read(user, d) for t in d.vehicle_tags
        })

    def retrieve(self, req: AskRequest, user: User) -> tuple[list[RetrievedChunk], str | None, list[str]]:
        """Return (candidates, vehicle label, unknown models named in the question)."""
        vehicle = resolve_vehicle(req.question, self.readable_vehicle_tags(user), req.vehicle_model,
                                  req.vehicle_brand)
        if vehicle.unknown_models and not vehicle.tags:
            return [], vehicle.label, vehicle.unknown_models
        retriever = AutoDocRetriever(
            store=self.store, embedder=self.embedder, groups=user.groups, k=self.settings.retrieval_top_k,
            vehicle_tags=vehicle.tags or None,
            vehicle_brand=(vehicle.brand.capitalize() if vehicle.brand and not vehicle.tags else None),
        )
        docs = retriever.invoke(req.question)
        return [from_document(d) for d in docs], vehicle.label, []

    def answer(self, req: AskRequest, user: User) -> AnswerResponse:
        t0 = time.perf_counter()
        versions = self.versions()
        candidates, vehicle_label, unknown = self.retrieve(req, user)

        if unknown:
            resp = AnswerResponse(
                status="no_source", answer=NO_SOURCE_MESSAGE, versions=versions, vehicle_filter=vehicle_label,
                uncertainties=[f"Aucune notice accessible pour : {', '.join(unknown)}."],
            )
        elif not candidates or candidates[0].score < self.settings.min_relevance_score:
            best = f"{candidates[0].score:.2f}" if candidates else "aucun résultat"
            resp = AnswerResponse(
                status="no_source", answer=NO_SOURCE_MESSAGE, versions=versions, vehicle_filter=vehicle_label,
                uncertainties=[f"Aucun extrait suffisamment pertinent (meilleur score {best}, "
                               f"seuil {self.settings.min_relevance_score})."],
            )
        else:
            reranked = self.reranker.rerank(req.question, candidates[: self.settings.rerank_top_k])
            passages = reranked[: req.top_n or self.settings.context_top_n]
            raw = self.generator.generate(self.prompt, {
                "sources": format_sources(passages),
                "question": req.question,
                "vehicle": vehicle_label or "non précisé",
            })
            resp = validate_answer(raw, passages, versions, vehicle_filter=vehicle_label)

        resp.latency_ms = int((time.perf_counter() - t0) * 1000)
        log.info("ask user=%s status=%s citations=%d candidates=%d latency_ms=%d",
                 user.user_id, resp.status, len(resp.citations), len(candidates), resp.latency_ms)
        return resp


def build_default_pipeline(settings: Settings | None = None, reranker=None) -> RAGPipeline:
    from autodoc.embeddings import get_embedder
    from autodoc.rag.llm import OllamaAnswerGenerator
    from autodoc.rerank import build_reranker

    s = settings or get_settings()
    return RAGPipeline(QdrantStore(s), get_embedder(), OllamaAnswerGenerator(s), DocumentRegistry(s.registry_path), s,
                       reranker=reranker if reranker is not None else build_reranker(s))
