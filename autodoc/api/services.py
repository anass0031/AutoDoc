"""Service container shared by the API routes (one instance per process)."""

from __future__ import annotations

from dataclasses import dataclass

from autodoc.config import Settings, get_settings
from autodoc.embeddings import Embedder
from autodoc.figures.pipeline import FigureIngestionService
from autodoc.figures.store import FigureStore
from autodoc.ingestion.pipeline import IngestionService
from autodoc.rag.llm import AnswerGenerator
from autodoc.rag.multimodal import MultimodalRAGPipeline
from autodoc.rag.pipeline import RAGPipeline
from autodoc.registry import DocumentRegistry
from autodoc.security import Authenticator
from autodoc.storage import LocalObjectStore, ObjectStore
from autodoc.vectorstore import QdrantStore


@dataclass
class Services:
    settings: Settings
    registry: DocumentRegistry
    store: QdrantStore
    embedder: Embedder
    generator: AnswerGenerator
    auth: Authenticator
    rag: RAGPipeline
    ingestion: IngestionService
    # V2
    figures: FigureStore
    objects: ObjectStore
    clip: object
    analyzer: object
    generator_v2: object
    multimodal: MultimodalRAGPipeline
    figure_ingestion: FigureIngestionService
    # V3/V4
    maintenance_sessions: object = None
    mcp: object = None
    agent: object = None
    rate_limiter: object = None

    @classmethod
    def build(cls, settings: Settings | None = None, *, embedder: Embedder | None = None,
              generator: AnswerGenerator | None = None, store: QdrantStore | None = None,
              auth: Authenticator | None = None, clip=None, analyzer=None, generator_v2=None,
              objects: ObjectStore | None = None, reranker=None, llm_factory=None, mcp_target=None) -> "Services":
        s = settings or get_settings()
        if embedder is None:
            from autodoc.embeddings import get_embedder

            embedder = get_embedder()
        if generator is None:
            from autodoc.rag.llm import OllamaAnswerGenerator

            generator = OllamaAnswerGenerator(s)
        if clip is None:
            from autodoc.embeddings import get_clip

            clip = get_clip()
        if analyzer is None:
            from autodoc.vision.vlm import OllamaVisualAnalyzer

            analyzer = OllamaVisualAnalyzer(s)
        if generator_v2 is None:
            from autodoc.rag.llm import OllamaAnswerGeneratorV2

            generator_v2 = OllamaAnswerGeneratorV2(s)
        registry = DocumentRegistry(s.registry_path)
        store = store or QdrantStore(s)
        figures = FigureStore(store.client, s.qdrant_figures_collection,
                              image_dim=getattr(clip, "dim", 512), caption_dim=getattr(embedder, "dim", 1024))
        if objects is None:
            from autodoc.storage import build_object_store

            objects = build_object_store(s)
        auth = auth or Authenticator.from_file(s.users_file)
        if reranker is None:
            from autodoc.rerank import build_reranker

            reranker = build_reranker(s)
        rag = RAGPipeline(store, embedder, generator, registry, s, reranker=reranker)
        multimodal = MultimodalRAGPipeline(rag, figures, clip, analyzer, generator_v2, s)

        # ---- V3/V4: maintenance service through MCP, agent, approvals, rate limits
        from autodoc.agent.graph import AgentDeps, make_llm_factory
        from autodoc.agent.service import AgentService
        from autodoc.maintenance.db import Vehicle, make_session_factory
        from autodoc.maintenance.seed import seed
        from autodoc.mcp_client import MaintenanceMCPClient
        from autodoc.ratelimit import RateLimiter
        from autodoc.signed_tokens import load_secret

        secret = load_secret(s.mcp_secret)
        seed(s.maintenance_db_url)
        sessions = make_session_factory(s.maintenance_db_url)
        if mcp_target is None:
            if s.mcp_url:
                mcp_target = s.mcp_url
            else:
                from autodoc.mcp_server.server import build_server

                mcp_target = build_server(s.maintenance_db_url, secret)   # in-process MCP server
        mcp = MaintenanceMCPClient(mcp_target, secret, timeout_s=s.mcp_timeout_s)

        def vehicle_group_of(plate):
            with sessions() as sess:
                v = sess.get(Vehicle, plate)
                return v.access_group if v else None

        deps = AgentDeps(multimodal=multimodal, mcp=mcp, secret=secret, settings=s,
                         llm_factory=llm_factory or make_llm_factory(s))
        agent = AgentService(deps, s.agent_db_path, vehicle_group_of=vehicle_group_of)
        limiter = RateLimiter({"ask": s.rate_limit_per_minute_ask, "agent": s.rate_limit_per_minute_agent})
        return cls(
            settings=s, registry=registry, store=store, embedder=embedder, generator=generator, auth=auth,
            rag=rag, ingestion=IngestionService(registry, store, embedder, s),
            figures=figures, objects=objects, clip=clip, analyzer=analyzer, generator_v2=generator_v2,
            multimodal=multimodal,
            figure_ingestion=FigureIngestionService(registry, figures, objects, clip, embedder, s),
            maintenance_sessions=sessions, mcp=mcp, agent=agent, rate_limiter=limiter,
        )
