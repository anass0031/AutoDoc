"""AutoDoc REST API (V1 text RAG, V2 multimodal RAG, V2.1 reranker, V3/V4 agent + MCP + approvals).

    uvicorn autodoc.api.main:app --port 8000

Authentication: ``Authorization: Bearer <token>`` (tokens from
scripts/create_users.py). Every document-facing route re-checks the user's
access groups server-side.
"""

# No `from __future__ import annotations` here: FastAPI must resolve the
# Annotated[..., Depends(local_function)] hints at definition time.
import logging
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ValidationError

from autodoc import __version__
from autodoc.api.services import Services
from autodoc.config import resolve_project_path
from autodoc.rag.llm import LLMUnavailable
from autodoc.rendering import render_page_png
from autodoc.schemas import (
    AnswerResponse, AskRequest, DocumentMetadata, DocumentRecord, DocumentStatus, EquipmentType, Figure,
    MultimodalAnswer, User,
)
from autodoc.vision.image_input import InvalidImage
from autodoc.security import can_read

log = logging.getLogger("autodoc.api")
_bearer = HTTPBearer(auto_error=False)


class HealthResponse(BaseModel):
    status: str
    version: str
    qdrant_mode: str
    qdrant_collection: str
    indexed_points: int | None
    documents: int
    llm_model: str
    llm_available: bool
    users_configured: int
    figures_collection: str | None = None
    indexed_figures: int | None = None
    vlm_model: str | None = None
    vlm_available: bool | None = None
    reranker: str | None = None


class MeResponse(BaseModel):
    user_id: str
    display_name: str
    role: str
    groups: list[str]


class VehiclesResponse(BaseModel):
    models: list[str]
    tags: list[str]


class IngestAccepted(BaseModel):
    document_id: str
    status: DocumentStatus
    detail: str


def create_app(services: Services | None = None, *, warmup: bool = False) -> FastAPI:
    state: dict[str, Services] = {}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if warmup:  # load BGE-M3 in the background so the first question is not slowed down
            def _warm() -> None:
                try:
                    svc().embedder.embed_query("warmup")
                except Exception as exc:
                    log.warning("embedder warmup failed: %s", exc)

            threading.Thread(target=_warm, daemon=True).start()
        yield
        if "s" in state:
            state["s"].store.close()

    app = FastAPI(title="AutoDoc API", version=__version__, lifespan=lifespan,
                  description="Assistant documentaire Dacia / Renault — V1 (RAG textuel) + V2 (RAG multimodal)")

    def svc() -> Services:
        with lock:
            if "s" not in state:
                state["s"] = services or Services.build()
            return state["s"]

    app.state.get_services = svc

    # ----------------------------------------------------------- dependencies
    def current_user(creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
                     x_bot_secret: Annotated[str | None, Header()] = None,
                     x_telegram_user_id: Annotated[str | None, Header()] = None) -> User:
        s_ = svc()
        if x_bot_secret is not None or x_telegram_user_id is not None:
            # Telegram bot: shared secret + Telegram id linked to an application user (no bypass)
            user = s_.auth.authenticate_bot(x_bot_secret, s_.settings.bot_secret, x_telegram_user_id)
        else:
            user = s_.auth.authenticate(creds.credentials if creds else None)
        if user is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing token",
                                headers={"WWW-Authenticate": "Bearer"})
        return user

    def manager(user: Annotated[User, Depends(current_user)]) -> User:
        if not user.can_manage_documents:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "reserved to the chef d'atelier role")
        return user

    def readable_doc(document_id: str, user: User) -> DocumentRecord:
        rec = svc().registry.get(document_id)
        # Same 404 whether the document does not exist or is not readable: no existence leak.
        if rec is None or not can_read(user, rec):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
        return rec

    from autodoc.ratelimit import RateLimited

    @app.exception_handler(RateLimited)
    async def _limited(_: Request, exc: RateLimited):
        return JSONResponse(status_code=429, content={"detail": str(exc)})

    def rate_limit(user: User, family: str) -> None:
        svc().rate_limiter.check(user.user_id, family)

    @app.exception_handler(LLMUnavailable)
    async def _llm_down(_: Request, exc: LLMUnavailable):
        return JSONResponse(status_code=503, content={"detail": f"LLM unavailable: {exc}"})

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        s = svc()
        try:
            points = s.store.count()
            ok = True
        except Exception as exc:
            log.warning("qdrant health check failed: %s", exc)
            points, ok = None, False
        llm_ok = bool(getattr(s.generator, "is_available", lambda: True)())
        vlm_ok = bool(getattr(s.analyzer, "is_available", lambda: True)())
        try:
            figs = s.figures.count()
        except Exception:
            figs = None
        return HealthResponse(
            status="ok" if ok and (llm_ok or vlm_ok) else "degraded", version=__version__, qdrant_mode=s.store.mode,
            qdrant_collection=s.store.collection, indexed_points=points, documents=len(s.registry.list()),
            llm_model=s.generator.model_name, llm_available=llm_ok, users_configured=len(s.auth),
            figures_collection=s.figures.collection, indexed_figures=figs,
            vlm_model=s.analyzer.model_name, vlm_available=vlm_ok,
            reranker=f"{s.rag.reranker.name}:{s.rag.reranker.version}" if s.rag.reranker.name != "none" else "none",
        )

    @app.get("/me", response_model=MeResponse, tags=["auth"])
    def me(user: Annotated[User, Depends(current_user)]) -> MeResponse:
        return MeResponse(**user.model_dump())

    @app.get("/documents", response_model=list[DocumentRecord], tags=["documents"])
    def list_documents(user: Annotated[User, Depends(current_user)]) -> list[DocumentRecord]:
        return [d for d in svc().registry.list() if can_read(user, d)]

    @app.get("/documents/{document_id}", response_model=DocumentRecord, tags=["documents"])
    def get_document(document_id: str, user: Annotated[User, Depends(current_user)]) -> DocumentRecord:
        return readable_doc(document_id, user)

    @app.get("/vehicles", response_model=VehiclesResponse, tags=["documents"])
    def vehicles(user: Annotated[User, Depends(current_user)]) -> VehiclesResponse:
        docs = [d for d in svc().registry.list() if can_read(user, d) and d.status == DocumentStatus.indexed]
        return VehiclesResponse(models=sorted({d.vehicle_model for d in docs}),
                                tags=sorted({t for d in docs for t in d.vehicle_tags}))

    @app.post("/documents/upload", response_model=DocumentRecord, status_code=201, tags=["documents"])
    async def upload_document(
        user: Annotated[User, Depends(manager)],
        file: Annotated[UploadFile, File(description="PDF manual")],
        document_id: Annotated[str, Form()],
        document_name: Annotated[str, Form()],
        vehicle_brand: Annotated[str, Form()],
        vehicle_model: Annotated[str, Form()],
        equipment_type: Annotated[EquipmentType, Form()],
        access_permissions: Annotated[str, Form(description="comma-separated groups, e.g. vp or vp,vu")],
        vehicle_year: Annotated[int | None, Form()] = None,
        document_version: Annotated[str | None, Form()] = None,
        vehicle_tags: Annotated[str | None, Form(description="comma-separated")] = None,
        source_url: Annotated[str | None, Form()] = None,
    ) -> DocumentRecord:
        s = svc()
        try:
            meta = DocumentMetadata(
                document_id=document_id, document_name=document_name, vehicle_brand=vehicle_brand,
                vehicle_model=vehicle_model, vehicle_year=vehicle_year, document_version=document_version,
                equipment_type=equipment_type, source_url=source_url,
                access_permissions=[g for g in access_permissions.split(",")],
                vehicle_tags=[t for t in (vehicle_tags or "").split(",") if t.strip()],
            )
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        limit = s.settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"file larger than {s.settings.max_upload_mb} MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, "only PDF files are accepted")
        s.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        target = s.settings.uploads_dir / f"{meta.document_id}.pdf"
        existing = s.registry.get(meta.document_id)
        if existing and resolve_project_path(existing.file_name).resolve() != target.resolve():
            raise HTTPException(409, "document_id already used by a reference manual")
        target.write_bytes(data)
        try:
            from autodoc.ingestion.pdf_extractor import page_count

            pages = page_count(target)
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(422, f"unreadable PDF: {exc}") from exc
        rec = s.ingestion.register(target, meta)
        rec = s.registry.upsert(rec.model_copy(update={"page_count": pages}))
        log.info("upload user=%s document=%s pages=%d", user.user_id, meta.document_id, pages)
        return rec

    @app.post("/documents/{document_id}/ingest", response_model=IngestAccepted, status_code=202, tags=["documents"])
    def ingest_document(document_id: str, background: BackgroundTasks,
                        user: Annotated[User, Depends(manager)], force: bool = False) -> IngestAccepted:
        s = svc()
        rec = readable_doc(document_id, user)
        if rec.status == DocumentStatus.indexing:
            raise HTTPException(409, "ingestion already running")
        s.registry.set_status(document_id, DocumentStatus.indexing, error=None)

        def run() -> None:
            try:
                s.ingestion.ingest(document_id, force=force)
            except Exception:
                return  # status=failed and error already recorded by the service
            try:
                s.figure_ingestion.ingest(document_id)  # V2: figures & pictograms
            except Exception as exc:
                log.warning("figure ingestion failed for %s: %s", document_id, exc)
                s.registry.set_status(document_id, DocumentStatus.indexed, error=f"figures: {str(exc)[:300]}")

        background.add_task(run)
        return IngestAccepted(document_id=document_id, status=DocumentStatus.indexing,
                              detail="ingestion started; poll GET /documents/{id}")

    @app.delete("/documents/{document_id}", status_code=204, tags=["documents"])
    def delete_document(document_id: str, user: Annotated[User, Depends(manager)]) -> Response:
        readable_doc(document_id, user)
        svc().figure_ingestion.delete(document_id)
        svc().ingestion.delete(document_id, remove_file=True)
        log.info("delete user=%s document=%s", user.user_id, document_id)
        return Response(status_code=204)

    @app.get("/documents/{document_id}/pages/{page}/image", tags=["documents"],
             responses={200: {"content": {"image/png": {}}}})
    def page_image(document_id: str, page: int, user: Annotated[User, Depends(current_user)],
                   element_id: str | None = None, zoom: float = 1.6) -> Response:
        rec = readable_doc(document_id, user)
        highlight = None
        if element_id:
            if not re.fullmatch(rf"{re.escape(document_id)}:p{page}:c\d+", element_id):
                raise HTTPException(422, "element_id does not belong to this page")
            chunk = svc().store.get_chunk(element_id)
            if chunk is None or chunk.document_id != document_id:
                raise HTTPException(404, "element not found")
            highlight = chunk.bbox
        try:
            png = render_page_png(resolve_project_path(rec.file_name), page, highlight, zoom=max(0.5, min(zoom, 3.0)))
        except IndexError as exc:
            raise HTTPException(404, str(exc)) from exc
        return Response(content=png, media_type="image/png")

    @app.post("/ask", response_model=AnswerResponse, tags=["rag"])
    def ask(req: AskRequest, user: Annotated[User, Depends(current_user)]) -> AnswerResponse:
        rate_limit(user, "ask")
        return svc().rag.answer(req, user)

    # ------------------------------------------------------------------- V2
    @app.post("/v2/ask", response_model=MultimodalAnswer, tags=["rag"])
    async def ask_v2(
        user: Annotated[User, Depends(current_user)],
        question: Annotated[str, Form(min_length=3, max_length=2000)],
        vehicle_model: Annotated[str | None, Form(max_length=60)] = None,
        image: Annotated[UploadFile | None, File(description="photo JPEG/PNG/WebP, 8 MB max")] = None,
    ) -> MultimodalAnswer:
        from starlette.concurrency import run_in_threadpool

        s = svc()
        rate_limit(user, "ask")
        data = None
        if image is not None and image.filename:
            limit = s.settings.max_image_mb * 1024 * 1024
            data = await image.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, f"image larger than {s.settings.max_image_mb} MB")
        req = AskRequest(question=question, vehicle_model=vehicle_model or None)
        try:
            return await run_in_threadpool(s.multimodal.answer, req, user, data)
        except InvalidImage as exc:
            raise HTTPException(422, f"invalid image: {exc}") from exc

    def readable_figure(element_id: str, user: User) -> Figure:
        fig = svc().figures.get(element_id)
        if fig is None or not (set(user.groups) & set(fig.access_permissions)):
            raise HTTPException(404, "figure not found")
        return fig

    @app.get("/figures/{element_id}", response_model=Figure, tags=["figures"])
    def get_figure(element_id: str, user: Annotated[User, Depends(current_user)]) -> Figure:
        return readable_figure(element_id, user)

    @app.get("/figures/{element_id}/image", tags=["figures"], responses={200: {"content": {"image/png": {}}}})
    def figure_image(element_id: str, user: Annotated[User, Depends(current_user)]) -> Response:
        fig = readable_figure(element_id, user)
        return Response(content=svc().objects.get(fig.image_key), media_type="image/png")

    @app.get("/documents/{document_id}/pages/{page}/figures", response_model=list[Figure], tags=["figures"])
    def page_figures(document_id: str, page: int, user: Annotated[User, Depends(current_user)]) -> list[Figure]:
        readable_doc(document_id, user)
        return svc().figures.list_page(document_id, page)

    # ------------------------------------------------------------- V3 / V4
    from autodoc.api.agent_routes import build_router

    app.include_router(build_router(svc, current_user, rate_limit))

    return app


def _default_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return create_app(warmup=True)


app = _default_app()
