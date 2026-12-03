"""Qdrant vector store for text chunks.

Access control (EF-06) is enforced *inside* the Qdrant query: the user's groups
become a mandatory payload filter, so passages outside those groups are never
returned to the application at all, not filtered out afterwards.
"""

from __future__ import annotations

import logging
import threading
from typing import Iterable

from qdrant_client import QdrantClient, models

from autodoc.config import Settings, get_settings
from autodoc.schemas import Chunk, RetrievedChunk

log = logging.getLogger(__name__)

_INDEXED_FIELDS = {
    "document_id": models.PayloadSchemaType.KEYWORD,
    "access_permissions": models.PayloadSchemaType.KEYWORD,
    "vehicle_model": models.PayloadSchemaType.KEYWORD,
    "vehicle_tags": models.PayloadSchemaType.KEYWORD,
    "element_id": models.PayloadSchemaType.KEYWORD,
    "vehicle_brand": models.PayloadSchemaType.KEYWORD,
    "equipment_type": models.PayloadSchemaType.KEYWORD,
    "page_number": models.PayloadSchemaType.INTEGER,
}


class AccessDenied(Exception):
    pass


class _SerializedClient:
    """Serialises calls to an embedded (local-file) Qdrant client.

    The embedded engine is not designed for concurrent access, while the API
    serves requests from a thread pool and runs ingestion in the background.
    """

    def __init__(self, client: QdrantClient):
        self._client = client
        self._lock = threading.RLock()

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def locked(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)

        return locked


def build_filter(
    groups: list[str],
    *,
    vehicle_tags: list[str] | None = None,
    vehicle_brand: str | None = None,
    document_id: str | None = None,
) -> models.Filter:
    """Mandatory group filter + optional vehicle / document restrictions."""
    if not groups:
        raise AccessDenied("user has no access group")
    must: list[models.Condition] = [
        models.FieldCondition(key="access_permissions", match=models.MatchAny(any=sorted(groups)))
    ]
    if vehicle_tags:
        must.append(models.FieldCondition(key="vehicle_tags", match=models.MatchAny(any=vehicle_tags)))
    if vehicle_brand:
        must.append(models.FieldCondition(key="vehicle_brand", match=models.MatchValue(value=vehicle_brand)))
    if document_id:
        must.append(models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)))
    return models.Filter(must=must)


class QdrantStore:
    def __init__(self, settings: Settings | None = None, client: QdrantClient | None = None, dim: int = 1024):
        self.settings = settings or get_settings()
        self.collection = self.settings.qdrant_collection
        self.dim = dim
        if client is not None:
            self.client = client
        elif self.settings.qdrant_url:
            self.client = QdrantClient(url=self.settings.qdrant_url, api_key=self.settings.qdrant_api_key, timeout=30)
        else:
            self.settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = _SerializedClient(QdrantClient(path=str(self.settings.qdrant_path)))
        self._ensured = False
        self._lock = threading.Lock()

    @property
    def mode(self) -> str:
        return "server" if self.settings.qdrant_url else "embedded"

    def ensure_collection(self) -> None:
        if self._ensured:
            return
        with self._lock:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
                )
                for key, schema in _INDEXED_FIELDS.items():
                    try:
                        self.client.create_payload_index(self.collection, field_name=key, field_schema=schema)
                    except Exception:  # embedded mode ignores payload indexes
                        pass
            self._ensured = True

    # ------------------------------------------------------------------ write
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch: int = 128) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks / vectors length mismatch")
        self.ensure_collection()
        for i in range(0, len(chunks), batch):
            points = [
                models.PointStruct(id=c.chunk_id, vector=v, payload=c.model_dump(mode="json"))
                for c, v in zip(chunks[i : i + batch], vectors[i : i + batch])
            ]
            self.client.upsert(self.collection, points=points, wait=True)
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        self.ensure_collection()
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
                )
            ),
            wait=True,
        )

    # ------------------------------------------------------------------- read
    def search(
        self,
        vector: list[float],
        groups: list[str],
        *,
        limit: int = 20,
        vehicle_tags: list[str] | None = None,
        vehicle_brand: str | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        self.ensure_collection()
        flt = build_filter(groups, vehicle_tags=vehicle_tags, vehicle_brand=vehicle_brand, document_id=document_id)
        res = self.client.query_points(
            self.collection, query=vector, query_filter=flt, limit=limit, with_payload=True
        )
        return [RetrievedChunk(chunk=Chunk(**p.payload), score=float(p.score)) for p in res.points]

    def count(self, document_id: str | None = None) -> int:
        self.ensure_collection()
        flt = None
        if document_id:
            flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def get_chunk(self, element_id: str) -> Chunk | None:
        self.ensure_collection()
        pts, _ = self.client.scroll(
            self.collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="element_id", match=models.MatchValue(value=element_id))]
            ),
            limit=1,
            with_payload=True,
        )
        return Chunk(**pts[0].payload) if pts else None

    def chunks_on_page(self, document_id: str, page: int) -> list[Chunk]:
        self.ensure_collection()
        pts, _ = self.client.scroll(self.collection, scroll_filter=models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            models.FieldCondition(key="page_number", match=models.MatchValue(value=page))]),
            limit=50, with_payload=True)
        return sorted((Chunk(**p.payload) for p in pts), key=lambda c: c.element_id)

    def iter_document(self, document_id: str) -> Iterable[Chunk]:
        self.ensure_collection()
        offset = None
        flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])
        while True:
            pts, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=256, offset=offset, with_payload=True)
            for p in pts:
                yield Chunk(**p.payload)
            if offset is None:
                break

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass
