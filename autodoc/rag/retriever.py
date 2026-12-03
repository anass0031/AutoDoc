"""LangChain retriever over the Qdrant index, with mandatory access filtering."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from autodoc.schemas import Chunk, RetrievedChunk


class AutoDocRetriever(BaseRetriever):
    """Retrieves passages a given user may read, optionally for one vehicle.

    ``groups`` is mandatory: it is turned into a Qdrant filter *before* the
    vector search (EF-06), so restricted passages never leave the database.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: Any
    embedder: Any
    groups: list[str]
    k: int = 20
    vehicle_tags: list[str] | None = None
    vehicle_brand: str | None = None

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        vector = self.embedder.embed_query(query)
        return self.store.search(
            vector, self.groups, limit=self.k,
            vehicle_tags=self.vehicle_tags, vehicle_brand=self.vehicle_brand,
        )

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [to_document(r) for r in self.retrieve(query)]


def to_document(r: RetrievedChunk) -> Document:
    return Document(page_content=r.chunk.text, metadata={**r.chunk.model_dump(), "score": r.score})


def from_document(doc: Document) -> RetrievedChunk:
    meta = dict(doc.metadata)
    score = float(meta.pop("score", 0.0))
    return RetrievedChunk(chunk=Chunk(**meta), score=score)
