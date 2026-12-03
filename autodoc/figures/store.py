"""Qdrant collection of figures / pictograms (``autodoc_v2_figures``).

Each point carries two named vectors:
* ``image``   — CLIP ViT-B/32 embedding of the rendered element (photo -> figure search);
* ``caption`` — BGE-M3 embedding of its caption (text -> figure search; measured to be far
  more discriminative than CLIP's text encoder on abstract pictograms).
Access control is the same as for text: a mandatory group filter inside the query.
"""

from __future__ import annotations

from qdrant_client import models

from autodoc.schemas import Figure, RetrievedFigure
from autodoc.vectorstore import build_filter

IMAGE_VEC = "image"
CAPTION_VEC = "caption"


class FigureStore:
    def __init__(self, client, collection: str, image_dim: int = 512, caption_dim: int = 1024):
        self.client = client            # shared with the text store (embedded Qdrant = one client per path)
        self.collection = collection
        self.image_dim = image_dim
        self.caption_dim = caption_dim
        self._ensured = False

    def ensure_collection(self) -> None:
        if self._ensured:
            return
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config={
                    IMAGE_VEC: models.VectorParams(size=self.image_dim, distance=models.Distance.COSINE),
                    CAPTION_VEC: models.VectorParams(size=self.caption_dim, distance=models.Distance.COSINE),
                },
            )
        self._ensured = True

    def upsert(self, figures: list[Figure], image_vecs: list[list[float]], caption_vecs: list[list[float]],
               batch: int = 128) -> int:
        if not (len(figures) == len(image_vecs) == len(caption_vecs)):
            raise ValueError("figures / vectors length mismatch")
        self.ensure_collection()
        for i in range(0, len(figures), batch):
            points = [
                models.PointStruct(id=f.figure_id, vector={IMAGE_VEC: iv, CAPTION_VEC: cv},
                                   payload=f.model_dump(mode="json"))
                for f, iv, cv in zip(figures[i:i + batch], image_vecs[i:i + batch], caption_vecs[i:i + batch])
            ]
            self.client.upsert(self.collection, points=points, wait=True)
        return len(figures)

    def delete_document(self, document_id: str) -> None:
        self.ensure_collection()
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])), wait=True)

    def search(self, vector: list[float], groups: list[str], *, using: str, limit: int = 10,
               vehicle_tags: list[str] | None = None, vehicle_brand: str | None = None,
               element_type: str | None = None) -> list[RetrievedFigure]:
        self.ensure_collection()
        flt = build_filter(groups, vehicle_tags=vehicle_tags, vehicle_brand=vehicle_brand)
        if element_type:
            flt.must.append(models.FieldCondition(key="element_type", match=models.MatchValue(value=element_type)))
        res = self.client.query_points(self.collection, query=vector, using=using, query_filter=flt,
                                       limit=limit, with_payload=True)
        via = "image_to_image" if using == IMAGE_VEC else "text_to_image"
        return [RetrievedFigure(figure=Figure(**p.payload), score=float(p.score), via=via) for p in res.points]

    def get(self, element_id: str) -> Figure | None:
        self.ensure_collection()
        pts, _ = self.client.scroll(self.collection, scroll_filter=models.Filter(must=[
            models.FieldCondition(key="element_id", match=models.MatchValue(value=element_id))]),
            limit=1, with_payload=True)
        return Figure(**pts[0].payload) if pts else None

    def count(self, document_id: str | None = None) -> int:
        self.ensure_collection()
        flt = None
        if document_id:
            flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def list_page(self, document_id: str, page: int) -> list[Figure]:
        self.ensure_collection()
        pts, _ = self.client.scroll(self.collection, scroll_filter=models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
            models.FieldCondition(key="page_number", match=models.MatchValue(value=page))]),
            limit=200, with_payload=True)
        return sorted((Figure(**p.payload) for p in pts), key=lambda f: f.element_id)
