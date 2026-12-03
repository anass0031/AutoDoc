"""Candidate lists for ranking evaluation: BGE-M3 top-k within the split's manuals.

The same cached candidates are used for validation during training and for the final comparison,
so the three configurations (none / original / fine-tuned) rerank exactly the same lists.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from autodoc.ingestion.chunker import embedding_text
from autodoc.schemas import Chunk

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "reranker" / "candidates"


def build_candidates(examples: list[dict], docs: list[str], k: int = 20) -> list[dict]:
    """For each example: BGE-M3 top-k chunks among ``docs`` with a binary relevance label."""
    from qdrant_client import models

    from autodoc.config import get_settings
    from autodoc.embeddings import get_embedder
    from autodoc.vectorstore import QdrantStore

    key = hashlib.sha1(json.dumps([[e["id"] for e in examples], sorted(docs), k]).encode()).hexdigest()[:12]
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    s = get_settings()
    store = QdrantStore(s)
    emb = get_embedder()
    flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=sorted(docs)))])
    vecs = emb.embed_documents([e["question"] for e in examples])
    out = []
    for e, v in zip(examples, vecs):
        pts = store.client.query_points(store.collection, query=v, query_filter=flt, limit=k, with_payload=True).points
        cands = []
        for p in pts:
            c = Chunk(**p.payload)
            cands.append({"element_id": c.element_id, "text": embedding_text(c), "bge": float(p.score),
                          "relevant": int(c.document_id == e["document_id"] and c.page_number == e["page_number"])})
        out.append({"id": e["id"], "question": e["question"], "document_id": e["document_id"],
                    "page_number": e["page_number"], "candidates": cands})
    store.close()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out
