"""BGE-M3 dense embeddings (1024 dims, multilingual) via sentence-transformers.

``Embedder`` is a small protocol so V2 can add an image encoder (CLIP) next to
it and tests can plug a deterministic encoder when they only exercise the
plumbing (the real BGE-M3 model is covered by its own test).
"""

from __future__ import annotations

import logging
import threading
from typing import Protocol, Sequence

import numpy as np

from autodoc.config import Settings, get_settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class BGEM3Embedder:
    """Dense BGE-M3 encoder. Vectors are L2-normalised (cosine == dot)."""

    dim = 1024

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.name = self.settings.embedding_model
        self._model = None
        self._lock = threading.Lock()

    def _device(self) -> str:
        dev = self.settings.embedding_device
        if dev != "auto":
            return dev
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    device = self._device()
                    log.info("loading %s on %s", self.name, device)
                    m = SentenceTransformer(self.name, device=device)
                    m.max_seq_length = self.settings.embedding_max_seq_length
                    get_dim = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
                    if get_dim() != self.dim:
                        raise RuntimeError(f"{self.name} has dim {get_dim()}, expected {self.dim}")
                    self._model = m
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(
            list(texts),
            batch_size=self.settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_default: BGEM3Embedder | None = None
_default_lock = threading.Lock()


def get_embedder() -> BGEM3Embedder:
    global _default
    with _default_lock:
        if _default is None:
            _default = BGEM3Embedder()
        return _default


class ClipEmbedder:
    """CLIP ViT-B/32 image encoder + its multilingual text encoder (512-d, shared space).

    * images (manual figures, user photos)  -> clip-ViT-B-32
    * French text queries                  -> clip-ViT-B-32-multilingual-v1
      (distilled to map text into the same space as the image encoder)
    """

    dim = 512

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.name = f"{self.settings.clip_image_model}+{self.settings.clip_text_model}"
        self._img = None
        self._txt = None
        self._lock = threading.Lock()

    def _load(self, which: str):
        from sentence_transformers import SentenceTransformer

        with self._lock:
            if which == "img" and self._img is None:
                log.info("loading %s", self.settings.clip_image_model)
                self._img = SentenceTransformer(self.settings.clip_image_model, device=self.settings.clip_device)
            if which == "txt" and self._txt is None:
                log.info("loading %s", self.settings.clip_text_model)
                self._txt = SentenceTransformer(self.settings.clip_text_model, device=self.settings.clip_device)
        return self._img if which == "img" else self._txt

    def embed_images(self, images: Sequence) -> list[list[float]]:
        if not images:
            return []
        vecs = self._load("img").encode(list(images), batch_size=32, normalize_embeddings=True,
                                        show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._load("txt").encode(list(texts), batch_size=32, normalize_embeddings=True,
                                        show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32).tolist()


_clip: ClipEmbedder | None = None


def get_clip() -> ClipEmbedder:
    global _clip
    with _default_lock:
        if _clip is None:
            _clip = ClipEmbedder()
        return _clip
