"""Pydantic data contracts shared by ingestion, retrieval, API and frontend."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EquipmentType(str, Enum):
    """Vehicle family; also the default access group of a manual."""

    particulier = "particulier"   # véhicules particuliers (VP)
    utilitaire = "utilitaire"     # véhicules utilitaires (VU)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
class DocumentMetadata(BaseModel):
    document_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]{1,80}$")
    document_name: str = Field(min_length=1, max_length=200)
    vehicle_brand: str = Field(min_length=1, max_length=40)
    vehicle_model: str = Field(min_length=1, max_length=60)
    vehicle_tags: list[str] = Field(default_factory=list, description="lowercase vehicle names covered")
    vehicle_year: int | None = Field(default=None, ge=1990, le=2100)
    document_version: str | None = Field(default=None, max_length=40)
    equipment_type: EquipmentType
    access_permissions: list[str] = Field(min_length=1)
    source_url: str | None = None

    @field_validator("access_permissions")
    @classmethod
    def _norm_groups(cls, v: list[str]) -> list[str]:
        groups = sorted({g.strip().lower() for g in v if g.strip()})
        if not groups:
            raise ValueError("at least one access group is required")
        return groups

    @field_validator("vehicle_tags")
    @classmethod
    def _norm_tags(cls, v: list[str]) -> list[str]:
        return sorted({" ".join(t.lower().split()) for t in v if t.strip()})

    def model_post_init(self, __context) -> None:
        # The model name itself is always a tag (e.g. "duster 2" and "duster").
        base = " ".join(self.vehicle_model.lower().split())
        tags = set(self.vehicle_tags) | {base, base.split()[0]}
        object.__setattr__(self, "vehicle_tags", sorted(tags))


class DocumentStatus(str, Enum):
    uploaded = "uploaded"
    indexing = "indexing"
    indexed = "indexed"
    failed = "failed"


class DocumentRecord(DocumentMetadata):
    file_name: str
    file_sha256: str
    page_count: int | None = None
    chunk_count: int = 0
    ocr_pages: int = 0
    ocr_skipped_pages: int = 0
    figure_count: int = 0
    picto_count: int = 0
    status: DocumentStatus = DocumentStatus.uploaded
    error: str | None = None
    index_version: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------
class Chunk(BaseModel):
    """A passage of a manual, traceable to its page and position."""

    chunk_id: str               # deterministic UUID (Qdrant point id)
    element_id: str             # "<document_id>:p<page>:c<n>"
    document_id: str
    document_name: str
    document_version: str | None
    vehicle_brand: str
    vehicle_model: str
    vehicle_tags: list[str] = []
    vehicle_year: int | None
    equipment_type: str
    access_permissions: list[str]
    page_number: int            # 1-based PDF page
    printed_page: str | None    # page label printed in the manual, if detected
    section: str | None         # nearest heading
    text: str
    bbox: tuple[float, float, float, float]  # union of the source blocks (PDF points)
    content_hash: str
    ocr: bool = False


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
Role = Literal["mecanicien", "chef_atelier"]


class User(BaseModel):
    user_id: str
    display_name: str
    role: Role
    groups: list[str]
    telegram_ids: list[int] = []

    @property
    def can_manage_documents(self) -> bool:
        return self.role == "chef_atelier"


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    vehicle_model: str | None = Field(default=None, max_length=60)
    vehicle_brand: str | None = Field(default=None, max_length=40)
    top_n: int | None = Field(default=None, ge=1, le=10)


AnswerStatus = Literal["answered", "no_source", "needs_clarification"]


class Citation(BaseModel):
    ref: int                        # [n] marker used in the answer
    document_id: str
    document_name: str
    document_version: str | None = None
    page: int
    printed_page: str | None = None
    element_id: str
    element_type: Literal["text", "picto", "figure"] = "text"
    section: str | None = None
    excerpt: str
    score: float


class Versions(BaseModel):
    model: str
    prompt: str
    reranker: str | None = None
    index: str
    embedding: str


class AnswerResponse(BaseModel):
    """Structured answer (EF-12). Every citation points to a retrieved element."""

    status: AnswerStatus
    answer: str
    citations: list[Citation] = []
    uncertainties: list[str] = []
    clarification_question: str | None = None
    vehicle_filter: str | None = None
    versions: Versions
    latency_ms: int | None = None


class LLMAnswer(BaseModel):
    """Raw structure the LLM must produce (validated before use).

    Field order matters for constrained decoding: the model first writes the
    answer from the sources, then lists the sources used, and only then
    decides the status.
    """

    model_config = ConfigDict(json_schema_extra=lambda s: s.__setitem__("required", list(s.get("properties", {}))))

    answer: str = Field(description="Réponse en français tirée des extraits, chaque affirmation suivie de [n].")
    cited_sources: list[int] = Field(default_factory=list, description="Numéros [n] des extraits utilisés.")
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    status: Literal["answered", "no_source", "needs_clarification"] = Field(
        description="answered : la réponse s'appuie sur au moins un extrait cité. "
        "no_source : aucun extrait ne contient l'information demandée. "
        "needs_clarification : une précision indispensable manque (par exemple le modèle du véhicule)."
    )


def _all_required(schema: dict) -> None:
    """JSON-schema hook: every property is required for the model.

    Pydantic leaves fields with a default out of ``required``; with constrained
    decoding the model may then simply omit them (observed: Qwen2.5-VL-3B dropped
    ``voyants``). Python-side defaults are kept for internal construction."""
    schema["required"] = list(schema.get("properties", {}))


# ===========================================================================
# V2 — figures, visual analysis, multimodal answers
# ===========================================================================
ElementType = Literal["picto", "figure"]


class Figure(BaseModel):
    """An image element of a manual (pictogram or figure), traceable to its page."""

    figure_id: str              # deterministic UUID (Qdrant point id)
    element_id: str             # "<document_id>:p<page>:i<n>"
    element_type: ElementType
    source: Literal["image", "font", "vector"]   # how it is drawn in the PDF
    document_id: str
    document_name: str
    document_version: str | None
    vehicle_brand: str
    vehicle_model: str
    vehicle_tags: list[str] = []
    vehicle_year: int | None
    equipment_type: str
    access_permissions: list[str]
    page_number: int
    printed_page: str | None
    bbox: tuple[float, float, float, float]
    caption: str                # nearby text ("Témoin de pression d'huile ...")
    section: str | None = None
    image_key: str              # key in the object store
    width: int
    height: int
    image_sha256: str


class RetrievedFigure(BaseModel):
    figure: Figure
    score: float
    via: Literal["text_to_image", "image_to_image"]


class WarningLight(BaseModel):
    model_config = ConfigDict(json_schema_extra=_all_required)

    couleur: str = Field(description="rouge, orange, jaune, vert, bleu, blanc ou inconnue")
    forme: str = Field(description="description factuelle du pictogramme (ex. burette d'huile avec une goutte)")
    symbole_probable: str | None = Field(default=None, description="nom possible du témoin, si reconnaissable")
    certitude: Literal["nette", "partielle", "faible"] = "partielle"


class VisualAnalysis(BaseModel):
    """What the VLM sees on the photo — observations only, never manual facts.

    Field order matters for constrained decoding: the model first describes what it
    sees, and only then judges whether the photo is usable."""

    model_config = ConfigDict(json_schema_extra=_all_required)

    voyants: list[WarningLight] = Field(default_factory=list)
    texte_lisible: list[str] = Field(default_factory=list, description="textes ou messages lisibles sur l'image")
    vehicule_visible: str | None = Field(default=None, description="marque/modèle seulement si lisible sur l'image")
    observations: list[str] = Field(default_factory=list)
    type_image: Literal["tableau_de_bord", "compartiment_moteur", "piece", "autre", "illisible"] = "tableau_de_bord"
    lisible: bool = Field(description="true dès qu'un témoin est distinguable ; false seulement si aucun symbole "
                                      "ne peut être distingué ou si l'image ne montre pas d'équipement automobile")
    raison_illisible: str | None = None


V2Status = Literal["answered", "needs_clarification", "insufficient_evidence"]


class ProposedAction(BaseModel):
    description: str
    citation_refs: list[int]


class ImageInfo(BaseModel):
    width: int
    height: int
    resized_to: tuple[int, int]
    bytes: int
    sha256: str


class MultimodalAnswer(BaseModel):
    """Structured V2 answer (promptV2 §5). Citations reference real documents and pages only."""

    status: V2Status
    answer: str
    visual_observations: list[str] = []
    citations: list[Citation] = []
    uncertainties: list[str] = []
    clarification_question: str | None = None
    proposed_action: ProposedAction | None = None
    visual_analysis: VisualAnalysis | None = None
    retrieved_figures: list[Citation] = []
    vehicle_filter: str | None = None
    image: ImageInfo | None = None
    model_calls: int = 0
    versions: Versions
    latency_ms: int | None = None


class LLMAnswerV2(BaseModel):
    """Raw structure the answer model must produce (validated before use)."""

    model_config = ConfigDict(json_schema_extra=_all_required)

    answer: str = Field(description="Réponse en français tirée des extraits, chaque affirmation suivie de [n].")
    cited_sources: list[int] = Field(default_factory=list, description="Numéros [n] des extraits utilisés.")
    uncertainties: list[str] = Field(default_factory=list)
    proposed_action: str | None = Field(default=None, description="action recommandée PAR LA NOTICE, avec [n]")
    clarification_question: str | None = None
    status: V2Status = Field(
        description="answered : la réponse s'appuie sur au moins un extrait cité. "
        "insufficient_evidence : aucun extrait ne contient l'information. "
        "needs_clarification : l'image ou la question est ambiguë (témoin non identifiable, modèle inconnu)."
    )
