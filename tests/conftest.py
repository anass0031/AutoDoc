"""Shared fixtures.

Test doubles used here (and only here):
* ``HashEmbedder`` — deterministic bag-of-words vectors, so retrieval plumbing
  and access filtering can be tested in milliseconds. The real BGE-M3 model is
  tested in test_embeddings.py and in the acceptance test.
* ``ScriptedGenerator`` — returns a pre-set LLMAnswer, so citation validation
  can be tested against controlled (including malicious) model outputs. The
  real Ollama model is exercised in test_acceptance.py.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import unicodedata
from pathlib import Path

import pymupdf
import pytest
from PIL import Image
import yaml
from qdrant_client import QdrantClient

from autodoc.config import PROJECT_ROOT, Settings
from autodoc.schemas import DocumentMetadata, EquipmentType, LLMAnswer, LLMAnswerV2, VisualAnalysis, WarningLight
from autodoc.security import Authenticator, hash_token, load_users

TOKENS = {"meca_vp": "tok-vp", "meca_vu": "tok-vu", "chef": "tok-chef"}


class HashEmbedder:
    name = "test-hash-embedder"
    dim = 256

    @staticmethod
    def _tokens(text: str) -> list[str]:
        t = unicodedata.normalize("NFKD", text.lower())
        t = "".join(c for c in t if not unicodedata.combining(c))
        return [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 2]

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in self._tokens(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class ScriptedGenerator:
    model_name = "scripted-test-llm"

    def __init__(self, answer: LLMAnswer | None = None):
        self.answer = answer
        self.calls: list[dict] = []

    def is_available(self) -> bool:
        return True

    def generate(self, prompt, variables):
        self.calls.append(variables)
        if self.answer is None:
            return LLMAnswer(status="answered", answer="Arrêtez-vous et coupez le contact [1].", cited_sources=[1])
        return self.answer


class TinyClip:
    """Test double for CLIP: images -> 16x16 grey thumbnail vector, texts -> HashEmbedder.
    Image similarity is then pixel similarity, enough to test photo->pictogram plumbing."""

    dim = 256
    name = "test-tiny-clip"

    def __init__(self):
        self._text = HashEmbedder()

    def embed_images(self, images):
        from PIL import ImageOps

        out = []
        for im in images:
            g = im.convert("L")
            mx, my = g.width // 10, g.height // 10
            g = ImageOps.autocontrast(g.crop((mx, my, g.width - mx, g.height - my)))
            box = g.point(lambda x: 255 if x > 60 else 0).getbbox()
            if box:
                g = g.crop(box)
            v = [float(x) - 127.5 for x in g.resize((16, 16)).getdata()]
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out

    def embed_texts(self, texts):
        return self._text.embed_documents(texts)


class ScriptedAnalyzer:
    model_name = "scripted-test-vlm"
    prompt_version = "visual_analysis_v1"

    def __init__(self, analysis: VisualAnalysis | None = None):
        self.analysis = analysis or VisualAnalysis(
            lisible=True, voyants=[WarningLight(couleur="rouge", forme="burette d'huile avec une goutte",
                                                symbole_probable="pression d'huile", certitude="nette")])
        self.calls = 0

    def is_available(self):
        return True

    def analyze(self, jpeg, question):
        self.calls += 1
        return self.analysis


class ScriptedGeneratorV2:
    model_name = "scripted-test-llm-v2"

    def __init__(self, answer: LLMAnswerV2 | None = None):
        self.answer = answer
        self.calls: list[dict] = []

    def generate(self, prompt, variables, image_jpeg=None):
        self.calls.append(variables)
        return self.answer or LLMAnswerV2(
            status="answered", answer="Arrêtez-vous impérativement et coupez le contact [1].", cited_sources=[1],
            proposed_action="Arrêter le véhicule et vérifier le niveau d'huile [1].")


def photo_of(kind: str, *, red=True, size=(640, 480), blur=0.0, dark=1.0) -> bytes:
    """A 'dashboard photo': the pictogram lit in red on a dark background."""
    from PIL import ImageFilter, ImageOps

    p = Image.open(io.BytesIO(picto_png(kind))).convert("L")
    lit = ImageOps.colorize(p, black=(10, 10, 14), white=(235, 40, 30) if red else (240, 240, 240))
    bg = Image.new("RGB", size, (12, 12, 16))
    lit = lit.resize((size[0] // 2, int(size[0] // 2 * 84 / 120)))
    bg.paste(lit, ((size[0] - lit.width) // 2, (size[1] - lit.height) // 2))
    if blur:
        bg = bg.filter(ImageFilter.GaussianBlur(blur))
    if dark != 1.0:
        bg = bg.point(lambda v: int(v * dark))
    buf = io.BytesIO()
    bg.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def picto_png(kind: str, size=(120, 84), fg=(255, 255, 255), bg=(0, 0, 0)) -> bytes:
    """Draw a simple warning-light pictogram (white on black, like the manuals)."""
    from PIL import ImageDraw

    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    if kind == "oil":        # oil can with a drop
        d.polygon([(10, 40), (30, 30), (85, 30), (105, 22), (95, 45), (85, 60), (30, 60)], outline=fg, width=6)
        d.rectangle((50, 18, 62, 30), fill=fg)
        d.ellipse((100, 52, 112, 66), fill=fg)
    elif kind == "battery":  # battery with + and -
        d.rectangle((15, 25, 105, 70), outline=fg, width=6)
        d.rectangle((28, 15, 42, 25), fill=fg); d.rectangle((78, 15, 92, 25), fill=fg)
        d.line((28, 47, 45, 47), fill=fg, width=6); d.line((75, 47, 92, 47), fill=fg, width=6)
        d.line((83, 38, 83, 56), fill=fg, width=6)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


PICTO_OF = {"Témoin de pression d’huile": "oil", "Témoin de charge de la batterie": "battery"}


def _write_manual(path: Path, title: str, pages: list[list[tuple[str, str]]]) -> Path:
    """Create a PDF; each page is a list of (bold heading, body) sections.
    Warning-light sections get a pictogram image left of their heading."""
    doc = pymupdf.open()
    for i, sections in enumerate(pages, start=1):
        page = doc.new_page(width=420, height=595)
        y = 50
        page.insert_text((40, 30), title, fontsize=9, fontname="helv")
        for heading, body in sections:
            if heading in PICTO_OF:
                page.insert_image(pymupdf.Rect(40, y + 1, 60, y + 15), stream=picto_png(PICTO_OF[heading]))
            rect = pymupdf.Rect(64, y, 380, y + 160)
            html = f"<p><b>{heading}</b><br/>{body}</p>"
            page.insert_htmlbox(rect, html, css="* {font-family: sans-serif; font-size: 10px;}")
            y += 170
        page.insert_text((40, 580), f"{100 + i} - Faites connaissance avec votre véhicule", fontsize=8)
    doc.save(path)
    doc.close()
    return path


OIL = ("Témoin de pression d’huile",
       "Il s’allume à la mise sous contact puis s’éteint après quelques secondes. S’il s’allume sur route "
       "accompagné d’un signal sonore, arrêtez-vous impérativement et coupez le contact. Vérifiez le niveau "
       "d’huile. Si le niveau est normal, consultez un Représentant de la marque.")
TYRE = ("Pression des pneumatiques",
        "Contrôlez la pression des pneumatiques à froid une fois par mois et avant un long trajet. "
        "Les pressions sont indiquées sur l’étiquette de la portière conducteur.")
BATTERY = ("Témoin de charge de la batterie",
           "S’il s’allume sur route, cela indique une décharge du circuit électrique. Arrêtez-vous et "
           "consultez un Représentant de la marque.")
CARGO = ("Charge utile du compartiment de chargement",
         "La charge utile maximale du compartiment de chargement du fourgon est indiquée sur la plaque "
         "constructeur. Arrimez les charges aux anneaux prévus.")


@pytest.fixture(scope="session")
def manuals_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("manuals")
    _write_manual(d / "vp.pdf", "Notice Dacia Sandero (test)", [[OIL, TYRE], [BATTERY]])
    _write_manual(d / "vu.pdf", "Notice Dacia Dokker (test)", [[CARGO], [OIL]])
    return d


@pytest.fixture
def meta_vp() -> DocumentMetadata:
    return DocumentMetadata(
        document_id="test_sandero", document_name="Notice test Sandero", vehicle_brand="Dacia",
        vehicle_model="Sandero 3", vehicle_tags=["sandero", "sandero 3"], vehicle_year=2024,
        document_version="t-1", equipment_type=EquipmentType.particulier, access_permissions=["vp"],
    )


@pytest.fixture
def meta_vu() -> DocumentMetadata:
    return DocumentMetadata(
        document_id="test_dokker", document_name="Notice test Dokker", vehicle_brand="Dacia",
        vehicle_model="Dokker", vehicle_year=2020, document_version="t-1",
        equipment_type=EquipmentType.utilitaire, access_permissions=["vu"],
    )


@pytest.fixture
def users_file(tmp_path) -> Path:
    data = {"users": [
        {"user_id": "meca_vp", "display_name": "Méca VP", "role": "mecanicien", "groups": ["vp"],
         "token_sha256": hash_token(TOKENS["meca_vp"]), "telegram_ids": [1001]},
        {"user_id": "meca_vu", "display_name": "Méca VU", "role": "mecanicien", "groups": ["vu"],
         "token_sha256": hash_token(TOKENS["meca_vu"])},
        {"user_id": "chef", "display_name": "Chef", "role": "chef_atelier", "groups": ["vp", "vu"],
         "token_sha256": hash_token(TOKENS["chef"]), "telegram_ids": [3003]},
    ]}
    p = tmp_path / "users.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


@pytest.fixture
def users(users_file):
    return {u.user_id: u for u in load_users(users_file).values()}


@pytest.fixture
def settings(tmp_path, users_file) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path, manuals_dir=tmp_path, uploads_dir=tmp_path / "uploads",
        registry_path=tmp_path / "registry.sqlite3", users_file=users_file,
        prompts_dir=PROJECT_ROOT / "prompts", qdrant_url=None, qdrant_path=tmp_path / "qdrant",
        qdrant_collection="test_chunks", min_relevance_score=0.2, ocr_enabled=False,
        figures_dir=tmp_path / "figures", qdrant_figures_collection="test_figures", min_figure_score=0.5,
        maintenance_db_url=f"sqlite:///{(tmp_path / 'maintenance.sqlite3').as_posix()}",
        agent_db_path=tmp_path / "agent.sqlite3", mcp_secret="test-mcp-secret", bot_secret="test-bot-secret",
        mcp_url=None, reranker="none",
    )


@pytest.fixture
def services(settings, users_file):
    from autodoc.api.services import Services
    from autodoc.vectorstore import QdrantStore

    from autodoc.storage import LocalObjectStore

    store = QdrantStore(settings, client=QdrantClient(":memory:"), dim=HashEmbedder.dim)
    return Services.build(settings, embedder=HashEmbedder(), generator=ScriptedGenerator(), store=store,
                          auth=Authenticator.from_file(users_file), clip=TinyClip(), analyzer=ScriptedAnalyzer(),
                          generator_v2=ScriptedGeneratorV2(), objects=LocalObjectStore(settings.figures_dir),
                          llm_factory=ScriptedLLMFactory())


@pytest.fixture
def indexed(services, manuals_dir, meta_vp, meta_vu):
    for f, m in ((manuals_dir / "vp.pdf", meta_vp), (manuals_dir / "vu.pdf", meta_vu)):
        services.ingestion.register(f, m)
        services.ingestion.ingest(m.document_id)
        services.figure_ingestion.ingest(m.document_id)
    return services


# ======================================================================= V3/V4
class _Runnable:
    def __init__(self, fn):
        self.fn = fn

    def invoke(self, variables):
        return self.fn(variables)


class ScriptedLLMFactory:
    """Test double for the agent's structured LLM calls (evidence check, ticket draft)."""

    def __init__(self):
        self.unsupported: set[int] = set()
        self.draft = ("Témoin de pression d'huile allumé — contrôle à réaliser",
                      "Le mécanicien signale le témoin de pression d'huile allumé. La notice demande de s'arrêter et de "
                      "vérifier le niveau d'huile [1]. Contrôle du niveau et de la pression d'huile à réaliser.")
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, schema, prompt_name):
        from autodoc.agent.graph import EvidenceCheck, EvidenceReport, TicketDraft

        def run(v):
            self.calls.append((prompt_name, v))
            if schema is EvidenceReport:
                return EvidenceReport(checks=[EvidenceCheck(ref=r, supported=r not in self.unsupported) for r in v["refs"]])
            if schema is TicketDraft:
                return TicketDraft(title=self.draft[0], description=self.draft[1])
            raise AssertionError(schema)
        return _Runnable(run)


@pytest.fixture
def v4_settings(settings, tmp_path):
    settings.maintenance_db_url = f"sqlite:///{(tmp_path / 'maintenance.sqlite3').as_posix()}"
    settings.agent_db_path = tmp_path / "agent.sqlite3"
    settings.mcp_secret = "test-mcp-secret"
    settings.bot_secret = "test-bot-secret"
    settings.mcp_url = None
    return settings
