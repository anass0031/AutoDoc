"""Central configuration, read from environment variables / `.env`.

Every tunable used by the pipeline lives here so later versions (V2 VLM,
V2.1 reranker, V3 agent) can add their own settings without touching callers.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTODOC_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Paths -------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    manuals_dir: Path = PROJECT_ROOT / "data" / "manuals"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    registry_path: Path = PROJECT_ROOT / "data" / "autodoc.sqlite3"
    users_file: Path = PROJECT_ROOT / "config" / "users.yaml"
    prompts_dir: Path = PROJECT_ROOT / "prompts"

    # --- Vector store (Qdrant) ---------------------------------------------
    # If qdrant_url is set, a Qdrant server is used (e.g. docker compose up qdrant).
    # Otherwise Qdrant runs embedded, persisted in qdrant_path (single process).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: Path = PROJECT_ROOT / "data" / "qdrant"
    qdrant_collection: str = "autodoc_v1_text"
    index_version: str = "v1"

    # --- Embeddings ---------------------------------------------------------
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "auto"  # auto | cpu | cuda
    embedding_max_seq_length: int = 512
    embedding_batch_size: int = 16

    # --- LLM ----------------------------------------------------------------
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.0
    llm_num_ctx: int = 8192
    llm_timeout_s: float = 120.0
    answer_prompt: str = "answer_v1"

    # --- Retrieval ----------------------------------------------------------
    retrieval_top_k: int = 20          # candidates fetched from Qdrant
    context_top_n: int = 5             # passages handed to the LLM
    min_relevance_score: float = 0.45  # below this best score -> abstain (EF-15)

    # --- Chunking -----------------------------------------------------------
    chunk_target_chars: int = 1200
    chunk_max_chars: int = 1800
    chunk_min_chars: int = 120

    # --- OCR ----------------------------------------------------------------
    ocr_enabled: bool = True
    ocr_language: str = "fra"
    ocr_min_text_chars: int = 40  # pages with less native text are OCR candidates

    # --- Limits -------------------------------------------------------------
    max_upload_mb: int = 80
    max_question_chars: int = 2000

    api_url: str = Field(default="http://localhost:8000", description="Used by the Streamlit client")

    # ======================= V2 — multimodal =================================
    # Figures & pictograms extracted from the manuals
    figures_dir: Path = PROJECT_ROOT / "data" / "figures"     # local object store root
    qdrant_figures_collection: str = "autodoc_v2_figures"
    figure_min_side_pt: float = 8.0       # ignore smaller images (decoration)
    picto_max_side_pt: float = 45.0       # <= this: pictogram, else figure
    figure_max_pixels: int = 1024         # longest side of stored figure images

    # CLIP image/text encoders (512-d, shared space)
    clip_image_model: str = "sentence-transformers/clip-ViT-B-32"
    clip_text_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    clip_device: str = "cpu"
    figure_top_k: int = 10

    # Vision-language model (Ollama 0.40.19, RTX 3060 6 GB). Compared 2026-12-01:
    #   qwen3-vl:4b-instruct  100 % GPU, ~6 s/photo, valid JSON on every test photo  <- default
    #   qwen3-vl:4b (thinking) ignores think=false, spends its tokens reasoning -> empty answers
    #   qwen2.5vl:3b          42-71 s/photo, weaker shapes;  qwen2.5vl:7b does not fit 6 GB (~230 s)
    # Use an *instruct* tag: thinking variants break the JSON output.
    vlm_model: str = "qwen3-vl:4b-instruct"
    vlm_num_predict: int = 700            # bounds a runaway / repetitive generation
    vlm_repeat_penalty: float = 1.1
    vlm_image_max_side: int = 512
    vlm_num_ctx: int = 4096               # same as answer_num_ctx_v2: a different num_ctx makes Ollama reload the model
    vlm_keep_alive: str = "30m"
    vlm_timeout_s: float = 300.0
    visual_prompt: str = "visual_analysis_v1"

    # Answer model for /v2/ask. Default = the VLM itself: Ollama keeps a single
    # model loaded on this machine and a model swap costs ~100 s.
    answer_model_v2: str | None = None    # None -> vlm_model (questions WITH a photo)
    # V4: questions without a photo, evidence checks and ticket drafts use the stronger text model.
    # Final evaluation: qwen2.5vl:3b answered 0/3 held-out text questions from correct context,
    # qwen2.5:7b 3/3 (docs/TEST_REPORT_V4.md). Cost: a model swap when requests alternate.
    answer_model_text: str | None = "qwen2.5:7b"
    answer_num_ctx_v2: int = 4096
    answer_prompt_v2: str = "answer_v2_1"   # revised after the V2 evaluation (answer_v2 kept)
    answer_with_image: bool = False       # also send the photo to the answer call

    # Images
    max_image_mb: int = 8
    stored_image_max_side: int = 1024     # cahier: photo reduced to 1 024 px

    # Fusion / budgets
    rrf_k: int = 60
    min_figure_score: float = 0.80        # CLIP image->image cosine to trust a pictogram match
    max_model_calls: int = 6
    max_processing_s: float = 60.0

    # ======================= V2.1 — reranker =================================
    reranker: str = "finetuned"           # none | original | finetuned (V4 default: adapted reranker, V2.1)
    reranker_original_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_finetuned_path: str = "models/reranker/finetuned"   # contains CURRENT -> <version>/
    reranker_device: str = "cpu"          # keeps the GPU free for the VLM (Cahier §6.2)
    reranker_max_length: int = 384
    rerank_top_k: int = 20                # candidates reranked; context_top_n are kept

    # ======================= V3/V4 — agent, MCP, approval, clients ==========
    maintenance_db_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'maintenance.sqlite3').as_posix()}"
    mcp_url: str | None = None            # None -> in-process MCP server; Docker: http://mcp:8765/mcp
    mcp_secret: str | None = None         # HMAC secret shared by API and MCP server (env in production)
    mcp_timeout_s: float = 15.0
    max_mcp_calls: int = 3
    approval_ttl_s: int = 600             # signed approval token validity
    approval_window_s: int = 3600         # a draft must be approved within this delay
    agent_db_path: Path = PROJECT_ROOT / "data" / "agent.sqlite3"   # LangGraph checkpoints + request index
    agent_recursion_limit: int = 30
    evidence_check: bool = True           # EF-17: second model call verifying citations
    bot_secret: str | None = None         # shared with the Telegram bot (X-Bot-Secret)
    object_store: str = "local"           # local | minio
    minio_endpoint: str = "minio:9000"
    minio_access_key: str | None = None
    minio_secret_key: str | None = None
    minio_bucket: str = "autodoc"
    minio_secure: bool = False
    rate_limit_per_minute_ask: int = 12
    rate_limit_per_minute_agent: int = 6


def to_project_path(path: str | Path) -> str:
    """Store paths relative to the project root when possible (portable registry)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
