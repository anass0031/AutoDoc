# AutoDoc — final architecture (V1 → V4)

## Components

```
                         ┌───────────────── clients ─────────────────┐
                         │  Streamlit web app        Telegram bot    │
                         │  (frontend/)              (autodoc/bot/)  │
                         └──────────────┬──────────────┬─────────────┘
                                        │ HTTPS/JSON   │ X-Bot-Secret + Telegram id
                         ┌──────────────▼──────────────▼─────────────┐
                         │ FastAPI  autodoc/api/                      │
                         │  auth (tokens SHA-256, roles, groups)      │
                         │  rate limits · input validation            │
                         │  /ask (V1) /v2/ask (V2) /agent/* (V3/V4)   │
                         └───────┬───────────────────────┬────────────┘
                                 │                       │
            ┌────────────────────▼─────────┐   ┌─────────▼──────────────────────┐
            │ LangGraph agent  autodoc/agent│   │ documents / figures / pages    │
            │ checkpoint SQLite             │   │ autodoc/ingestion, figures     │
            └──┬─────────────┬──────────┬───┘   └─────────┬──────────────────────┘
               │             │          │                 │
   ┌───────────▼──────┐ ┌────▼───────┐ ┌▼──────────────┐ ┌▼────────────────────────────┐
   │ Multimodal RAG    │ │ Ollama     │ │ MCP client    │ │ Qdrant                       │
   │ autodoc/rag/      │ │ Qwen2.5-VL │ │ ≤3 calls      │ │  autodoc_v1_text (BGE-M3)    │
   │ BGE-M3, CLIP, RRF │ │ 3B (CPU)   │ │ signed caller │ │  autodoc_v2_figures (CLIP +  │
   │ cross-encoder     │ │ qwen2.5:7b │ └───────┬───────┘ │   caption vectors)           │
   │ reranker (V2.1)   │ └────────────┘         │         └──────────────────────────────┘
   └───────────────────┘                ┌───────▼─────────────┐  Object store (local / MinIO):
                                        │ MCP server           │  figure PNGs
                                        │ autodoc/mcp_server   │  Registry (SQLite): documents
                                        │ authz every call,    │  MLflow: reranker runs
                                        │ approval check,      │
                                        │ idempotency          │
                                        └───────┬──────────────┘
                                                │ SQLAlchemy
                                        ┌───────▼──────────────┐
                                        │ maintenance DB        │ SQLite (local) / PostgreSQL (Docker)
                                        │ vehicles, interven-   │ fictional data
                                        │ tions, tickets        │
                                        └───────────────────────┘
```

## What each version added

| Version | Prompt | Main modules |
|---|---|---|
| V1 | promptV1 | `ingestion/` (PyMuPDF, OCR, pictogram markers, chunking), `embeddings.py` (BGE-M3), `vectorstore.py` (Qdrant, ACL filter), `rag/` (LangChain chain, validation), `api/`, `frontend/` |
| V2 | promptV2 | `figures/` (images, pictogram fonts, vector pictograms, captions, CLIP index), `vision/` (photo checks, Qwen2.5-VL analysis), `rag/fusion.py` (RRF), `rag/multimodal.py`, `/v2/ask`, `eval/` dataset & runner |
| V2.1 (V3 folder) | promptV3 | `rerank.py` (none / original / fine-tuned), `finetune/` (dataset, training, evaluation, MLflow) |
| V3+V4 (V4 folder) | promptV4 | `agent/` (LangGraph graph + service), `mcp_server/`, `mcp_client.py`, `maintenance/` (DB, seed), `signed_tokens.py`, `ratelimit.py`, `bot/`, `api/agent_routes.py`, new Streamlit app, Docker Compose, `eval/run_final_eval.py` |

## Data flow of a photo question with a ticket request

1. API: token → user; rate limit; photo ≤ 8 MB, valid format.
2. Agent `analyze`: photo resized (1 024 / 512 px), quality measured, VLM → observations (visual only).
3. `retrieve`: vehicle (menu > question > photo); BGE-M3 text search (20), caption search (10), CLIP
   text→image (10), CLIP photo→image (10), all filtered by groups and vehicle in Qdrant; figures vote for the
   passage around them; RRF; relevance gate; cross-encoder reranks the 20 best; 5 kept.
4. `history`, `open_tickets`: MCP calls with a 5-min signed caller token.
5. `generate`: answer_v2 prompt (sources + observations as data) → JSON → validation (citations ⊆ retrieved).
6. `verify_evidence`: evidence_check_v1 → unsupported citations removed.
7. `draft_ticket`: ticket_draft_v1 → draft with hash, key and expiry → **interrupt**.
8. Approval API (manager, exact hash, groups, expiry) → resume → signed approval token → MCP `create_ticket`
   (re-verified, idempotent) → ticket.

## Deployment

`docker-compose.yml`: qdrant, postgres, minio, mlflow, mcp, api, frontend, bot (profile `telegram`), with health
checks and named volumes; Ollama on the host for GPU access. Locally everything also runs without Docker
(embedded Qdrant, SQLite, local object store, in-process MCP server).
