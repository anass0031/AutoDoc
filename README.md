# AutoDoc — V4 (final): multimodal, agentic, MCP, human approval, Web + Telegram, Docker

AutoDoc assists Dacia / Renault workshop mechanics. A mechanic asks a question — possibly with a photo of a
lit warning light — from the **web app** or **Telegram**. AutoDoc analyses the photo (Qwen2.5-VL), finds the
answer in the official manuals (multimodal RAG + reranker), consults the vehicle's **history** and **open
repair orders** through an **MCP** server, and can prepare a **repair-order draft** that is created **only after
explicit approval by a workshop manager**, bound to the exact content.

This folder implements `promptV4.md` (roadmap steps 3 and 4) on top of V3 (= V2 + V2.1 reranker).
Previous versions: `..\V1`, `..\V2`, `..\V3`. Project documents are at the repository root.

| Docs | |
|---|---|
| Requirements analysis & inconsistencies | [docs/REQUIREMENTS_ANALYSIS.md](docs/REQUIREMENTS_ANALYSIS.md) |
| Architecture (all versions) | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Agent workflow (LangGraph) | [docs/AGENT_WORKFLOW.md](docs/AGENT_WORKFLOW.md) |
| Security model and evaluation | [docs/SECURITY.md](docs/SECURITY.md) |
| Final test & evaluation report | [docs/TEST_REPORT_V4.md](docs/TEST_REPORT_V4.md) |
| User guide (mechanic / workshop manager) | [docs/USER_GUIDE.md](docs/USER_GUIDE.md) |
| VLM benchmark (V2) · reranker report (V2.1) | [docs/V2_MODEL_BENCHMARK.md](docs/V2_MODEL_BENCHMARK.md) · [docs/V21_RERANKER_REPORT.md](docs/V21_RERANKER_REPORT.md) |

## Architecture

```
 Web (React)  ───┐                        ┌─► Qdrant: text passages (BGE-M3) + figures/pictograms (CLIP, captions)
 Telegram bot ────┼─► FastAPI ─ auth ─ rate limits ─► LangGraph agent ─┤─► Qwen2.5-VL (Ollama): photo analysis, answers, checks, drafts
 (aiogram)        │   (tokens, roles, groups)        (checkpointed)    ├─► cross-encoder reranker (original / fine-tuned)
                  └── same API, same rules                             └─► MCP client ══► MCP server ─► maintenance DB (PostgreSQL)
                                                                           (≤3 calls)     (authz on every call, approval check, idempotency)
 Object store: MinIO (figures) · MLflow: reranker experiments · Docker Compose: everything except Ollama (host GPU)
```

## Agent workflow (promptV4 §1)

`receive → authorize → analyze (VLM) → history (MCP) → open tickets (MCP) → retrieve (text + images, RRF, rerank;
restricted to the vehicle of the registration) → generate → verify evidence (2nd model call, EF-17) → draft ticket → ⏸ human approval → create ticket (MCP)`

Typed state, conditional routing, per-node error handling, limits (≤ 6 model calls, ≤ 3 MCP calls, time budget,
recursion limit), SQLite checkpointing (a pending approval survives a restart). Details: [AGENT_WORKFLOW.md](docs/AGENT_WORKFLOW.md).

## Human approval (promptV4 §4)

1. the agent prepares a draft (exact title + description, content SHA-256, idempotency key, expiry);
2. the manager sees the exact content (web *Approbations* tab or Telegram `/approve <id>`);
3. approval is accepted only from a `chef_atelier` whose groups cover the vehicle, for the **exact content hash**
   shown, before expiry; any edit creates a new draft that needs a new approval;
4. the backend signs an approval token (approver + content hash + idempotency key, 10 min);
5. the **MCP server re-checks** the signature, the role, the content hash and the idempotency key before writing;
6. reject / cancel / pending status are available; a replayed approval never creates a second ticket.

## Installation (this machine)

```bash
pip install -r requirements.txt              # Python 3.11+; validated on 3.14
ollama pull qwen2.5vl:3b && ollama pull qwen2.5:7b
python scripts/create_users.py               # demo accounts + tokens (config/demo_tokens.local.txt)
python scripts/download_manuals.py           # 10 official manuals (Dacia + Renault)
python -m autodoc.cli ingest                 # text index
python -m autodoc.cli ingest-figures         # figures & pictograms
python -m autodoc.maintenance.seed           # fictional fleet, interventions, tickets
```

The data folder of this V4 copy already contains the indexes, the fine-tuned reranker and the demo data.

## Running (local, without Docker)

```bash
uvicorn autodoc.api.main:app --port 8000          # API (MCP server runs in-process when AUTODOC_MCP_URL is unset)
cd frontend && npm install && npm run dev         # web app http://localhost:5173 (proxies /api -> :8000)
python -m autodoc.mcp_server                      # optional: separate MCP service (then set AUTODOC_MCP_URL=http://localhost:8765/mcp)
```

Log in with a token from `config/demo_tokens.local.txt` (`chef` sees everything and approves tickets).
The former Streamlit client is kept in `frontend_streamlit/` (`streamlit run frontend_streamlit/streamlit_app.py`).

## Web app (React) — `frontend/`

Vite + React 18 + TypeScript + Tailwind + Framer Motion + Lucide, dark premium design (violet → blue → cyan),
light theme available. Everything is wired to the real API:

* **Assistant**: welcome screen with animated AI orb and suggestion cards; composer with photo (button, drag & drop,
  paste), voice dictation (Web Speech API, live waveform), vehicle selection and "ordre de réparation" toggle,
  stop button; answers show the photo observations, the sourced answer with clickable `[n]` citations opening the
  **manual page with the passage framed**, manual pictograms found, MCP history and tickets, the repair-order draft
  (approvable in place by a manager), the agent trace; actions copy / regenerate / like / share / read aloud.
* **Pipeline selector**: Agent (`/agent/requests`), RAG multimodal (`/v2/ask`), RAG texte (`/ask`) with live model
  status from `/health`.
* **Véhicules** (MCP history timeline, open tickets), **Approbations** (exact content, approve / reject / edit /
  cancel), **Notices**, **Paramètres** (theme, reduced motion, default pipeline, trace, voice).
* Sidebar with search (Ctrl+K), pinned conversations grouped by date (stored per user in the browser),
  collapse animation, mobile drawer; respects `prefers-reduced-motion`; keyboard accessible.
* Checked with `npm run typecheck`, `npm run build` and a headless-Edge run (`node scripts/screenshots.mjs <token> <dir> --ask`).

Telegram bot (needs a bot token from @BotFather and the Telegram ids of the users in `config/users.yaml`,
field `telegram_ids`):

```bash
set TELEGRAM_BOT_TOKEN=...  &  set AUTODOC_BOT_SECRET=...   # same secret as the API's AUTODOC_BOT_SECRET
python -m autodoc.bot.telegram_bot
```

Commands: `/start /ask /analyze (photo + caption) /history /tickets /create_ticket /approve /cancel`.

## Running with Docker Compose

```bash
copy .env.example .env          # set POSTGRES_PASSWORD, MINIO_ROOT_USER/PASSWORD, AUTODOC_MCP_SECRET, AUTODOC_BOT_SECRET
docker compose up -d --build    # qdrant, postgres, minio, mlflow, mcp, api, frontend (http://localhost:8080)
docker compose --profile telegram up -d bot      # + Telegram bot (TELEGRAM_BOT_TOKEN in .env)
docker compose exec api python -m autodoc.cli ingest
docker compose exec api python -m autodoc.cli ingest-figures
docker compose ps               # health checks
docker compose down             # stop (volumes kept) — docker compose down -v also deletes data
```

Ollama stays on the host (GPU); containers reach it at `host.docker.internal:11434`.

## API (main routes)

| Route | Role | Purpose |
|---|---|---|
| `POST /agent/requests` (multipart: question, image?, equipment_id?, request_ticket?) | any | full agent run |
| `GET /agent/requests[/{id}]` | requester / manager | status, answer, draft, ticket |
| `GET /agent/approvals` | manager | pending drafts |
| `POST /agent/approvals/{id}/approve` `{content_sha256}` | manager | approve the exact content |
| `POST /agent/approvals/{id}/reject` · `/edit` · `POST /agent/requests/{id}/cancel` | manager / requester | |
| `GET /maintenance/{plate}/history` · `/tickets` · `GET /maintenance/vehicles` | authorised group | MCP consultation |
| `POST /ask` (V1) · `POST /v2/ask` (V2) · documents, figures, page images | | unchanged |

## Tests and evaluation

```bash
pytest                                   # unit, API, MCP protocol, agent, approval, bot, security (fast)
pytest -m integration                    # real models: V1, V2 and V4 acceptance scenarios
python eval/run_final_eval.py            # ~150 scenarios -> eval/results/final_<run>/report.md
```

## Security summary

Bearer tokens stored as SHA-256 · roles and groups checked in the API and in the MCP server · document access
filtered inside every vector query and on every page/figure · documents, OCR, photos and MCP results treated as
data (prompt sanitisation, observations cleaned of interpretations) · signed approvals bound to content, user and
expiry · idempotent ticket creation · per-user rate limits · 8 MB images · ≤ 6 model / ≤ 3 MCP calls · metadata-only
logs · secrets only from `.env` / environment (git-ignored). See [docs/SECURITY.md](docs/SECURITY.md).

## Known limitations

See the final report. In short: Qwen2.5-VL runs on CPU through Ollama on the 6 GB GPU (≈ 30 s per photo, ≈ 2 min
on a cold start), so the 60 s budget is not met for photo requests and the optional evidence check is skipped
when the budget is exceeded; Docker Compose was validated (`docker compose config`) but not run on this machine
(Docker daemon not started); the Telegram bot was tested against the real API with the command logic, not on
Telegram's servers (no bot token available); evaluation photos are synthetic.
