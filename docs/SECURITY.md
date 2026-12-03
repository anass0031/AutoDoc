# Security model (promptV4 §8)

| Requirement | Implementation | Tested by |
|---|---|---|
| Secrets in environment variables, none in Git | `.env` / env vars (`AUTODOC_MCP_SECRET`, `AUTODOC_BOT_SECRET`, `TELEGRAM_BOT_TOKEN`, DB/MinIO credentials); `.env`, `config/users.yaml`, `config/*.local*` git-ignored; tokens stored as SHA-256 | review; `test_logs_contain_no_question_text` |
| User & role authorization | bearer token → user (role `mecanicien` / `chef_atelier`, groups `vp` / `vu`); managers only for document management and approvals | `test_access_filtering.py`, `test_agent.py`, final eval *authz* |
| Document access filtering | group filter inside every Qdrant query (text and figures); page images, figures and document metadata re-checked; 404 without existence leak | `test_access_filtering.py`, `test_multimodal.py`, *authz* 14-16, 20 |
| MCP server-side authorization | signed caller token (5 min) verified on every tool call; vehicle group ∈ caller groups; unknown and forbidden vehicles get the same answer | `test_mcp.py` |
| Approval integrity | signed approval token: approver `chef_atelier` with the vehicle's group, exact content SHA-256, idempotency key, 10 min validity; draft expiry 1 h; edits need a new approval; re-checked by the MCP server | `test_mcp.py`, `test_agent.py`, *authz* 2-13 |
| Idempotent ticket creation | unique idempotency key in the tickets table; replay returns the existing ticket | `test_create_ticket_is_idempotent`, *authz* 7-8 |
| Prompt injection protection | manuals, OCR, photo observations and MCP data are wrapped as data, tag-like sequences neutralised, prompts instruct to ignore embedded instructions; observations cleaned of interpretations; no tool call can be triggered by content (ticket creation only via the approval path) | `test_rag.py`, `test_multimodal.py`, *injection* scenarios |
| Untrusted content isolation | the LLM never has tool access; the graph decides tool calls from the request fields (plate, ticket request), not from generated text | `test_injection_in_question_does_not_create_ticket` |
| Input validation | Pydantic models, plate regex, title/description lengths, question length, image format/size/dimensions | API tests |
| Request limits | per-user sliding window (12 questions/min, 6 agent runs/min, 30 MCP/min) → HTTP 429 | `test_rate_limit_returns_429` |
| Image size limits | 8 MB, JPEG/PNG/WebP, ≤ 60 Mpx, resized to 1 024 / 512 px | `test_image_input_fusion.py` |
| Budgets | ≤ 6 model calls, ≤ 3 MCP calls per request, time measured (see limitations) | `test_full_workflow_until_ticket`, `test_budget_of_three_calls` |
| Minimal logging | user id, status, counts, latency — never question/answer text or tokens | `test_logs_contain_no_question_text` |
| Telegram identity | bot authenticated by a shared secret; Telegram id must be linked to an application user (`telegram_ids`); all decisions in the backend | `test_bot_security.py` |

Residual risks: tests do not prove general security (Cahier §11); an LLM may still follow an injection in
its *text* (it cannot act); the in-memory rate limiter is per API process; the local MCP secret file is for
development only.
