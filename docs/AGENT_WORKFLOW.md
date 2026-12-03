# Agent workflow (LangGraph) — deliverable L3.1

Implementation: `autodoc/agent/graph.py` (graph), `autodoc/agent/service.py` (runs, approvals),
`autodoc/api/agent_routes.py` (HTTP), `autodoc/mcp_client.py`, `autodoc/mcp_server/server.py`.

## State (`AgentState`, typed)

| Field | Content |
|---|---|
| `thread_id`, `user`, `question`, `vehicle_model`, `equipment_id`, `request_ticket`, `has_image` | request |
| `status` | running → answered / needs_clarification / insufficient_evidence / pending_approval / approved → ticket_created / rejected / cancelled / expired / error |
| `answer` | V2 structured answer (`MultimodalAnswer`) + `evidence_checked` |
| `history`, `open_tickets` | MCP results (data, never instructions) |
| `draft` | equipment_id, title, description, content_sha256, idempotency_key, revision, expires_at |
| `approval`, `ticket` | approver + time / MCP creation result |
| `errors`, `trace`, `model_calls`, `mcp_calls`, `auto_seconds` | observability and budgets |

The photo and the retrieved passages stay in an in-process work area during the automatic phase; the
checkpoint (SQLite, `data/agent.sqlite3`) holds only serialisable data, so a pending approval survives a restart.

## Nodes and transitions

| # | Node | Does | Next |
|---|---|---|---|
| 1 | `receive` | validates question and plate | error → finalize, else authorize |
| 2 | `authorize` | role and groups; a ticket request needs a plate (else clarification) | finalize / analyze |
| 3 | `analyze` | photo checks + VLM analysis (model call) — unusable photo → clarification | finalize / history (registration) / retrieve |
| 7 | `history` | MCP `get_equipment_history` (only when a registration is given) | open_tickets |
| 8 | `open_tickets` | MCP `get_open_tickets` | retrieve |
| 4-5 | `retrieve` | vehicle resolution (the registration's model first), text + figure searches, RRF, **reranking**, relevance gate | generate / finalize |
| 9 | `generate` | sourced answer (model call), validation of citations | verify_evidence |
| 6 | `verify_evidence` | 2nd model call: does each cited passage support its claim? unsupported citations removed; skipped and reported if the time budget is exceeded | draft_ticket / finalize |
| 10 | `draft_ticket` | title (model call) + description composed from the validated answer, hash, idempotency key, expiry | human_approval |
| 11 | `human_approval` | **`interrupt()`** — waits for approve / reject / cancel / edit | create_ticket / human_approval (edit) / finalize |
| 12 | `create_ticket` | signed approval token → MCP `create_ticket` | finalize |
| — | `finalize` | cleans the work area, final status | END |

## Limits

* model calls ≤ 6 (photo analysis, answer, evidence check, draft = 4 at most);
* MCP calls ≤ 3 per request (history, open tickets, creation), enforced by `MCPBudget`;
* time: automatic processing measured per node (`auto_seconds`, human waiting excluded); above 60 s the
  optional evidence check is skipped and reported; on this hardware photo requests exceed 60 s (see report);
* LangGraph `recursion_limit` 30; timeouts on every model and MCP call.

## Error handling

Each node is wrapped: an exception ends the run with `status=error` and the message in `errors` — never a
ticket. MCP errors (denied, unavailable, budget) are recorded and the run continues without that data.

## Human-in-the-loop sequence

```
mechanic            API / agent                         manager                MCP server
   │ POST /agent/requests ─► run … draft_ticket ─► interrupt (pending_approval)
   │ ◄─ draft + content_sha256 ────────────────────────────┐
   │                                   GET /agent/approvals  │ reads the exact content
   │                                   POST …/approve {sha}  │
   │                   checks role, groups, sha, expiry ◄────┘
   │                   resume ─► create_ticket ─ approval token (signed) ─────► verifies signature, role,
   │                                                                             content hash, groups,
   │ ◄──────────────── ticket_created ◄──────────────────────────────────────── idempotency key → INSERT
```
