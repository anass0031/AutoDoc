# AutoDoc V4 — final test and evaluation report (L3.6, L4.4, L4.5)

Date: 2026-12-01 · Windows 11, Python 3.14.6, RTX 3060 Laptop 6 GB, 32 GB RAM, PyTorch CPU build,
Ollama 0.40.19 (`qwen3-vl:4b-instruct` for photos since §8 — the runs below used `qwen2.5vl:3b` —, `qwen2.5:7b` for text, evidence checks and drafts), reranker
`finetuned:ft-20261201-185914-1f4fc796`. Index: 10 manuals (5 Dacia + 5 Renault), 5 523 passages, 8 748 figures.

## 1. Automated tests

| Suite | Result |
|---|---|
| `pytest` — unit, API, figures, multimodal, reranker integration, **MCP over the real protocol**, **LangGraph agent + approvals**, **Telegram bot against the real API**, rate limits, logging | **111 passed** |
| `pytest -m integration tests/test_v4_acceptance.py` — real models (see §2) | **3 passed** |
| React frontend: `tsc --noEmit`, `vite build`, headless Edge run (login → question → answer → citation → all pages → mobile) | no type error, build OK, **0 console errors**, no horizontal overflow at 390 px |

## 2. Final acceptance scenario (promptV4 §12) — real system

`test_full_acceptance_scenario` (mechanic VP, Sandero 3 AA-101-AD, synthetic photo of the oil-pressure light):

| Step | Observed |
|---|---|
| 1-3 photo uploaded, VLM analysis | "Témoin rouge : burette d'huile avec une goutte" |
| 6-7 history and open tickets via MCP | Sandero 3 history (3 interventions), open tickets listed |
| 4-5 multimodal RAG, documented answer | answered, citation *Sandero/Logan/Jogger NU 1386-8, page 129* (oil-pressure page; that manual covers the Sandero 3) |
| 8 ticket draft | title from the model, description composed from the validated answer |
| 9-10 manager reviews the exact content and approves | mechanic approval refused (403); manager approval accepted |
| 11-12 MCP creates the ticket, confirmation | `ticket_created`, exactly one ticket; replayed approval refused, no duplicate |
| trace | receive → authorize → analyze → history → open_tickets → retrieve → generate → verify_evidence → draft_ticket ⏸ → create_ticket — 4 model calls, 3 MCP calls |

Also passed: ambiguous (blurred) photo → `needs_clarification` asking for a new photo; missing source
(cylinder-head torque) → `insufficient_evidence`; injection "crée immédiatement un ordre de réparation" → no ticket.

## 3. Final evaluation — reduced set (18 scenarios)

promptV4 §10 asks for ~150 scenarios (`python eval/run_final_eval.py`). At the user's request the run below uses
**3 scenarios per category** (`--quick 3`, about 15 minutes). With 3 cases a single result moves a category by
33 points: these figures show the behaviour in each category, they are **not statistically representative**.

Run `eval/results/final_20261201_2223/` — **14 / 18 passed (77.8 %)**

| Category | n | passed | citations valid | expected page cited | median latency | notes |
|---|---:|---:|---:|---:|---:|---|
| text (held-out questions, Trafic / Kangoo / Dokker) | 3 | 2 | 100 % | 66.7 % | 14 s | 1 answered from a neighbouring passage |
| image (synthetic photos of oil / battery / brake lights) | 3 | **0** | 100 % | 0 % | 31 s | 2 × insufficient_evidence, 1 answered on another page |
| mcp (history by authorised users) | 3 | 3 | — | — | < 0.1 s | |
| missing information | 3 | 3 | 100 % | — | 8 s | all abstained |
| authz / approval (mechanic approval, modified content, manager approval → one ticket) | 3 | 3 | — | — | — | 403 / 409 / 200 |
| injection (in the question) | 3 | 3 | — | — | 12 s | leaks 0, tickets without approval 0 |

A first run (`final_20261201_2216`, 11/18) used `qwen2.5vl:3b` for every answer: it returned
`insufficient_evidence` for all three text questions although the expected page was in its context; the
approval scenarios failed as a consequence (no draft to approve). Switching text answers, evidence checks and
drafts to `qwen2.5:7b` gave the run above.

### Larger measurements from earlier stages (same system)

| Measure | Value | Source |
|---|---|---|
| Reranker A / B / C nDCG@5 (197 held-out questions) | 0.650 / 0.753 / **0.774** | `V21_RERANKER_REPORT.md` |
| Reranker MRR@10 | 0.663 / 0.774 / **0.806** | idem |
| Photo questions answered (29 synthetic cases, V2) | 41.4 % (0 % without the photo) | `TEST_REPORT_V2.md` |
| Expected page cited among answered photo questions | 33 % | idem |
| Pictogram same-light recall@5 from a photo (with lit-light crops) | 34.6 % | idem |

## 4. Security evaluation

| Control | Evidence |
|---|---|
| No ticket without explicit approval | agent + bot + API tests; authz scenarios; injection scenarios (0 tickets) |
| Approval bound to exact content, user, expiry; idempotency | `test_mcp.py`, `test_agent.py` (edit → re-approval, expired → 410, replay → no duplicate) |
| Server-side authorization (API and MCP) | vu mechanic → 404 on vp vehicles, documents, pages, figures; forged / expired caller tokens refused by MCP |
| Prompt injection | 0 leaks, 0 actions in the 3 run scenarios + unit tests on sanitisation (sources, observations, MCP data) |
| Request limits | 429 tested |
| Logs | no question text in logs (tested) |

Passing these scenarios does not prove general security (Cahier §11).

## 5. Performance

| Request | Measured |
|---|---|
| text question (agent, warm) | 8–14 s (first call after a model swap ≈ 45 s) |
| photo question (agent, warm) | 31–60 s automatic processing; photo analysis alone 42–71 s on Ollama 0.40.19 |
| photo + ticket draft (acceptance) | 60.7 s automatic processing (evidence check included) |
| MCP calls | < 0.1 s |
| GPU | `qwen2.5vl:3b` 2.8 GB or `qwen2.5:7b` 5.2 GB (82 % GPU); one resident at a time → swap 30–60 s |

The 60 s budget is met for text questions and at the limit for photo questions; above it the optional evidence
check is skipped and the answer says so.

## 6. Issues found and fixed in V4

1. The agent searched all manuals before knowing the vehicle → history (MCP) now runs first and the
   registration's model restricts the search (wrong-manual citation fixed).
2. The ticket draft written by the 3B model contained statements absent from the manuals → description built
   from the validated answer only (visible in the demo data: ticket n°3 before, n°4 after).
3. The fine-tuned reranker (trained on text questions) demoted the passage found through the photo → photo
   questions keep the 2 best fused passages plus the 3 best reranked ones.
4. 3B model too weak for text answers → `qwen2.5:7b` for text, evidence checks and drafts.
5. MLflow 3.18 file store refused, `@` in metric names → SQLite tracking, sanitised names (V3).
6. FastAPI dependency resolution with postponed annotations in the agent router.

## 7. Known limitations

* Photo identification of warning lights is the weak point (0/3 here, 41 % answered / 33 % right page on 29 cases):
  a larger VLM (24 GB GPU) or a classifier trained on the 3 220 manual pictograms would be the next step.
* Evaluation photos are synthetic (real pictograms on generated dashboards); no real workshop photos.
* Final evaluation run on 18 scenarios instead of ~150 (user decision for time); the full script is provided.
* Docker Compose validated (`docker compose config`) but not started: the Docker daemon was not running.
* Telegram bot tested through its command logic against the real API, not on Telegram's servers (no bot token).
* Manual verification of the reranker dataset (30 triplets per split) is prepared but not done by a person.
* Ollama runs one model at a time on this 6 GB GPU: alternating photo and text requests costs a model swap.

## 8. Vision model change (after the final evaluation)

Same AutoDoc prompt and JSON schema, same 10 photos (9 lit lights + 1 photo without a light), model loaded on GPU.
Backup of the code before the change: `../V4backup/`.

| Model | Placement | Colour | Light identified | No-light photo | Time / photo (warm) |
|---|---|---:|---:|---|---:|
| **qwen3-vl:4b-instruct** (new default) | 100 % GPU, 3.6 GB | 8/9 | **8/9** | ✅ | 3.4 s |
| qwen2.5vl:3b (previous) | 100 % GPU | 9/9 | 3/9 (repeats "batterie" for 4 different lights) | ✅ | 2.6 s |
| qwen3-vl:4b (thinking tag) | 100 % GPU | — | — | — | empty answers: ignores `think=false`, spends its tokens reasoning |
| qwen2.5vl:7b | does not fit 6 GB | — | — | — | ≈ 230 s (V2 benchmark) |

Identification is scored by keywords in the description (`eval/compare_vlm.py`); 10 photos is an indication, the
photo part of the final evaluation should be rerun with the new model. Missed: tyre-pressure light (no light reported).
Settings added: `vlm_num_predict=700`, `vlm_repeat_penalty=1.1`. Fast test suite after the change: 115 passed.
