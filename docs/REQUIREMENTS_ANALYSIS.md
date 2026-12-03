# AutoDoc — requirements analysis (V1 kick-off)

Sources read in full:

| File | Nature | Notes |
|---|---|---|
| `Cahier_des_charges.tex` / `.pdf` | AutoDoc specification v1.0 (14 p.) | PDF is the compiled TeX (contents checked identical) |
| `Feuille_de_route.tex` / `.pdf` | AutoDoc roadmap (2 p.) | PDF is the compiled TeX |
| `Feuille de route du projet IA Générative Multi Modale et Agentique.pdf` | Supervisor's roadmap for the reference project **MAINTiDOC** (5 p.) | generic maintenance domain |
| `Projet IA Générative Multi Modale V2.pdf` | Supervisor's project brief **MAINTiDOC** (10 p.) | generic maintenance domain |
| `promptV1.md` … `promptV4.md` | Implementation prompts per version | |

**Primary source of truth for AutoDoc:** `Cahier_des_charges` (most detailed, AutoDoc-specific), then
`Feuille_de_route`, then `promptV*.md`. The two MAINTiDOC PDFs are the supervisor's generic brief;
AutoDoc is its automotive instantiation (Dacia / Renault workshop).

## 1. Objective

Assist workshop mechanics: answer French technical questions from official Dacia / Renault manuals
(later: with a dashboard photo), with verifiable citations (manual, page, element), consult vehicle
history via MCP and prepare repair orders that require a workshop manager's approval.
The system never drives a vehicle, never guarantees a diagnosis, never creates an order without
approval, and abstains when no accessible source supports an answer.

## 2. Roadmap (6 weeks, 4 increments of ONE application)

| Step | Weeks | Version | Weight | Validation criterion |
|---|---|---|---|---|
| 1. Documentary base + text RAG | 1 | **V1** | 20 % | a question gets an answer citing the manual and page |
| 2. Multimodality + reranker fine-tuning | 2–3 | V2 (+ "V2.1" in the prompts) | 30 % | a photo yields a sourced answer or a clarification |
| 3. LangGraph agent + MCP | 4 | V3 | 30 % | history consulted, ticket created after approval |
| 4. Web + Telegram + deployment | 5–6 | V4 | 20 % | web or Telegram: photo → sourced answer → approved ticket |

## 3. V1 scope (what this increment implements)

Functional requirements tagged V1 in the Cahier des charges §4:

| Ref | Requirement | V1 implementation |
|---|---|---|
| EF-01 | Extract text and tables from PDFs, local OCR for scanned pages | PyMuPDF block extraction; Tesseract OCR via PyMuPDF for pages without a text layer (reported as skipped when Tesseract is absent) |
| EF-02 | Chunk manuals, keep document, version, model, year, page, element id, position, access groups | `autodoc/ingestion/chunker.py`; every chunk carries all fields + bbox |
| EF-03 | Replace pictogram-font characters by `[pictogramme]` | `NuN-*`/`NuP-*` fonts, Private-Use-Area code points and small inline images → marker |
| EF-05 (text part) | Search passages | BGE-M3 + Qdrant |
| EF-06 | Filter by user groups **before** search | Qdrant payload filter inside the query |
| EF-07 (text part) | Restrict to the vehicle chosen or named in the question | selection menu / API field / detection in the question (`vehicle_tags`) |
| EF-12 | French answer in validated JSON (Pydantic) | `AnswerResponse`; LLM constrained by JSON schema, then validated |
| EF-13 | Cite manual, page and element for each claim; refuse citations to non-retrieved elements | `[n]` markers mapped to retrieved chunks only; invalid ones stripped |
| EF-15 | Abstain without relevant accessible source | relevance threshold before the LLM + downgrade of unsourced answers |
| EF-16 (text part) | Show the cited page with the element framed | `GET /documents/{id}/pages/{n}/image?element_id=` |
| EF-22 (V1 part) | Web interface: login, question, answer, cited pages | Streamlit |

Deliverables L1.1–L1.6: framing note & architecture (`docs/`), ingestion pipeline, Qdrant index with
metadata, FastAPI + RAG chain, Streamlit demo, documentary & access test report (`docs/TEST_REPORT_V1.md`).

Explicitly **out of V1** (per promptV1 and the user's instruction): VLM / photo analysis, figures &
CLIP, RRF, reranker & fine-tuning, LangGraph, MCP, tickets & approval, Telegram, full Docker stack,
PostgreSQL, MinIO, MLflow, 150-scenario evaluation.

## 4. Requirements V1 must not block (future versions)

* **V2**: a second Qdrant collection for figures (`autodoc_v2_figures`), CLIP encoder, image storage
  (MinIO), VLM-backed generator, extra response fields (`observations`, `visual_analysis`,
  `uncertainties`, `proposed_action`), element types `picto`/`figure`.
  → V1 keeps `Embedder`, `AnswerGenerator`, `QdrantStore` behind small interfaces; `Citation.element_type`
  and `Versions.reranker` already exist.
* **V2.1**: reranker between retrieval (top-k = 20) and context (top-n = 5) → V1 already separates the two.
* **V3**: LangGraph nodes reuse `RAGPipeline.retrieve` / `answer`; budgets (≤ 6 model calls, ≤ 3 MCP
  calls, ≤ 60 s) — V1 uses one model call per question.
* **V4**: identities shared by web and Telegram (`users.yaml` with SHA-256 token hashes already),
  PostgreSQL (the `DocumentRegistry` interface is storage-agnostic), Docker Compose.
* **Cross-cutting rules**: documents treated as data (prompt-injection guard in the prompt and source
  sanitisation), metadata-only logging, secrets out of Git, versions (model/prompt/index) in every answer.

## 5. Inconsistencies and ambiguities found

| # | Topic | Conflict | Resolution in V1 |
|---|---|---|---|
| 1 | **Corpus size** | AutoDoc roadmap & promptV1: 5–10 manuals. MAINTiDOC brief/roadmap: 30–50 documents. Cahier: 5 for development + 45 in `config/sources_45.yaml`. | V1 indexes the 5 development manuals (1 724 pages — matches the Cahier). `config/sources_45.yaml` does not exist in the repository; the manifest format (`config/manuals.yaml`) is ready for more. |
| 2 | **State of progress** | Cahier "État d'avancement" says *V1 terminée, 28 tests, Recall@5 = 1.00 on 21 questions; V2 en cours, 59 tests, 3 475 figures*. | **No code, index or data existed in the directory.** These figures cannot be reproduced and are not reused; V1 was built from scratch here. |
| 3 | **Version numbering** | Roadmaps: V1–V4 = 4 steps. Prompts: V1, V2, **V2.1** (reranker), and promptV4 titled "V3" but covering LangGraph+MCP **and** web/Telegram/Docker (= roadmap V3+V4). | Roadmap numbering is used in docs; promptV3 = second half of roadmap V2, promptV4 = roadmap V3 + V4. |
| 4 | **"Four-week roadmap"** | The roadmap is 4 *steps* over **6 weeks** (V4 = weeks 5–6). The MAINTiDOC brief has yet another 6-week split (week 2 ingestion, week 5 reranker). | Followed the AutoDoc roadmap (6 weeks, V1 = week 1). |
| 5 | **Answer statuses** | Cahier: `answered | no_source | needs_clarification`. promptV2: `answered | needs_clarification | insufficient_evidence`. | V1 uses the Cahier's values. To be reconciled in V2 (`insufficient_evidence` ≈ `no_source`). |
| 6 | **VLM size** | promptV2 and MAINTiDOC: Qwen2.5-VL-**7B**. Cahier: Qwen2.5-VL-**3B** 4-bit via Transformers (6 GB GPU; Ollama VLM ran on CPU). | V2 concern; hardware confirmed here: RTX 3060 Laptop 6 GB → the Cahier's 3B choice is the realistic one. |
| 7 | **V1 LLM** | Not specified for V1 (Cahier: "the same VLM analyses the photo and writes the answer", i.e. V2). | V1 uses a local text LLM via Ollama (`qwen2.5:7b`, same family), configurable (`AUTODOC_LLM_MODEL`). |
| 8 | **MCP tool parameter** | Cahier: `get_equipment_history(immatriculation)`. promptV4 / MAINTiDOC: `equipment_id`. | V3 concern; `equipment_id` = registration plate is a natural mapping. |
| 9 | **Metadata field names** | promptV1: `document_id, document_name, vehicle_brand, vehicle_model, vehicle_year, equipment_type, page_number, access_permissions`. Cahier adds version, element id, position. | V1 stores the union (plus `vehicle_tags`, `printed_page`, `section`, `bbox`, `content_hash`). |
| 10 | **Collection name** | Cahier: `autodoc_v2_text`. | V1 uses `autodoc_v1_text` (`AUTODOC_QDRANT_COLLECTION`); `index_version` is returned in every answer. |
| 11 | **Prompt file names** | MAINTiDOC: `answer_v1.yaml`; Cahier: `answer_v2.yaml`. | V1 ships `prompts/answer_v1.yaml`; V2 adds `answer_v2.yaml`. |
| 12 | **Bot** | MAINTiDOC: Telegram *or* Discord. AutoDoc: Telegram (aiogram). Command lists differ (`/start` missing in the Cahier, `/cancel` missing in the AutoDoc roadmap). | V4 concern; promptV4's list (union) is the reference. |
| 13 | **"Ticket" vs "ordre de réparation"** | Same object, two names. | V3 concern. |
| 14 | **Page numbers** | The Cahier cites `p112` for the oil-pressure light of the Sandero 3: that is the **PDF page**; the printed page is 110. | Citations give the PDF page (`page`) **and** the printed label (`printed_page`). |
| 15 | **EF-12 in V1 vs structured outputs in V2** | Cahier tags Pydantic JSON answers V1; roadmap lists Pydantic outputs in step 2. | V1 already returns validated JSON; V2 extends the schema. |
| 16 | **Embeddings device** | Cahier: BGE-M3 on GPU at indexing, CPU online. | The installed PyTorch is a CPU build: indexing runs on CPU (≈ 40 min for 2 444 chunks). Installing the CUDA build of PyTorch enables GPU indexing. |
| 17 | **Renault manuals** | The two families should be "particuliers" and "utilitaires" for Dacia **and** Renault. | Renault e-guide PDFs refused automated download (HTML challenge). The corpus is 5 Dacia manuals: 4 passenger-car + Dokker (utility). Renault manuals can be added through the upload endpoint or the manifest. |
