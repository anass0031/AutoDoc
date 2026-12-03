# AutoDoc V2 — test and evaluation report (L2.1, L2.2, L2.6)

Date: 2026-12-01 · Windows 11, Python 3.14.6, RTX 3060 Laptop 6 GB, PyTorch CPU build ·
Ollama 0.18.3 → 0.40.19 (auto-updated during the session, see latencies) · `qwen2.5vl:3b`.

## Index

| Collection | Content |
|---|---|
| `autodoc_v1_text` | 5 523 passages from 10 manuals (5 Dacia: 2 443, 5 Renault: 3 080), BGE-M3 |
| `autodoc_v2_figures` | **8 748** figures and pictograms (3 220 pictograms; 7 831 with a caption), CLIP image vector + BGE-M3 caption vector |
| object store `data/figures` | 8 748 PNG renders (480 MB) |

Figure extraction found the three kinds of pictograms on the real manuals (checked by a test on the
oil-pressure page of each kind): embedded images (Sandero 3, Renault manuals), pictogram fonts (Dokker,
Duster, Sandero 2) and vector drawings (Sandero/Logan/Jogger). Figure indexing: 245–367 s per manual (CPU).

## Automated tests

| Suite | Result |
|---|---|
| `pytest` (unit, API, figures, image input, RRF, multimodal workflow with scripted VLM/LLM outputs) | **77 passed** |
| `pytest -m slow` (BGE-M3) | passed (3) |
| `pytest -m integration` — V1 acceptance on the V2 index | passed |
| `pytest -m integration tests/test_v2_acceptance.py` — **promptV2 acceptance**: synthetic photo of the Sandero 3 oil-pressure light → analysed, answered with a citation of the Sandero 3 manual; landscape photo → not answered | **2 passed** |

## Evaluation dataset (`eval/build_dataset.py`)

29 cases, all **synthetic** (`"synthetique": true`): each image is a real manual pictogram, coloured with the
ISO 2575 colour of the light, composited on a generated dashboard under a condition; seeds recorded.

| Category | n | Content |
|---|---:|---|
| clear | 11 | 8 lights (oil pressure, battery, brake circuit, ABS, fuel, tyre pressure, low/high beam), 3 with the vehicle named |
| similar | 4 | the nearest pictogram by CLIP with a different meaning |
| low_quality | 6 | blur, dark, tiny (150×100), glare, rotated, noise |
| no_vehicle | 3 | light described by several manuals, vehicle not given |
| conflicting | 2 | precise figure asked (remaining km, tyre pressure) without the model |
| no_doc | 3 | landscape, red heart on a dashboard, text with an injection |

## Results (observed, `eval/results/`)

### Retrieval, no generative model (`v2_retrieval_crops`)

| | picto same-light R@5 | page hit@5 photo | page hit@5 same question without photo |
|---|---:|---:|---:|
| whole photo only (first run) | 11.5 % | 19.2 % | 11.5 % |
| **whole photo + lit-light crops** (`vision/localize.py`) | **34.6 %** | **30.8 %** | 11.5 % |

Finding: CLIP on the whole photo is dominated by the dashboard; cropping the lit lights and normalising them
to the manuals' monochrome style triples pictogram recall. CLIP's text encoder alone is weak on pictograms
(scores ≈ 0.24 for any query) — figure captions (BGE-M3) carry the text→figure search.

### Full answers — photo vs text-only (29 cases each)

| Prompt | Mode | status as expected | answered | expected page cited (of answered) | answered on a wrong page | VLM colour correct | median latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `answer_v2` | photo | 58.6 % | **0 %** | — | 0 | 50 % | 30.5 s |
| `answer_v2` | text only | 62.1 % | 0 % | — | 0 | — | 5.3 s |
| **`answer_v2_1`** | photo | 55.2 % | **41.4 %** | 33.3 % | 8 | 50 % | 29.3 s |
| `answer_v2_1` | text only | 13.8 % | 0 % | — | 0 | — | 5.0 s |

* With `answer_v2` the 3B model returned `needs_clarification` for every case and added statements absent from
  the manuals ("niveau d'huile bas" for the oil-*pressure* light). `answer_v2_1` (near-extractive answer,
  "answered" as soon as a source describes the light) fixes the status; `answer_v2` is kept for reproducibility.
* The photo adds information the question alone does not carry: without it, the vague question is never answered.
* Accuracy is limited: among answered photo cases, the expected manual page is cited in 1 case out of 3; the
  others cite a similar but different light (e.g. traction-battery passage for the 12 V charge light). Every
  citation is still a real page of a real manual (validator), but the *identification* can be wrong — hence the
  mandatory uncertainty "identification fondée sur l'analyse visuelle de la photo".
* VLM colour recognition: 50 % overall, 64 % on clear photos (orange often reported as "jaune").

### Latency and resources

| Measure | Ollama 0.18.3 (VLM on CPU) | Ollama 0.40.19 (VLM on GPU, 2.8 GB) |
|---|---:|---:|
| photo analysis (warm) | ≈ 30 s | 42–71 s |
| full photo question (`/v2/ask`, 2 model calls) | ≈ 29 s (eval median) | 82–124 s |
| text question (`/v2/ask`) | ≈ 5 s | 23 s |
| cold start (model load) | 100–130 s | ≈ 60 s |

The 60 s budget is met on 0.18.3 and exceeded on 0.40.19 for photo questions; the response then carries the
uncertainty "Traitement plus long que le budget". The VLM and the answer now use the same context size
(4 096) — different sizes made Ollama reload the model between the two calls.

## Bugs found and fixed during V2

1. Constrained JSON decoding let the VLM omit fields that had defaults (it dropped `voyants`) → every field is
   *required* in the schemas sent to models.
2. The VLM judged legibility before describing → field order "describe first, judge last".
3. The VLM added interpretations ("ce qui signifie que…") to observations → interpretive clauses removed.
4. Pictogram-detection, RRF duplicate handling, blank-region filter, sanitisation of all tag-like sequences.
5. `register()` reset `index_version` and forced full re-embedding of unchanged manuals (also fixed in V1).
6. Whole-photo CLIP search → lit-light crops.
7. `answer_v2` over-asked for clarification and embellished → `answer_v2_1`.

## Remaining work (V2.1 and later)

Reranker (V2.1), better light identification (larger VLM on a bigger GPU, or a pictogram classifier trained on
the 3 220 manual pictograms), real workshop photos for evaluation, generative restoration module (Cahier EF-11).
