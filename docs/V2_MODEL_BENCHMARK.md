# V2 — vision model selection and resource benchmark

promptV2 §1: *"Check available GPU resources and model compatibility before selecting the inference
configuration. Do not assume that the selected hardware can run the model without benchmarking."*

## Hardware

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop, **6 GB** VRAM |
| RAM | 32 GB |
| PyTorch | 2.14.1, **CPU build** (no CUDA wheels installed) |
| Ollama | 0.18.3, models available: `qwen2.5vl:3b`, `qwen2.5vl:7b`, `qwen2.5:7b` |

Consequence of the CPU-only PyTorch: running Qwen2.5-VL through Transformers + bitsandbytes 4-bit on the
GPU (the Cahier's option) is not possible without reinstalling PyTorch with CUDA (~2.5 GB). Ollama was
therefore benchmarked.

## Measurements (2026-11-19, synthetic red oil-pressure light, JSON-schema output)

| Model | Image | Context | Placement reported by `ollama ps` | Cold call | Warm call (new image) | Output |
|---|---|---|---|---:|---:|---|
| qwen2.5vl:3b | 900×600 | 4096 | 10 GB, **100 % CPU** | 200 s (load 116 s + image encoding 77 s) | — | red, "bouteille d'huile" ✔ |
| qwen2.5vl:7b | 900×600 | 4096 | 13 GB, **100 % CPU** | 229–270 s | — | red, "récipient avec une croix" ✘ |
| qwen2.5vl:3b | 512×341 | 2048 | 10 GB, 100 % CPU | 131 s (load 103 s) | **32 s** (image tokens 273 → 9 s) | red, "huile avec une goutte" ✔ |
| qwen2.5vl:3b | 384×256 | 2048 | 10 GB, 100 % CPU | — | 20 s | declared *illisible* ✘ |
| `num_gpu: 99` forced | | | still 100 % CPU (ignored) | | | |

Other observations:
* Ollama reserves the vision compute graph (> 6 GB) and therefore places Qwen2.5-VL entirely on CPU on
  this GPU, as the Cahier des charges had already observed ("environ 2 minutes par photo").
* Loading `qwen2.5:7b` (text, GPU) **evicts** the VLM: this Ollama installation keeps one model resident.
  Re-loading the VLM afterwards took **107 s**. Alternating VLM / text model per request is not viable.
* Without a JSON schema the 3B model invented keys ("tire": …); schema-constrained decoding is required.

## Decision

| Setting | Value | Reason |
|---|---|---|
| `AUTODOC_VLM_MODEL` | `qwen2.5vl:3b` | 7B: ~4× slower on CPU and misread the pictogram |
| `AUTODOC_VLM_IMAGE_MAX_SIDE` | 512 | 384 px lost the pictogram; 512 px read it correctly at 32 s warm |
| `AUTODOC_VLM_NUM_CTX` | 2048 | enough for one image + prompt |
| `AUTODOC_ANSWER_MODEL_V2` | unset → the VLM itself | avoids a ~100 s model swap per request (single resident model) |
| `AUTODOC_VLM_KEEP_ALIVE` | 30m | keeps the VLM loaded between questions |
| `AUTODOC_ANSWER_WITH_IMAGE` | false | the observations are passed as text; sending the image again costs ~9 s more |

This matches the Cahier's architecture ("le même modèle analyse la photo et rédige la réponse").
V1's `/ask` endpoint still uses `qwen2.5:7b`; mixing V1 and V2 calls triggers model swaps.

### On a 24 GB GPU (initial Cahier target)

Set `AUTODOC_VLM_MODEL=qwen2.5vl:7b` (and optionally `AUTODOC_ANSWER_MODEL_V2=qwen2.5:7b` with
`OLLAMA_MAX_LOADED_MODELS=2` on the Ollama server). No code change is needed.

## GPU / memory consumption

| Component | Device | Memory |
|---|---|---|
| Qwen2.5-VL-3B (Ollama) | CPU | ~10 GB RAM while loaded |
| BGE-M3 | CPU | ~2.3 GB RAM |
| CLIP ViT-B/32 + multilingual text encoder | CPU | ~1.2 GB RAM |
| GPU | unused by V2 on this machine (Ollama keeps the VLM on CPU) | — |

End-to-end latencies of complete photo questions are reported in `docs/TEST_REPORT_V2.md`.

## Update — Ollama 0.40.19 (installed automatically on 2026-12-01)

The Ollama desktop app updated itself during the project. With 0.40.19 `qwen2.5vl:3b` runs **100 % on GPU**
(2.8 GB). Measured warm photo analysis: 42–71 s (vs ≈ 30 s on CPU with 0.18.3); full photo question 82–124 s;
text question 23 s. The model choice (3B, 512 px, same model for analysis and answer) is unchanged; the analysis
and answer context sizes are now identical (4 096) to avoid a reload between the two calls.
