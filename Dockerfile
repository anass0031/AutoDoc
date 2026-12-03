# AutoDoc — one image for the Python services (api, mcp, bot). The React web app has its own image (frontend/Dockerfile).
# CPU PyTorch wheels keep the image small; the VLM/LLM run in Ollama on the host (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-fra curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && pip install -r requirements-docker.txt

COPY autodoc ./autodoc
COPY prompts ./prompts
COPY config/manuals.yaml config/reranker.yaml config/users.example.yaml ./config/
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 autodoc && mkdir -p /app/data /models && chown -R autodoc /app /models
USER autodoc

EXPOSE 8000 8765
CMD ["uvicorn", "autodoc.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
