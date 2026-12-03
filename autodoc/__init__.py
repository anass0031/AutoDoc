"""AutoDoc — documentary assistant for Dacia / Renault workshop mechanics.

V1: text RAG over authorized PDF manuals (ingestion, BGE-M3 + Qdrant index,
LangChain RAG chain, FastAPI backend, Streamlit frontend).
V2: multimodal RAG — dashboard photo analysis (Qwen2.5-VL), manual figures and
pictograms indexed with CLIP, text + image retrieval fused by RRF.
V2.1: multilingual cross-encoder reranker (none / original / fine-tuned), reproducible adaptation.
V3/V4 (promptV4): LangGraph agent, MCP maintenance server and client, human approval of repair
orders, Telegram bot, Docker Compose deployment, final evaluation.
"""

__version__ = "3.0.0"
