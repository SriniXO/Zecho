"""Project paths and settings loaded from the environment."""

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = DATA_DIR / "pdfs"
SPLITS_DIR = DATA_DIR / "splits"
PROCESSED_DIR = DATA_DIR / "processed"
PAGES_DIR = PROCESSED_DIR / "pages"

QUESTIONS_FILE = RAW_DIR / "financebench_open_source.jsonl"
DOCUMENTS_FILE = RAW_DIR / "financebench_document_information.jsonl"

FINANCEBENCH_RAW_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
# Optional Qdrant Cloud cluster. When set, questions are searched there (no Docker needed); the index-building
# scripts keep using QDRANT_URL. Filled from the local index with `python -m scripts.push_to_cloud`.
QDRANT_CLOUD_URL = os.getenv("QDRANT_CLOUD_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip() or None

# Optional Cloudflare Workers AI. When both are set, live questions are embedded by its hosted bge-m3 (same vectors
# as ours) and the 2.3 GB model is not loaded here. Chunks are always embedded with the local, pinned model.
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()

# Optional private Hugging Face dataset with the filings (pdfs/{doc_name}.pdf). A PDF that is not in PDF_DIR is
# downloaded from it when its page is first opened, so a server does not have to hold all 84.
DATA_REPO = os.getenv("DATA_REPO", "").strip()  # e.g. your-name/zecho-data
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()  # a read token is enough
PDF_CACHE_DIR = Path(tempfile.gettempdir()) / "zecho_pdfs"

# LLM: any OpenAI-compatible provider (Groq, Nebius, OpenAI, OpenRouter, ...). Each team member uses their
# own key in their own .env (LLM_API_KEY, LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL): see app/llm/providers.py.
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "5"))  # retries with backoff on HTTP 429 / 5xx
LLM_CACHE_DIR = REPO_ROOT / ".cache" / "llm"  # one JSON file per (model, prompt, settings)
