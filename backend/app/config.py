"""Project paths and settings loaded from the environment."""

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
load_dotenv(REPO_ROOT / ".env")

# On Vercel only backend/ is deployed, and only the temp folder can be written to. The build puts the filing
# metadata in backend/data (scripts/fetch_metadata.py).
ON_VERCEL = bool(os.getenv("VERCEL"))
# A server anyone can reach: no /llm/test, only the default retrieval config, and a daily question limit.
PUBLIC = ON_VERCEL or os.getenv("PUBLIC_DEMO", "0") == "1"

DATA_DIR = (BACKEND_DIR if ON_VERCEL else REPO_ROOT) / "data"
CACHE_DIR = Path(tempfile.gettempdir()) / "zecho_cache" if ON_VERCEL else REPO_ROOT / ".cache"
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
LLM_CACHE_DIR = CACHE_DIR / "llm"  # one JSON file per (model, prompt, settings)
