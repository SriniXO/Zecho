import os

# Before any app import: the developer's own .env must not change what the tests see (it never overrides these).
os.environ["ASK_CONFIG"] = "08_fast_dense_filter"
os.environ["LLM_MODEL"] = ""

import pytest  # noqa: E402

from app import config  # noqa: E402


@pytest.fixture(autouse=True)
def no_cloud_services(monkeypatch):
    """Tests never reach Qdrant Cloud, Cloudflare or Hugging Face, whatever the developer's own .env sets."""
    for name in ("QDRANT_CLOUD_URL", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "DATA_REPO", "HF_TOKEN"):
        monkeypatch.setattr(config, name, "")
    monkeypatch.setattr(config, "PUBLIC", False)
