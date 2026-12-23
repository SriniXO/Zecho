<div align="center">

# Zecho


</div>

Zecho is a retrieval-augmented generation (RAG) system that answers natural-language questions over SEC filings (10-K, 10-Q, 8-K, earnings releases) with **page-level citations** and **measured accuracy**. It uses only pre-trained models, with no fine-tuning.

Finding one figure in a 300-page filing by hand takes 10 to 20 minutes. General-purpose chatbots answer fast but often give wrong numbers, figures from the wrong fiscal year, or claims with no source. Zecho answers in seconds, cites the exact page for every claim, does arithmetic in Python instead of in the LLM, checks that every number in the answer appears in the evidence, and **abstains instead of guessing**. Accuracy is reported against the public [FinanceBench](https://github.com/patronus-ai/financebench) benchmark, so users know how far to trust it.

<div>

## What It Does

- **Structure-Aware Chunking:** Page-bounded chunks that keep financial tables whole, with the table header repeated on every table chunk and section tags (Item 1A, 7, 8).
- **Hybrid Retrieval:** bge-m3 dense vectors and BM25 sparse vectors in Qdrant, fused with Reciprocal Rank Fusion (RRF), then reranked by a cross-encoder (bge-reranker-v2-m3).
- **Metadata Filters:** Company and fiscal period read from the question, so near-identical filings from different years are not confused.
- **LangGraph Agent:** Query router (numeric / narrative / multi-part), multi-part question splitting, a Python calculator for growth, ratios and margins, a numeric self-check with one query-rewrite retry, and abstention.
- **Page Citations:** Every answer cites numbered sources that map to a filing and a page, checked against FinanceBench's evidence pages.
- **Measured Accuracy:** An evaluation harness runs one config per ablation row and reports accuracy, abstention rate, page Recall@5, MRR, latency and tokens.
- **Free to Run:** Embeddings and reranker run locally on CPU; the LLM is any OpenAI-compatible provider (Groq's free tier by default), with every call cached and 429s retried.

</div>

## Documentation

<div align="center">

[API Endpoints](docs/ENDPOINTS.md) |
[Data Sources](docs/SOURCES.md) |
[Project Plan](docs/TODO.md) |
[Contributor Guide](CLAUDE.md)

</div>

## Tech Stack

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Model_Wrappers-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Dense_%2B_Sparse-DC244C?style=flat-square)
![Groq](https://img.shields.io/badge/Groq-LLM_Inference-F55036?style=flat-square)
![gpt-oss](https://img.shields.io/badge/Model-gpt--oss--20b-6366F1?style=flat-square)
![bge-m3](https://img.shields.io/badge/Embeddings-bge--m3-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![bge-reranker](https://img.shields.io/badge/Reranker-bge--reranker--v2--m3-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![PyMuPDF](https://img.shields.io/badge/PyMuPDF-PDF_Parsing-0A66C2?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-166_passing-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![FinanceBench](https://img.shields.io/badge/Benchmark-FinanceBench-059669?style=flat-square)
![React](https://img.shields.io/badge/React-Frontend_(planned)-61DAFB?style=flat-square&logo=react&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

</div>

## How It Works

```mermaid
flowchart LR
    Q[Question] --> R{Router}
    R -->|filters: company + period| S[Hybrid search<br/>bge-m3 + BM25, RRF]
    S --> RR[Reranker<br/>top 30 → 5]
    RR --> A[LLM via any OpenAI-compatible API<br/>answer from context only]
    A --> C{Numeric self-check}
    C -->|every number found| OK[Answer + page citations]
    C -->|unsupported number| RW[Rewrite query, retry once]
    RW --> S
    C -->|still unsupported| AB[Cannot answer]
```

Offline, each filing is parsed page by page with PyMuPDF, cut into chunks (tables kept whole), embedded once with bge-m3 and stored in Qdrant with its company, period, section and page.

## Repository Layout

```text
Zecho/
  backend/
    app/
      ingest/          PDF parsing, doc-name metadata, fixed and section/table chunking
      retrieval/       embeddings, Qdrant index, BM25, RRF, reranker, metadata filters, query rewrite
      llm/             LLM wrapper for any OpenAI-compatible provider (cache + rate-limit retries) and answer prompt
      agent/           LangGraph graph: router, calculator, self-check
      api/             FastAPI app (/health, /llm/test, /ask)
    eval/              run_eval.py, scoring, faithfulness, configs/ (one YAML per ablation row), results/
    scripts/           download, split, parse, chunk, embed, index, extract tables, failure reports
    notebooks/         embed_chunks_colab.ipynb (embed the corpus on a free Kaggle/Colab GPU)
    tests/             pytest suite (see docs/TESTS.md)
    environment.yml    conda environment
  frontend/            React + Vite (Ask page and Eval Results page, in progress)
  data/                FinanceBench files, PDFs, processed pages and chunks (git-ignored), splits (committed)
  docs/                endpoints, tests, data sources, project plan
  docker-compose.yml   Qdrant
  start.cmd            Windows: start Qdrant + the API in one step
```

## Prerequisites

- Miniconda (Python 3.11)
- Docker Desktop (for Qdrant; not needed to run the app once it uses [Qdrant Cloud](#without-docker-qdrant-cloud))
- An LLM API key (each team member uses their own): a free Groq key from [console.groq.com](https://console.groq.com), or a key from Nebius, OpenAI, OpenRouter or any OpenAI-compatible provider
- About 5 GB of disk for model files, and a laptop CPU is enough (no GPU needed)

## Local Setup

Create the conda environment (named `rbac` here, which is what `start.cmd` expects):

```bash
conda env create -f backend/environment.yml -n rbac
conda activate rbac
```

Create your `.env` in the repo root from the example:

```bash
cp .env.example .env
```

## Environment

```env
# LLM: any OpenAI-compatible provider (Groq, Nebius, OpenAI, OpenRouter, Together, Fireworks, DeepInfra,
# Ollama, ...). Each team member uses their own key. Never share or commit it.
LLM_API_KEY=your-key
# The provider is recognised from the key (gsk_ = Groq, v1. = Nebius, sk-or- = OpenRouter, sk- = OpenAI).
# Set it when it is not, or point at any other OpenAI-compatible server:
# LLM_PROVIDER=nebius
# LLM_BASE_URL=https://my-server/v1
# Optional: the model for every call (providers name models differently; list yours with
# `python -m scripts.llm_models`). Default: the model pinned in the eval config (openai/gpt-oss-20b).
# LLM_MODEL=openai/gpt-oss-20b

# Qdrant
QDRANT_URL=http://localhost:6333
# Optional: where Hugging Face model files go (bge-m3 + reranker, ~4 GB)
# HF_HOME=D:/hf_cache

# Optional: retrieval + LLM settings /ask uses by default (a name in backend/eval/configs/)
# ASK_CONFIG=08_fast_dense_filter   (default; 06_contextual_prefix = reranked, ~45 s a question on CPU)
```

## Build the Data and Index

Run from `backend/`. PDFs and generated files are git-ignored, so each person builds them once. One command
does every step and skips the ones already done, so it is safe to rerun after a crash or a pull:

```bash
docker compose up -d qdrant               # from the repo root
python -m scripts.build_all --status      # what is built and what is missing (changes nothing)
python -m scripts.build_all               # build what is missing
```

| Step | What | Skipped when |
|---|---|---|
| 1 | FinanceBench files + the 84 filings (~166 MB) | the files are there |
| 2 | Page text -> `data/processed/pages/` | the filing is parsed |
| 3 | Tables -> `data/processed/tables/` (~2 h on CPU) | the filing is extracted |
| 4 | Chunk files: `fixed_800_100` (rows 1-4), `section_800_100` (row 5), `section_800_100_prefix` (row 6) | the file exists |
| 5 | bge-m3 vector for every chunk text | every text is in the cache |
| 6 | One Qdrant collection per chunk file | the point count is right **and** sampled stored vectors equal the cache |

Step 5 does not embed on a laptop by default: the corpus takes ~8.6 h on CPU but ~40-75 min on a free Kaggle T4.
When vectors are missing, the command writes only the missing texts to `data/processed/chunks/to_embed.jsonl`
and stops (exit code 2). Upload that file to `backend/notebooks/embed_chunks_colab.ipynb` on Kaggle or Colab,
put the `shard_colab_*.npz` it makes in `data/processed/embeddings/BAAI__bge-m3/` (or get the shards from a
teammate), and run the command again. `--cpu-embed` embeds on this machine instead. Vectors are cached by text,
so unchanged chunks are never embedded again.

Step 6 checks stored vectors, not just counts, because Qdrant storage on a Windows bind-mounted folder came
back from every restart with all vectors set to zero (search then returns random pages with no error).
`docker-compose.yml` now uses a Docker named volume, which keeps them.

Single steps, if needed: `scripts.download_data`, `parse_pdfs`, `extract_tables [--workers 2]`,
`chunk_docs [--kind section] [--prefix]`, `embed_chunks [--verify 5] [--export]`, `build_index --chunks NAME --recreate`,
and `check_evidence_pages` / `check_table_pages` to check evidence pages against the parsed text and tables.
`python -m scripts.build_all --only fixed_800_100` builds one chunking.

## Running Locally

On Windows, one step starts Qdrant and the API (Ctrl+C stops both):

```bash
start.cmd
```

Or by hand:

```bash
docker compose up -d qdrant               # from the repo root
cd backend
uvicorn app.api.main:app --reload --port 8000
```

The app runs on:
* API: `http://localhost:8000` (interactive docs at `http://localhost:8000/docs`)
* Qdrant dashboard: `http://localhost:6333/dashboard`

### Without Docker: Qdrant Cloud

A free Qdrant Cloud cluster (1 GB) can hold the collection `/ask` searches. Put its URL and API key in `.env` as
`QDRANT_CLOUD_URL` and `QDRANT_API_KEY`, then copy the local index once, from `backend/` with the local Qdrant running:

```bash
python -m scripts.push_to_cloud           # safe to rerun: skips chunks already there, then checks the copy
```

From then on `start.cmd` skips Docker. A collection that is not in the cloud (the other ablation rows) is still
searched locally. Free clusters are suspended after a week without use and deleted after four, so keep the local index.

### Without the local embedding model: Cloudflare Workers AI

Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in `.env` (dashboard -> Workers AI -> Use REST API) and questions
are embedded by Cloudflare's hosted bge-m3. Its vectors match the local model's (cosine >= 0.9999 on the 50 tuning
questions, same top 5 for all of them), so the index is unchanged. The question text is sent to Cloudflare. Configs
with a reranker, such as `06_contextual_prefix`, still load that model locally; the default `08_fast_dense_filter` does not.

## Asking a Question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "By how much did Pepsico increase its unsecured five year revolving credit agreement on May 26, 2023?"}'
```

```json
{
  "answer": "$400 million ... an increase of $400 million [2].",
  "abstained": false,
  "citations": [{"doc_name": "PEPSICO_2023_8K_dated-2023-05-30", "page": 1, "page_label": 2}],
  "sources": [{"n": 1, "doc_name": "...", "page": 1, "text": "..."}],
  "config": "04_hybrid_rerank_filter",
  "model": "openai/gpt-oss-20b",
  "cached": false,
  "latency_ms": 45345.1
}
```

Optional fields: `"agent": true` runs the LangGraph agent, and `"config": "01_dense_fixed"` picks another eval config (much faster: no reranker). `page` is zero-based like FinanceBench; `page_label` is the page number people see.

## API Overview

```text
GET  /health       server is up (no AI call)
GET  /llm/test     the configured LLM is reachable
POST /ask          question -> answer with page citations
```

## Team

| | GitHub | |
|---|---|---|
| Srinivasan | [SriniXO](https://github.com/SriniXO) | 
| rshd123 | [rshd123](https://github.com/rshd123) | 
