# CLAUDE.md

Guidance for Claude Code (and human contributors) working in this repository.

## Project: Zecho

Zecho (working name in the original proposal: *FilingLens*) is a retrieval-augmented generation (RAG)
system that answers natural-language questions over SEC filings (10-K, 10-Q, 8-K, earnings releases)
with **page-level citations** and **measured accuracy**. It uses only pre-trained models: no fine-tuning.

### Who uses it

- **Financial analysts** at banks and investment firms
- **Equity research teams**
- Secondary: anyone who needs to verify a figure or disclosure in a long regulatory filing
  (credit analysts, auditors, finance students)

### Why they use it

- Finding one figure in a 300-page filing by hand takes 10 to 20 minutes.
- General-purpose chatbots answer fast but often give wrong numbers, figures from the wrong fiscal year,
  or claims with no source.
- Zecho answers in seconds, cites the exact page for every claim, does arithmetic in Python rather
  than in the LLM, checks that every number in the answer appears in the evidence, and **abstains instead
  of guessing**. Its accuracy is reported against a public benchmark, so users know how far to trust it.

### What makes it different from a basic PDF chatbot

1. Structure-aware chunking that keeps financial tables whole, with headers on every table chunk
2. Hybrid retrieval: BM25 + dense embeddings fused with Reciprocal Rank Fusion (RRF), then a cross-encoder reranker
3. Metadata filters on company, fiscal period and section, so near-identical filings from different years are not confused
4. LangGraph agent: query router, multi-part question splitting, a Python calculation tool, a numeric self-check, abstention
5. Quantitative evaluation on FinanceBench with an ablation study for every component

## Goal and scope (v1, 6 weeks)

**In scope:** filings covered by the FinanceBench open-source questions; hybrid search + reranker;
table-aware section chunking with company/year/section tags; LangGraph agent (routing, Python calculations,
numeric self-check, abstention); FastAPI service in Docker Compose; an evaluation script that runs every
pipeline version.

**Out of scope (v1):** access control (decide later), XBRL routing (stretch goal), hosting (decide later).

**Assumptions:** 12 to 15 hours a week, a free Groq API key per team member, a laptop with no GPU.

## Tech stack

| Part | Choice | Notes |
|---|---|---|
| Python environment | Miniconda (Python 3.11) | |
| PDF parsing | PyMuPDF (text, page by page); Docling (tables) | |
| Vector database | Qdrant, run in Docker | Stores dense + sparse vectors and chunk metadata (company, period, section, page) |
| Embeddings | BAAI bge-m3 via LangChain `HuggingFaceEmbeddings` | Free. The corpus was embedded once on a free Kaggle GPU and cached; queries are embedded locally on CPU |
| Keyword search | BM25 (or Qdrant sparse vectors) | Fused with dense results using Reciprocal Rank Fusion (RRF) |
| Reranker | BAAI bge-reranker-v2-m3 via LangChain `CrossEncoderReranker` | Local and free; slow on CPU, so rerank only the top 30-50 candidates |
| LLM | **Groq** (hosted open models, free tier), e.g. Llama 3.1 8B | Via `langchain-groq`; fast on a no-GPU laptop and $0. Pin the exact model ID in each eval config (check current IDs in the Groq console; Groq retires models). Temperature 0 |
| Agent orchestration | LangGraph | Router, multi-part question splitting, Python calculation tool, numeric self-check, abstention |
| Evaluation | Own eval script + RAGAS (faithfulness) | Runs one config per ablation row on the FinanceBench split |
| Backend | FastAPI | `/ask` endpoint |
| Frontend | React + Tailwind CSS | Ask page with page citations; Eval Results page |
| Local run | Docker Compose (API + Qdrant) | |
| Version control | Git + GitHub | |
| Hosting | To be decided | |
| Access control (RBAC) | To be decided | Build the normal (non-RBAC) version first |

**How LangChain is used:** only as wrappers for the LLM, embeddings and reranker. Chunking, hybrid fusion,
metadata filters and evaluation are our own code, so each ablation row is a config change and every step is
easy to inspect and debug. Not used: Haystack, LlamaIndex, Redis.

**Accounts / API keys:** Groq only (LLM): **each team member creates their own free key** at console.groq.com
and puts it in their own `.env` as `GROQ_API_KEY`. Never share or commit keys. Embeddings and reranker are local,
so they need no key.

**Groq free-tier limits:** RAG prompts are large (5 chunks of ~800 tokens), so the tokens-per-minute/day limits
bind first. Therefore:
- Cache every LLM call (keyed by model, prompt and settings) so reruns cost no tokens.
- Retry with backoff on HTTP 429 (rate limit) in the LLM wrapper.
- Tune retrieval rows on Recall@5 and MRR, which need no LLM calls; generate answers only when scoring accuracy.
- Judge numeric questions by exact match within 1% instead of an LLM judge where possible.
- Split long eval runs across team members (each on their own key) or across days.

## Dataset: FinanceBench

- Source: https://github.com/patronus-ai/financebench
- Paper: Islam, Kannappan, Kiela, Qian, Scherrer, Vidgen. *FinanceBench: A New Benchmark for Financial
  Question Answering*. 2023. arXiv:2311.11944
- Full benchmark: 10,231 questions about publicly traded companies. **We use the open-source sample: 150 questions.**
- The upstream README does not state a license; check before redistributing PDFs. PDFs are **git-ignored** here.
- **Where every data file comes from:** `docs/SOURCES.md` (readable: folder-by-folder sources, verification
  notes, and one row per filing with its FinanceBench PDF link and original company/SEC link) and
  `data/sources.csv` (the same per-filing table, machine-readable). Check these first when asked about data origin.

### Verified data facts (checked against the real files)

- 150 questions, exactly 50 per `question_type` (`metrics-generated`, `domain-relevant`, `novel-generated`).
- The questions use **84 of the 361 filings** (about 166 MB of PDFs); 35 questions have more than one evidence item.
- Evidence items use the key `doc_name` (not `evidence_doc_name`). Document metadata has `gics_sector`;
  `doc_type` values are lowercase: `10k`, `10q`, `8k`, `Earnings`, `10k_annualreport`. `doc_period` is the year
  only; the quarter appears only in the doc name.
- **`evidence_page_num` is zero-based and matches PyMuPDF page indices.** Verified: 189 of 189 evidence items match
  their stated page best (`scripts.check_evidence_pages`); 11 match only weakly because they sit on tables, where
  PyMuPDF text order is scrambled.
- Doc-name variants the parser handles: `JOHNSON_JOHNSON_2016_10K`, `BESTBUY_2024Q2_10Q`, `PG_2023_annualreport`,
  `AMCOR_2022_8K_dated-2022-04-26`, `..._dated_2023-02-21`, `MCDONALDS_8K_dated-2023-01-06` (no period),
  `PG_E_2023_EARNINGS-dated-2023-06-01`. Never "fix" upstream misspellings such as `ACTIVSIONBLIZZARD`: names are join keys.
- Splits: `data/splits/tune_50.json` (17/17/16 by type) and `data/splits/test_100.json` (33/33/34), seed 42.
  **Never tune prompts, thresholds or configs on the held-out 100.**

## Embedding notes

- Size chunks with the embedding model's own tokenizer (`AutoTokenizer` for `BAAI/bge-m3`), not tiktoken.
  tiktoken is still used to count LLM tokens for cost.
- bge-m3 accepts up to 8,192 tokens, so 800-token chunks fit. bge-small/base-en-v1.5 truncate at **512 tokens**:
  if one of those is used, chunks must be at most ~500 tokens or their tail is silently dropped.
- Normalize embeddings and use cosine distance in Qdrant (bge-m3 dense vectors are 1,024-dim).
- Embedding the corpus on CPU takes a long time: embed once, cache to disk, and never re-embed unchanged chunks.
- **The corpus was embedded on Kaggle, not on a laptop.** Same model (bge-m3, pinned revision), run on a free
  Kaggle T4 GPU with `backend/notebooks/embed_chunks_colab.ipynb`: 39 minutes instead of ~8.6 hours on CPU.
  The vectors are shared as `data/processed/embeddings/BAAI__bge-m3/shard_*.npz` (git-ignored; 17,565 unique
  chunk texts, 1,024-dim, normalized). `python -m scripts.embed_chunks --verify 5` re-embeds 5 chunks locally and
  must give cosine 1.000000. Only questions are embedded on the laptop at query time.
- Queries and passages use the same model; bge-m3 needs no query instruction prefix.

## Repository layout

```
backend/
  app/
    config.py        paths and settings (.env)
    dataset.py       load FinanceBench questions and document metadata
    ingest/          metadata.py (doc names -> company/period/type), parse_pdf.py (page text); chunking, indexing next
    retrieval/       dense, BM25, RRF fusion, reranker, metadata filters
    llm/             Groq chat model wrapper (cache + rate-limit retries)
    agent/           LangGraph graph: router, tools, self-check
    api/             FastAPI app (/ask)
  eval/              run_eval.py, configs/ (one YAML per ablation row), results/
  scripts/           download_data, make_splits, parse_pdfs, check_evidence_pages
  tests/
  environment.yml    conda env "Zecho"
frontend/            React + Tailwind (Ask page, Eval Results page); not created yet
data/
  raw/               FinanceBench .jsonl files (git-ignored, downloaded)
  pdfs/              filings (git-ignored, downloaded)
  splits/            tune_50.json, test_100.json (committed)
  processed/         pages/{doc_name}.jsonl, documents.jsonl (git-ignored, generated)
  sources.csv        one row per filing: company, type, period, question count, FinanceBench + original URLs (committed)
docs/
  SOURCES.md         where every data file comes from, with verification notes and per-filing links
  TODO.md
docker-compose.yml   Qdrant (API added later)
```

Each ablation row must be a config change, not a code rewrite.

## Commands

Run from `backend/` with the conda env:

```
conda env create -f environment.yml        # first time only
conda activate Zecho
python -m scripts.download_data            # FinanceBench files + the 84 needed PDFs
python -m scripts.make_splits              # 50 tune / 100 held-out (already committed)
python -m scripts.parse_pdfs               # page text -> data/processed/
python -m scripts.check_evidence_pages     # verify evidence pages line up
python -m pytest                           # tests (data tests skip if data is missing)
docker compose up -d qdrant                # from repo root; dashboard at http://localhost:6333/dashboard
```
