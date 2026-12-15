# Backend tests

Run from `backend/`: `python -m pytest`. No real LLM calls (the LLM is faked) and no Docker needed (Qdrant runs in memory). Tests that need the downloaded data or models skip if they are missing.

## Data
- `test_metadata.py` - doc names parse into company / period / type (all upstream name variants)
- `test_splits.py` - the 50 tune / 100 held-out split is balanced, repeatable and matches the committed files
- `test_evidence_pages.py` - FinanceBench evidence pages are zero-based and match the parsed PDF pages

## Ingest (chunking)
- `test_chunk.py` - fixed 800/100 chunks stay on their page, keep exact text and have the shared chunk fields
- `test_structure.py` - section headings, table chunks and contextual prefixes (rows 5-6)

## Retrieval
- `test_embed.py` - bge-m3 embedding cache: same key as the Kaggle notebook, never embeds the same text twice
- `test_index.py` - Qdrant indexing: re-indexing overwrites instead of duplicating, missing vectors fail loudly
- `test_search.py` - `retrieve()`: dense, BM25, hybrid (RRF), reranker, metadata filters, config checks, agent filters and query-rewrite retry
- `test_retrieval_failures.py` - sorts retrieval misses into wrong page / wrong filing / wrong company

## Answering and agent
- `test_llm_providers.py` - picks the LLM provider from `.env` (key prefix, `LLM_PROVIDER`, `LLM_BASE_URL`, old `GROQ_API_KEY`), clear setup errors, disk cache
- `test_answer.py` - answer prompt: numbered sources map to page citations, "Cannot answer" abstains
- `test_agent.py` - LangGraph agent: router, calculator, numeric self-check (retry, then abstain), multi-part questions, faithfulness

## Evaluation
- `test_scoring.py` - numeric match within 1%, LLM-judge routing, Recall@5 and MRR
- `test_failures.py` - failure report keeps only misses, with a mix of labels
- `test_make_table.py` - ablation table merges results and skips smoke runs

## API
- `test_api.py` - `/health`, `/llm/test`, `/ask` (answer, citations, agent, config choice), bad input (422), Qdrant down (503)
