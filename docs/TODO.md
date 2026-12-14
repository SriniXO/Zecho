# Zecho TODO: phases for 2 people

| Person | GitHub | Owns (code) |
|---|---|---|
| **A: Srinivasan** | [SriniXO](https://github.com/SriniXO) | Data in → search out: `backend/app/ingest/`, `backend/app/retrieval/`, Qdrant, `frontend/` |
| **B: rshd123** | [rshd123](https://github.com/rshd123) | Answer out → score: `backend/app/llm/`, `backend/app/agent/`, `backend/eval/`, `backend/app/api/` |

Swap names or areas if you prefer; keep one owner per folder.

## Rules that prevent merge conflicts in this file

1. **Edit only your own section** (`## A tasks` or `## B tasks`). To ask the other person for something, open a GitHub issue or tell them; don't edit their section.
2. **One task per line, never reorder, never delete.** Tick `[ ]` → `[x]`, or add `(dropped: reason)` at the end of the line.
3. **New tasks go at the bottom of your own section**, under the matching phase, above the next phase heading.
4. **Shared sections** (`Interfaces`, `Sync points`, `Decisions`) change only when you've agreed together, in a commit of their own, done by one person.
5. `git pull` before you edit this file, and commit TODO changes **separately** from code (`git commit -m "todo: ..."`).
6. Same idea for code: edit files outside your folders (`CLAUDE.md`, `config.py`, `environment.yml`, `docker-compose.yml`, `.env.example`) in small separate commits, and tell the other person.

Task IDs: `A2.3` = person A, phase 2, task 3. Use them in commit messages and PR titles.

---

## Interfaces (shared: agree on these first so both can work in parallel)

- [ ] **Chunk** (A produces, B consumes): `doc_name, company, period, filing_type, section, page (0-based), chunk_type, text, access_groups`
- [ ] **`retrieve(question: str, cfg: dict) -> list[Chunk]`** in `backend/app/retrieval/`, top 5 with scores. Until A's version is ready, B uses a stub that returns the gold evidence pages.
- [ ] **Eval config YAML** (B owns the format, A's retrieval keys live under `retrieval:`), e.g. `chunking`, `dense`, `bm25`, `reranker`, `metadata_filter`, `contextual_prefix`, `agent`, `llm.model`
- [ ] **Results file**: one JSON per run in `backend/eval/results/{config}_{split}.json` (metrics + per-question rows)

## Sync points (both)

| When | What | Done |
|---|---|---|
| Start of Phase 2 | Agree on the interfaces above (30 min call) | [ ] |
| End of Phase 2 | First end-to-end run: row 1 of the ablation table | [ ] |
| End of Phase 3 | Rows 2–4; review 5 failure cases together | [ ] |
| End of Phase 4 | Rows 5–6 | [ ] |
| End of Phase 5 | Row 7; hand-grade 30 answers together (15 each) | [ ] |
| Phase 6 | Final held-out run of all 7 rows, README, demo | [ ] |

## Decisions (shared)

- [x] LLM: Groq (free tier), each person uses their own key
- [x] Embeddings: BAAI/bge-m3 (local); reranker: BAAI/bge-reranker-v2-m3 (local)
- [ ] Where `sources.csv` lives: `data/` or `docs/`
- [ ] Hosting (to be decided)
- [ ] Access control / RBAC (to be decided; after v1)

---

## A tasks (Srinivasan)

### Phase 1: data and evaluation set
- [x] A1.1 Verify downloaded data against FinanceBench (raw, 84 PDFs, processed pages): all match
- [x] A1.2 Write data source links (`SOURCES.md`, `sources.csv`)

### Phase 2: baseline retrieval
- [x] A2.1 Fixed-size chunking: ~800 tokens, 100 overlap, sized with the bge-m3 tokenizer (`ingest/chunk.py`)
- [x] A2.2 bge-m3 embeddings with on-disk cache, normalized (`retrieval/embed.py`)
- [x] A2.3 Qdrant collection (cosine, 1,024-dim) + indexing script with chunk metadata (`retrieval/index.py`, `scripts/build_index.py`)
- [x] A2.4 `retrieve()` dense-only, top 5 (`retrieval/search.py`)
- [x] A2.5 Retrieval-only metrics on the tune split: page Recall@5 and MRR (no LLM calls)

### Phase 3: hybrid search and reranking
- [x] A3.1 BM25 sparse vectors in Qdrant
- [x] A3.2 RRF fusion of dense + BM25 → row 2 retrieval scores
- [x] A3.3 bge-reranker-v2-m3 over top 30–50 → keep 5 → row 3 retrieval scores (tune Recall@5 0.420, MRR 0.321)
- [x] A3.4 Metadata filters: company + period from the question → row 4 retrieval scores (tune Recall@5 0.430, MRR 0.344)
- [x] A3.5 Save 5 retrieval failures per row (wrong page / wrong year)

### Phase 4: table-aware chunking
- [x] A4.1 Docling table extraction; keep tables whole with headers on every table chunk (PyMuPDF; all 84 filings extracted)
- [x] A4.2 Section chunking (Item 1A, 7, 8) instead of fixed size → row 5 (tune Recall@5 0.410, MRR 0.321)
- [x] A4.3 Contextual prefixes `[3M | 10-K | FY2018 | Item 8 | ...]` → row 6 (tune Recall@5 0.490, MRR 0.345)
- [x] A4.4 Re-check the 8 weak table evidence pages (CORNING, CVSHEALTH, BESTBUY, BLOCK) (11 pages: all readable; see notes)

### Phase 5: support the agent
- [x] A5.1 `retrieve()` accepts sub-queries and filters from B's router
- [x] A5.2 Query-rewrite retrieval path for the self-check retry

### Phase 6: frontend and packaging
- [ ] A6.1 (postponed) React + Tailwind Ask page: question → answer with page citations
- [ ] A6.2 (postponed) Eval Results page: ablation table from `eval/results/`
- [x] A6.3 Index build documented and reproducible in one command (`python -m scripts.build_all`)

### A notes

**A2.1 finished (2026-12-10): fixed-size chunking**
- Code: `backend/app/ingest/chunk.py` (chunker), `backend/scripts/chunk_docs.py` (run it: `python -m scripts.chunk_docs [--size 800] [--overlap 100] [--force]`), `backend/tests/test_chunk.py` (13 tests).
- Output: `data/processed/chunks/fixed_800_100.jsonl` (git-ignored, ~49 MB, re-create with the script): 17,584 chunks from 84 filings; tokens per chunk mean 553, median 561, max 800.
- **Chunks never cross a page break.** An average page is ~830 bge-m3 tokens, about one chunk, so page-crossing windows would make most chunks ambiguous between two pages. Page-bounded chunks give exact citations and a plain yes/no page-level Recall@5. A page of at most 800 tokens is one chunk; a longer page is split into equal windows with ~100 tokens overlap (5,636 pages split); empty pages are skipped.
- All 168 evidence pages of the 150 questions have at least one chunk. 49 chunks are under 20 tokens (near-empty pages); kept.
- Chunk record (for B): `chunk_id` (`{doc_name}::fixed_800_100::{n}`), `doc_name, company, period, year, quarter, filing_type, sector, section, page, chunk_type, chunker, n_tokens, text, access_groups`. `page` is one zero-based page (matches `evidence_page_num`); `section` is null until A4.2; `chunk_type` is `"text"`; `access_groups` is `[]` (unrestricted, RBAC undecided). Text is cut exactly from the page text, never rewritten.
- Env: the bge-m3 tokenizer needs `transformers` (no torch yet). Still to add to `environment.yml` in its own commit.

**A2.2 finished (2026-12-11): bge-m3 embeddings with on-disk cache**
- Code: `backend/app/retrieval/embed.py` (`embed_texts()`, `embed_query()`, `EmbeddingCache`), `backend/scripts/embed_chunks.py` (`python -m scripts.embed_chunks [--verify N] [--embed]`), `backend/notebooks/embed_chunks_colab.ipynb` (same embedding on a free Colab/Kaggle GPU), `backend/tests/test_embed.py`.
- Model: `BAAI/bge-m3` pinned to revision `5617a9f6...` (same weights on laptop and GPU), loaded through LangChain `HuggingFaceEmbeddings` on CPU; float32, 1,024-dim, normalized to length 1 (use cosine in Qdrant). Questions use the same model, no prefix.
- Cache: `data/processed/embeddings/BAAI__bge-m3/shard_*.npz` (git-ignored; `keys` + `vectors`). Key = sha256 of model@revision + exact text, so unchanged text is never re-embedded and identical text in later chunkings reuses its vector. Any shard dropped in the folder is picked up.
- Speed: laptop CPU ~0.57 chunks/s (~8.6 h for all); Kaggle T4 GPU 39 min. All 17,584 chunks (17,565 unique texts) were embedded on Kaggle, then `--verify 5` re-embedded 5 on the laptop: cosine 1.000000.
- Rebuild: run the notebook on Kaggle/Colab with `fixed_800_100.jsonl`, put the `.npz` in the folder above, run `--verify 5`. (Or `--embed` locally overnight; it resumes after stops.)
- Sanity check (not A2.5): 10 tune questions, dense only, whole corpus, no filters: 5/10 have an evidence page in the top 5. Misses include an AMD question whose top hit is a Corning filing, i.e. what metadata filters (A3.4) should fix.
- For A2.3: load `fixed_800_100.jsonl`, get each chunk's vector with `EmbeddingCache().get(text)`, upsert with the chunk fields as payload. For A2.4: `embed_query(question)`.
- Env: `torch` (CPU), `sentence-transformers`, `langchain-huggingface` added to `environment.yml`. Model files live in `HF_HOME` (set in your own `.env`; ~4 GB).

**`backend/environment.yml` changes in Phase 2 (A2.1 + A2.2)**: B, please run `conda env update -f backend/environment.yml`

| Change | Why | Commit |
|---|---|---|
| `--extra-index-url https://download.pytorch.org/whl/cpu` (first line under `pip:`) | Installs the CPU-only `torch` build (no GPU here; ~200 MB instead of ~2.5 GB) | `75d65f5` |
| `transformers>=4.44` | bge-m3 tokenizer for chunk sizing (A2.1) | `8cf76f7` |
| `torch>=2.4` | Runs bge-m3 (A2.2) | `75d65f5` |
| `sentence-transformers>=3.0` | Loads and runs bge-m3 (A2.2) | `75d65f5` |
| `langchain-huggingface>=0.1` | `HuggingFaceEmbeddings` wrapper (CLAUDE.md: LangChain wraps the embedder) (A2.2) | `75d65f5` |
| Comment `# week 2: chunking (bge-m3 tokenizer) + embeddings (bge-m3 via LangChain)` | Groups the week-2 packages | `75d65f5` |

Nothing was removed or changed for the week-1 packages. Optional, in your own `.env` (not committed): `HF_HOME=<folder for model files>` if your C: drive is short on space; the bge-m3 download is ~2.3-4 GB.

**A2.3 finished (2026-12-11): Qdrant collection + indexing**
- Code: `backend/app/retrieval/index.py` (`get_client()`, `collection_name()`, `create_collection()`, `index_chunks()`, `point_id()`), `backend/scripts/build_index.py` (`python -m scripts.build_index [--chunks fixed_800_100] [--recreate]`), `backend/tests/test_index.py` (3 tests, in-memory Qdrant, no Docker needed).
- Collection `chunks_fixed_800_100`: one collection per chunking (`chunks_{chunker}`), so an ablation row picks its index by config. 17,584 points, status green, built in 56 s.
- Point id = UUID5 of `chunk_id` (stable: re-indexing overwrites, never duplicates). Named vector `dense`: 1,024-dim, cosine. BM25 (A3.1) will be a second named vector in the same collection.
- Payload = every chunk field (see A2.1 notes), including `text`. Payload indexes: keyword on `doc_name, company, period, filing_type, sector, section, chunk_type, chunker, access_groups`; integer on `year, quarter, page` (for A3.4 filters).
- Checks: a real question returns the same top 5 from Qdrant as a direct numpy search; a `company = AMD` filter works on the server (the unfiltered top hit for an AMD question is a Corning page; filtered, AMD_2022_10K p42 comes first).
- Rebuild: `docker compose up -d qdrant` (repo root), then `python -m scripts.build_index --recreate` (needs the chunk file and cached vectors).
- For A2.4: `get_client().query_points("chunks_fixed_800_100", query=embed_query(q).tolist(), using="dense", limit=5, with_payload=True)`.
- **Shared-file changes (B, please note):**
  - `docker-compose.yml`: the Qdrant volume is now `${QDRANT_STORAGE_DIR:-./qdrant_storage}:/qdrant/storage`. Default unchanged (`./qdrant_storage`); set `QDRANT_STORAGE_DIR` in your own `.env` to keep the database elsewhere (mine is on D:, outside OneDrive, which should not sync a live database).
  - `backend/environment.yml`: added `qdrant-client>=1.13,<1.14` (matches the v1.13.4 server). Run `conda env update -f backend/environment.yml`.

**A2.4 finished (2026-12-11): `retrieve()`, dense only, top 5**: B, this replaces your stub
- Code: `backend/app/retrieval/search.py`, `backend/tests/test_search.py` (10 tests, in-memory Qdrant).
- Use:
  ```python
  from app.retrieval import retrieve, retrieve_batch   # what eval/retrievers.py already imports
  chunks = retrieve(question, cfg)                  # one question -> list of chunk dicts, best first
  results = retrieve_batch(questions, cfg)          # many questions (eval): embeds them together, caches vectors
  ```
- `cfg` = the whole eval config (keys read from `retrieval:`) or just that section. Keys and defaults:
  ```yaml
  retrieval:
    chunking: fixed_800_100 # chunk file / Qdrant collection chunks_{chunking}
    top_k: 5
    dense: true
    bm25: false             # A3.1-A3.2
    reranker: false         # A3.3
    metadata_filter: false  # A3.4
    contextual_prefix: false  # A4.3
  ```
  These are exactly the keys in B's `eval/configs/01-04_*.yaml`. Unknown keys (typos) raise `ValueError`; options not built yet (`bm25`, `reranker`, `metadata_filter`, `contextual_prefix: true`) raise `NotImplementedError`, so an ablation row can never report numbers for a component it did not run (rows 2-4 will fail loudly until A3 lands).
- Checked with B's harness: `python -m eval.run_eval --config 01_dense_fixed --split tune --retrieval-only --limit 3` runs end to end on the real index.
- Each returned chunk = the stored chunk record (A2.1 fields) + `score` (cosine) + `rank` (1 = best). Cite with `doc_name` + `page` (zero-based; show `page + 1` to users).
- Speed: first call loads bge-m3 (~20-30 s on CPU); after that well under 1 s per question. Needs Qdrant running and the index built (A2.3).
- Question vectors: `retrieve()` writes nothing to disk; `retrieve_batch()` caches question vectors in `data/processed/embeddings/queries/` (one file per new batch), so eval reruns skip embedding. (Changed `embed_query()` accordingly; added `embed_queries()`.)
- Live check: 10 tune questions, 5/10 have an evidence page in the top 5 (same as the A2.2 sanity check). The real numbers on all 50 tune questions are A2.5.

**A2.5 finished (2026-12-11): row 1 retrieval scores on the tune split (no LLM calls)**
- Run: `python -m eval.run_eval --config 01_dense_fixed --split tune --retrieval-only` (B's harness, A's `retrieve()`), then `python -m eval.make_table --split tune` and `python -m scripts.retrieval_failures`.
- **Row 1 (dense only, fixed 800/100 chunks, whole corpus, no filters): Recall@5 0.380, MRR 0.288.** 22/50 questions have at least one evidence page in the top 5. Recall@5 = share of a question's evidence pages in the top 5, averaged (B's `eval/scoring.py`).
- Files: `backend/eval/results/01_dense_fixed_tune_retrieval.json` (per question), `ablation_tune.md/.csv` (row 1 added), `01_dense_fixed_tune_retrieval_failures.md` (counts + 5 examples).
- New: `backend/scripts/retrieval_failures.py` (+ `tests/test_retrieval_failures.py`) sorts every question into hit / partial / wrong page / wrong filing / wrong company and saves examples; reuse it for every row (A3.5).

  | Outcome | Questions |
  |---|---|
  | hit (all evidence pages in top 5) | 16 |
  | partial (some) | 6 |
  | wrong page (right filing, wrong pages) | **24** |
  | wrong filing (right company, e.g. wrong year/form) | 3 |
  | wrong company | 1 |
- What this says for Phase 3: the main problem is **ranking pages inside the right filing** (24/50), not finding the filing; the reranker (A3.3) and BM25 for exact line items and numbers (A3.1-A3.2) target that. Wrong filing/company (4/50, e.g. Pfizer 2021 10-K pages for a 2023 Q2 10-Q question; JPMorgan pages for a J&J question) is what metadata filters (A3.4) fix. Many "wrong page" evidence pages are tables, which A4.1 addresses.
- `latency_ms` of the first question includes loading bge-m3 (~18 s); the rest are fast.

**Phases 3–5 (2026-12-11), done by B while A was away. Committed in `332bc22`.**
- Phase 3, retrieval (`backend/app/retrieval/`):
  - `bm25.py`: BM25 as a second named vector `bm25` (sparse, Qdrant `modifier=IDF`). Chunk weight = BM25 term-frequency part (k1 1.2, b 0.75); query = weight 1 per term, so Qdrant's dot product is the BM25 score. Tokens: lower-case letters/digits, small stop-word list, "FY2018" → "2018". `index.py` now writes both vectors; the collection was rebuilt (`build_index --recreate`, 17,584 points, ~150 s).
  - `search.py`: `retrieve()` reads `dense / bm25 / reranker / metadata_filter / contextual_prefix / top_k` plus optional `candidates` (50 per list) and `rerank_candidates` (30). Dense + BM25 are fused with RRF (k 60).
  - `rerank.py`: bge-reranker-v2-m3 (pinned revision `953dc6f6…`) through sentence-transformers `CrossEncoder`, max 1,024 tokens, scores cached in `.cache/rerank/`. Not through LangChain: its `HuggingFaceCrossEncoder` lives in `langchain-community`, which is being retired; it wraps the same class. ~40–50 s a question on CPU.
  - `filters.py`: company (names + short forms: JnJ, AMEX, JPM, ...) and period (latest year mentioned; nearest later filing if none that year; quarter / H1 narrows) from the question text only → Qdrant `doc_name` filter.
  - `eval/failures.py` (A3.5): `python -m eval.failures --split tune` writes `eval/results/failures_{config}_tune.md` (counts per label + 5 examples).
- Tune-split retrieval scores (Recall@5 / MRR): row 1 dense **0.38 / 0.288**; row 2 hybrid **0.32 / 0.245**; BM25 alone 0.14; dense + filter **0.48 / 0.353** (quick check); hybrid + filter 0.34. BM25 is weak because FinanceBench questions are long and carry format instructions. Rows 3–4 were stopped by low memory after 10 of 50 questions (reranker cache keeps them); run them alone: `python -m eval.run_eval --config 04_hybrid_rerank_filter --split tune --retrieval-only` (and `03_...`).
- Row 1 failures (28 misses): 15 right filing wrong page, 10 right company wrong filing, 3 wrong company.
- Phase 4, chunking (`backend/app/ingest/`):
  - `tables.py` + `scripts/extract_tables.py` (A4.1): **PyMuPDF `find_tables()` instead of Docling**: ~0.3 s a page, no new packages (Docling: 53 packages, ~3–7 h on CPU for 12,013 pages). Output `data/processed/tables/{doc}.jsonl` (resumable). Cells cleaned ("$" dropped, "%" and ")" glued on). **Done: 84/84 filings, no errors** (2026-12-13/14; last 63 filings in 2 h 6 min with `--workers 2`).
  - Low-RAM extraction (A4.1, commit 39dcbab): PyMuPDF object cache capped at 64 MB and emptied after every page; `--workers` (default 1); a fresh process per filing (`max_tasks_per_child=1`). Peak 363 MB with 1 worker, 588 MB with 2 (it was stopped by low memory before).
  - `sections.py` (A4.2): "Item 7. ..." heading lines (capitalised title, < 150 chars; 3+ headings on a page = table of contents, ignored); section carried across pages.
  - `chunk.py`: `ChunkConfig(kind="section", prefix=...)`. Still page-bounded; cut at headings; each table its own `chunk_type="table"` chunk (caption + header + rows, split by rows with caption and header repeated); text pieces < 20 tokens dropped when the page has other chunks. Plain pages give exactly the fixed chunks, so their vectors are reused. `prefix=True` (A4.3): `[company | type | period | section]` on every chunk.
  - Chunk files: `python -m scripts.chunk_docs --kind section` (row 5) and `--kind section --prefix` (row 6) → embed on Kaggle with the notebook → `build_index --chunks section_800_100` / `section_800_100_prefix`. Configs `05_section_chunks.yaml` and `06_contextual_prefix.yaml` added.
  - `scripts/check_table_pages.py` (A4.4): compares weak evidence pages' coverage in page text vs extracted tables.
  - A4.4 result: **the 11 weak evidence pages were never scrambled.** FinanceBench's `evidence_text` on these pages has its spaces stripped ("Cashandcashequivalents"), so the word 4-gram test finds only 0.20–0.55. With spacing-free character 12-grams (letters and digits only) the page text covers **1.00** on all 11, and the extracted tables cover **0.86–0.97** (the rest is text above/below the table). So: table chunks hold the evidence in readable rows; the old "scrambled table text" explanation (CLAUDE.md, `check_evidence_pages`) is wrong. The script now uses the character test for the comparison; `tests/test_check_table_pages.py` (3 tests). Suite: 124 passed, 1 skipped (without `test_agent`/`test_api`, which need `langgraph`).
  - A4.2-A4.3 done (2026-12-14):
    - Chunk files: `section_800_100` and `section_800_100_prefix`, 27,799 chunks each (19,938 text + 7,861 table; 26,378 with a section). All 168 evidence pages covered. Tokens: mean 369 (prefix 395). Over 800 tokens: 5 table chunks (one header row too long, max 1,007) and, with the prefix, 703 chunks at most ~850 (the prefix is added after sizing). Fine for bge-m3 (8,192) and the reranker (1,024).
    - Embedding: 9,913 section texts equal a fixed chunk and reuse its vector; 45,320 new texts (17,565 section + 27,755 prefix) embedded on a Kaggle T4 in 72.7 min. Shard `shard_colab_to_embed.npz` (197 MB, git-ignored). `--verify 5`: cosine 1.000000. Cache now 62,885 vectors.
    - `scripts/embed_chunks.py`: `--chunks` takes several files; `--export` writes only the missing unique texts to `data/processed/chunks/to_embed.jsonl`, the file to upload. The notebook now takes any `.jsonl` (first one found) and names the shard `shard_colab_{file}.npz`.
    - Tune scores (retrieval only, hybrid + reranker + filter): row 5 **0.410 / 0.321**, row 6 **0.490 / 0.345** (row 1 dense 0.380 / 0.288). Rows 3-4 still to run.
  - **Qdrant storage bug found and fixed (shared file, for B):** with the storage on a Windows folder (bind mount, my `QDRANT_STORAGE_DIR=D:/...`), every Qdrant restart turned all stored vectors into zeros (points and payloads survived). Search then returns filings in id order (Activision, Adobe, ...) and recall drops to ~0, with no error. My `chunks_fixed_800_100` was broken this way after row 1 (row 1's scores are from before). `docker-compose.yml` now uses a Docker named volume `qdrant_data` (inside Docker's disk) instead of `${QDRANT_STORAGE_DIR:-./qdrant_storage}`; `QDRANT_STORAGE_DIR` is gone from README. Checked: rebuild, restart Qdrant, stored vectors still equal the cache (cosine 1.0). **B: after pulling, run `docker compose up -d qdrant` and rebuild every collection with `build_index --recreate`** (the old folder is no longer used; delete it when you like). If your scores look near zero, check this first.
  - A3.3-A3.4 done (2026-12-14): rows 3-4 scored on tune after the Qdrant fix, one row at a time (the reranker needs ~4 GB RAM). Row 2 rerun too: same score (0.320 / 0.245), so it was not hit by the zero-vector bug.
    - Ablation (tune, retrieval only, Recall@5 / MRR):

      | Row | Adds | Recall@5 | MRR |
      |---|---|---|---|
      | 1 | dense | 0.380 | 0.288 |
      | 2 | + BM25 (RRF) | 0.320 | 0.245 |
      | 3 | + reranker | 0.420 | 0.321 |
      | 4 | + metadata filter | 0.430 | 0.344 |
      | 5 | + section chunks, tables whole | 0.410 | 0.321 |
      | 6 | + contextual prefix | **0.490** | **0.345** |

    - Reading: BM25 alone in the fusion hurts (long questions with format instructions); the reranker recovers it; the filter adds a little; section chunks alone are about even with row 4 (1 question in 50); the prefix is the largest single gain. Row 6 is the best retrieval setup for the agent (row 7).
    - Memory: rows 3-4 and 5-6 were each stopped once by low RAM (bge-m3 + reranker ~4 GB, Docker ~2.7 GB, browser); Windows grew the pagefile to 17.7 GB and C: dropped to 0.2 GB free. A reboot fixed it; the Qdrant vectors survived it (named volume works).
  - A6.3 done (2026-12-14): `python -m scripts.build_all` (from `backend/`, Qdrant running) runs the 6 steps (download, parse, tables, 3 chunk files, vectors, 3 Qdrant collections), each as its own process, skipping what is done. `--status` reports and changes nothing; `--only NAME` builds one chunking; `--cpu-embed` embeds on CPU. Missing vectors: it exports `to_embed.jsonl` for the GPU notebook and exits 2 (builds the collections that are complete first). A collection is rebuilt only if missing, wrong count, or its stored vectors differ from the cache: `index.check_collection()` samples 50 points, so the zero-vector bug is caught and repaired, not just reported. Checked on this laptop: all 6 steps "done"; deleted `chunks_fixed_800_100` -> rebuilt and re-checked in 35 s. Test: `test_check_collection_finds_missing_short_and_zeroed`. README "Build the Data and Index" rewritten around it (shared file). Suite: 125 passed, 1 skipped.
    - For B: CLAUDE.md's Commands block still lists the single steps; `build_all` could replace them there (not edited: shared file).
  - Faster `/ask` (2026-12-14): answers took ~25-60 s, almost all of it the reranker on CPU (plus ~30 s of model loading on the first question). New config `08_fast_dense_filter` (not an ablation row): row 6's chunks, dense + metadata filter, no BM25, no reranker. Tune: **Recall@5 0.470, MRR 0.313**, retrieval median **0.19 s** (row 4: 0.430 / 0.344, 21.9 s; row 6: 0.490 / 0.345, 44.3 s). Now the `/ask` default (`ASK_CONFIG` still overrides; a request can pass `"config": "06_contextual_prefix"`). The API loads bge-m3 (and the reranker if the default config uses it) in a background thread at startup (`ASK_WARMUP=0` turns it off). Real check: 3M FY2018 capex question -> "$1,577 million", page 60, **1.4 s** end to end. Installed `langgraph` (D: pip cache): agent + API tests now run here: 171 passed, 1 skipped.
    - For B (your files): `app/api/main.py` (default config + warm-up), `tests/test_api.py` (the default-config assertion now expects the fast config; new `test_warm_up_...`), README `ASK_CONFIG` line. The ablation table will list `08_fast_dense_filter` as an extra line once rebuilt.
  - For B: CLAUDE.md's line "11 match only weakly because they sit on tables, where PyMuPDF text order is scrambled" should say they match weakly because FinanceBench snippets lost their spaces. I have not edited CLAUDE.md.
- Phase 5, agent support (A5.1–A5.2):
  - `retrieve(question, cfg, filters={...}, exclude=[chunk_id])`: `filters` from the router (`doc_names`, or `company` + `years` + `quarter`) replaces the question filters; `exclude` skips chunks already used.
  - `retrieve_many([sub_queries], cfg, filters=...)`: one search per sub-query, results interleaved, duplicates dropped (up to `top_k` each).
  - `rewrite.py`: `retrieve_retry(question, cfg, seen=[...])`: LLM rewrites the question into a search query (company, period, statement, line items), keeps the original question's filings, skips `seen`. Falls back to the question if the LLM fails.
- Tests: `tests/test_search.py` (27), `tests/test_structure.py` (12), `tests/test_failures.py` (2). Full suite after the 2026-12-12 merge: 166 passed, 1 skipped.
- Merge (2026-12-12): A's A2.4 interface and B's Phase 3 search were written in parallel; `search.py` now has both. `retrieve(question, cfg, client=None, query_vector=None, *, filters=None, exclude=None)`, `retrieve_batch`, `retrieve_many`, `retrieval_config`. Every chunk has `score` + `rank`. `cfg` may be the whole config or the `retrieval:` section. Unknown keys, top_k < 1, or neither dense nor bm25 raise `ValueError`; the `NotImplementedError` checks are gone now that bm25 / reranker / metadata_filter / contextual_prefix are built, and `candidates` / `rerank_candidates` are known keys. Both test sets are kept in `tests/test_search.py`. Row 1 results: both runs gave the same pages and scores (Recall@5 0.380, MRR 0.288); A's file is kept.

<!-- A: add notes and new tasks above this line in the right phase -->

---

## B tasks (rshd123)

### Phase 1: data and evaluation set
- [x] B1.1 Download script: FinanceBench files + the 84 needed PDFs
- [x] B1.2 Stratified 50/100 split, seed 42 (`data/splits/`)
- [x] B1.3 Page-by-page parsing with PyMuPDF + metadata from doc names
- [x] B1.4 Evidence-page check and tests

### Phase 2: LLM and evaluation harness
- [x] B2.1 Switch `.env.example` and `config.py` from Anthropic/OpenAI to Groq (`GROQ_API_KEY`, `GROQ_MODEL`)
- [x] B2.2 Groq wrapper: temperature 0, response cache on disk, retry with backoff on HTTP 429 (`llm/`)
- [x] B2.3 Answer prompt: answer only from context, cite pages, say "cannot answer" otherwise
- [x] B2.4 `eval/run_eval.py --config X --split tune|test`: accuracy, Recall@5, MRR, p95 latency, tokens
- [x] B2.5 Numeric match within 1% + LLM judge for text answers
- [ ] B2.6 `eval/configs/01_dense_fixed.yaml` → row 1 (with A2.4) (retrieval scores done in A2.5; answer-accuracy run pending)

### Phase 3: score the retrieval rows
- [ ] B3.1 Configs 02–04 and answer-accuracy runs for rows 2–4 (tune split) (configs done; row 2 retrieval scores done; rows 3–4 retrieval runs stopped at 10/50; accuracy runs pending)
- [x] B3.2 Results → ablation table script (markdown + CSV)

### Phase 4: score the chunking rows
- [ ] B4.1 Configs 05–06 and accuracy runs for rows 5–6 (configs done; runs wait on the row 5–6 indexes)
- [ ] B4.2 Accuracy broken down by question type (numeric vs. text) (code done in `run_eval`; needs accuracy runs)

### Phase 5: LangGraph agent
- [x] B5.1 Router node: numeric / narrative / multi-part
- [x] B5.2 Split multi-part questions into sub-queries, run in parallel
- [x] B5.3 Python calculation tool (growth, ratios, margins)
- [x] B5.4 Self-check: every number in the answer must appear in a retrieved chunk; retry once, then abstain
- [ ] B5.5 Track abstention rate → row 7 (code done; row 7 run pending)
- [ ] B5.6 RAGAS faithfulness (code done in `eval/faithfulness.py`; run pending)

### Phase 6: API and final run
- [x] B6.1 FastAPI `/ask`: answer, citations with pages, latency
- [ ] B6.2 Add the API service to `docker-compose.yml`
- [ ] B6.3 Final run of all 7 configs on the 100 held-out questions (split with A if rate limits bite)

### B notes

**B2.1–B2.5 finished (2026-12-11): LLM + eval harness**
- Groq retired Llama 3.1 8B; default model is now `openai/gpt-oss-20b` (`GROQ_MODEL` in `.env` overrides; pinned in each eval config).
- Code: `app/llm/client.py` (wrapper: temp 0, disk cache in `.cache/llm/`, Groq SDK retries 429), `app/llm/answer.py` (prompt; LLM cites numbered sources `[1]`, code maps them to `doc_name` + `page`; abstains with "Cannot answer."), `eval/scoring.py` (1% numeric match for the 52 number-only gold answers, LLM judge for the rest, page Recall@k + reciprocal rank), `eval/retrievers.py`, `eval/run_eval.py`.
- **For A:** the eval calls `retrieve(question: str, cfg: dict) -> list[chunk]` from `app.retrieval` (best first; needs `doc_name`, `page`, `text`, optional `score`). `cfg` is the config's `retrieval:` block, so its keys are yours. Recall@5/MRR live in `eval/scoring.py:retrieval_metrics`; reuse it for A2.5.
- `00_gold_stub.yaml`: stand-in retriever returning the gold evidence pages (upper bound, not a table row). `01_dense_fixed.yaml` is ready and switches to `retriever: real`; it runs as soon as A2.4 lands.
- Run: `python -m eval.run_eval --config 00_gold_stub --split tune [--limit 5] [--retrieval-only]`. First 5 tune questions on the stub: accuracy 0.4, 1 abstention, ~11k tokens. Failures seen: arithmetic error (→ B5.3 calculation tool), over-abstaining when the question allows "metric not relevant" (prompt tuning, tune split only).

**Phase 3 (2026-12-11)**
- B3.2 done: `python -m eval.make_table --split tune` → `eval/results/ablation_tune.md` + `.csv` (one row per config; full runs win over `--retrieval-only` runs; `--limit` smoke runs skipped).
- B3.1 configs ready: `02_hybrid_fixed` (bm25), `03_hybrid_rerank` (+ reranker), `04_hybrid_rerank_filter` (+ metadata_filter). Only the flags from the Interfaces list are set; A adds any extra keys (RRF k, rerank candidates). Runs wait on A3.1–A3.4.

- B4.1 configs ready (2026-12-11): `05_section_chunks` (row 4 over `section_800_100`) and `06_contextual_prefix` (+ `contextual_prefix: true`). Runs wait on the row 5–6 indexes (Kaggle embedding).
- Next for B: agent (B5.x) on top of `retrieve_many` / `filters=` / `retrieve_retry`, then `/ask` (B6.1). Frontend postponed.

- B6.1 `/ask` (2026-12-11): `POST /ask {"question", "agent": false, "config": null}` → answer, abstained, citations (`page` zero-based + `page_label`), numbered sources with text, route (agent), model, cached, latency. Default settings = config `04_hybrid_rerank_filter` (env `ASK_CONFIG` to change; reranker makes it ~40 s a question on CPU, `"config": "01_dense_fixed"` is fast). Errors: 400 unknown config, 422 bad question, 429/502/503 Groq, 503 Qdrant down. Tests in `tests/test_api.py`.
- B5 agent + B4.2 + B5.6 code (2026-12-11): `app/agent/` (router, parallel sub-questions, calculator, self-check, one rewrite retry, abstain), `eval/faithfulness.py` (RAGAS definition, one LLM call, no ragas package), `run_eval` `agent: true` / `--faithfulness` / accuracy by question type and answer kind, `07_agent.yaml`. `langgraph` added to `environment.yml`. Live runs not done yet (Groq free tier ≈ one 50-question row a day).

**2026-12-12: commit, merge with A, first live `/ask` checks**
- Phases 3–5 committed (`332bc22`), then merged with A's A2.4/A2.5 commits (`35a1496`); see the merge note at the end of the A notes. Full suite after the merge: **166 passed, 1 skipped** (agent tests included).
- **Env:** the code runs in the conda env `rbac`. The env `Zecho` (the name in `environment.yml` / CLAUDE.md) is missing `qdrant-client` and `langgraph`: run `conda env update -f backend/environment.yml` before using it.
- `/ask` live checks (config `04_hybrid_rerank_filter`, tune questions only):
  - PepsiCo 8-K credit agreement (`financebench_id_00705`): **correct**, $400M increase, cites `PEPSICO_2023_8K_dated-2023-05-30` p1 (five-year agreement, not the 364-day one).
  - Costco FY2021 total assets (`financebench_id_04209`, gold $59,268M, p37): **abstained**. Right filing (filter works), but the balance sheet page is not in the top 5 (got p40, 35, 46, 36, 18): fixed chunks of a scrambled table lose to prose. A good before/after example for row 5 (table chunks).
  - gpt-oss writes citations as `【n】`, not `[n]`; the parser already maps them (citations come back filled). The frontend must handle both.
  - Latency ~45 s a question on CPU (reranker); a repeated question returns from the LLM cache in ~35 ms.
- Next: install `langgraph` in the shared env; try the Costco question with `"agent": true`; rows 3–4 retrieval runs one at a time; row 5–6 indexes (Kaggle).

<!-- B: add notes and new tasks above this line in the right phase -->

---

## Together (Phase 6)
- [ ] README: problem, architecture diagram, ablation table, judge agreement, failure examples, how to run
- [ ] Demo GIF and resume bullets with real numbers
