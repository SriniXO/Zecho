# Hosting Zecho

The page runs on **Vercel**; the backend (FastAPI + bge-m3 + Qdrant + the PDFs) runs in a **Hugging Face Docker
Space**, because Vercel cannot hold a 2.3 GB model or a database. Vercel forwards `/api/*` to the Space
(`frontend/vercel.json`), so the page code is the same as locally.

```
zecho.vercel.app (or your domain)  --/api/*-->  your-name-zecho.hf.space  -->  Groq
        Vercel: React page                      Space: API + Qdrant + PDFs
```

| Part | Where it comes from |
|---|---|
| Space code | `deploy/hf_space/` (Dockerfile, `start.sh`, pinned `requirements.txt`) + `backend/app` + `backend/eval/configs` |
| Space data | a **private** Hugging Face dataset: the 84 PDFs, `documents.jsonl`, the FinanceBench document info and a snapshot of the one Qdrant collection `/ask` uses (`chunks_section_800_100_prefix`), about 400 MB. `start.sh` downloads it and restores Qdrant on startup |
| bge-m3 | baked into the image at build time (pinned revision) |

## 1. Backend on Hugging Face (once)

1. Make an account at huggingface.co. Under Settings -> Access Tokens create a **write** token and put it in
   your own `.env` as `HF_TOKEN=...` (never commit it).
2. With Docker running (Qdrant holds the collection), from `backend/`:

   ```
   python -m scripts.prepare_deploy --out D:/ledgertrace/deploy --upload --space YOUR-NAME/zecho --data YOUR-NAME/zecho-data
   ```

   This creates the private dataset and the Space, uploads both and sets the variables `DATA_REPO` and
   `DAILY_QUESTION_LIMIT` (80 by default). It prints the API URL, e.g. `https://your-name-zecho.hf.space`.
3. In the Space: Settings -> Variables and secrets -> add two **secrets**:
   - `LLM_API_KEY`: the LLM key (preferably a separate Groq key just for hosting)
   - `HF_TOKEN`: a **read** token, so the Space can download the private dataset
4. The Space builds (about 10-15 min the first time) and starts. Check `https://your-name-zecho.hf.space/health`
   shows `"ready": true`.

Code change later: `python -m scripts.prepare_deploy --out D:/ledgertrace/deploy --skip-data --upload --space ... --data ...`.

## 2. Page on Vercel (once)

1. Put the Space URL in `frontend/vercel.json` (replace `HF-USERNAME-zecho.hf.space`), commit and push.
2. vercel.com -> Add New -> Project -> import the GitHub repo -> **Root Directory: `frontend`** (framework Vite
   is detected) -> Deploy. You get `https://<project>.vercel.app`.
3. Own domain: Project -> Settings -> Domains -> add it and set the DNS records Vercel shows.

Every push to `main` redeploys the page.

## Limits to know

- The Space has no login: anyone with the link spends the LLM key. `DAILY_QUESTION_LIMIT` caps questions per UTC
  day (agent mode counts as one question but makes 3-5 LLM calls).
- A free Space sleeps after about 48 h without visits; the first visit after that waits a few minutes.
- Vercel stops a proxied request after a time limit; agent-mode answers that take minutes may be cut off.
- The FinanceBench PDF license is not stated upstream (see CLAUDE.md); the hosted viewer serves those PDFs.
