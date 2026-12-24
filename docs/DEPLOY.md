# Hosting Zecho

There are two ways to host the backend. The page is on **Vercel** in both.

- **All on Vercel, free (branch `migrate-online`)**: the section just below. Search, question embeddings and the PDFs
  are hosted services, so the backend is small enough for a Vercel function.
- **Backend on AWS EC2**: the rest of this page.

## Free setup: two Vercel projects

| Project | Root directory | What it runs |
|---|---|---|
| `zecho-backend` | `backend` | FastAPI (`index.py`, Python 3.12, `requirements.txt` without torch), in Frankfurt next to Qdrant Cloud |
| `zecho` | `frontend` | the React page, at `zecho-sandy.vercel.app` (`zecho.vercel.app` was taken); `frontend/vercel.json` forwards `/api/*` to `zecho-backend.vercel.app` |

Environment variables of `zecho-backend` (Production and Preview); the page needs none:

| Name | Value |
|---|---|
| `QDRANT_CLOUD_URL`, `QDRANT_API_KEY` | the Qdrant Cloud cluster, filled with `python -m scripts.push_to_cloud` |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Workers AI, embeds the questions |
| `DATA_REPO`, `HF_TOKEN` | the private Hugging Face dataset with `pdfs/`, `processed/documents.jsonl` and `raw/financebench_document_information.jsonl`, and a **read** token for it |
| `GROQ_API_KEY`, `LLM_MODEL` | the LLM |
| `DAILY_QUESTION_LIMIT` | optional; 80 questions a day (UTC) if not set. Counted in Qdrant Cloud |

The build downloads the two metadata files (`scripts/fetch_metadata.py`); a PDF is downloaded the first time one of its
pages is opened, and "open PDF" sends the browser to a temporary Hugging Face link (Vercel stalls on files over ~5 MB). On Vercel `/llm/test` is off and `/ask` only accepts the default config. If the backend gets another
address, change it in `frontend/vercel.json`.

### Automatic deploys

Every push to `migrate-online` runs `.github/workflows/deploy.yml`: backend tests, page lint and build, then both
projects are deployed. A failed check stops the deploy and the live site stays as it was. Results: the repository's
**Actions** tab.

No Vercel key is stored on GitHub. A Vercel CLI OIDC policy on the Vercel team accepts only this repository and branch,
and only deploys these two projects. It was created once with:

```
vercel oidc-policies create --name zecho-github-deploy \
  --issuer https://token.actions.githubusercontent.com \
  --claim aud=https://github.com/SriniXO --claim repository=SriniXO/Zecho \
  --claim ref=refs/heads/migrate-online \
  --command deploy --project zecho-backend,zecho
```

The workflow names the Vercel team by its ID, which is not a secret.

To deploy from another branch later (e.g. `main`), change the branch in the workflow and in the policy's `ref`.

---

# Backend on AWS EC2

The page runs on **Vercel**; the backend (FastAPI + bge-m3 + Qdrant + the PDFs) runs on an **AWS EC2** server,
because Vercel functions cannot hold a 2.3 GB model or a database. Vercel forwards `/api/*` to the server
(`frontend/vercel.json`), so the page code is the same as locally.

```
<project>.vercel.app (or your domain) --/api/*--> https://<ip-with-dashes>.sslip.io --> Groq
        Vercel: React page                         EC2: Caddy (HTTPS) -> API + Qdrant
                                                        data from a private Hugging Face dataset
```

| Part | Where it comes from |
|---|---|
| Server code | `deploy/aws/` (Dockerfile, docker-compose.yml, Caddyfile, setup.sh) + `backend/app`, `backend/eval/configs`, `deploy/hf_space/requirements.txt` and `start.sh` |
| Data | the **private** Hugging Face dataset `SrinivAI/zecho-data`: the 84 PDFs, `documents.jsonl`, the FinanceBench document info and a snapshot of the one Qdrant collection `/ask` uses (`chunks_section_800_100_prefix`), about 400 MB. Downloaded once at first start, then kept in Docker volumes |
| bge-m3 | baked into the image at build time (pinned revision) |
| HTTPS | Caddy, with a free certificate for `<ip-with-dashes>.sslip.io` (a name that points at the server's IP; no domain to buy) |

## 0. The data dataset (done once; already done for SrinivAI/zecho-data)

With Docker running (Qdrant holds the collection) and a Hugging Face **write** token in `.env` as `HF_TOKEN`,
from `backend/`:

```
python -m scripts.prepare_deploy --out D:/ledgertrace/deploy --upload-data --data SrinivAI/zecho-data
```

## 1. Backend on AWS EC2 (once)

1. AWS console -> EC2 -> **Launch instance**:
   - Region: Asia Pacific (Mumbai) `ap-south-1` (closest to Groq's and our users' traffic in India; any works)
   - Image: **Ubuntu Server 24.04 LTS**
   - Instance type: **t3.medium** (2 vCPU, 4 GB RAM; the minimum for bge-m3 + Qdrant) or t3.large (8 GB) for headroom
   - Key pair: create one and keep the `.pem` file
   - Network: allow **SSH (22)**, **HTTP (80)** and **HTTPS (443)** from anywhere
   - Storage: **30 GB** gp3
2. Optional but recommended: EC2 -> Elastic IPs -> allocate one and associate it with the instance, so the address
   (and the sslip.io name) does not change when the instance is stopped and started.
3. Connect (EC2 -> the instance -> **Connect** -> EC2 Instance Connect opens a terminal in the browser), then:

   ```
   curl -fsSL https://raw.githubusercontent.com/SriniXO/Zecho/main/deploy/aws/setup.sh | bash
   nano ~/Zecho/deploy/aws/.env      # fill in LLM_API_KEY and HF_TOKEN (a Hugging Face READ token)
   bash ~/Zecho/deploy/aws/setup.sh
   ```

   The first build takes about 10-15 minutes; then `https://<ip-with-dashes>.sslip.io/health` shows `"ready": true`
   (the DOMAIN line in `.env` has the exact name).
4. Code changes later: `cd ~/Zecho && git pull && cd deploy/aws && sudo docker compose up -d --build`.

## 2. Page on Vercel (once)

1. Put the backend's name in `frontend/vercel.json` (replace `zecho-backend.vercel.app`, e.g. `13-233-10-5.sslip.io`),
   commit and push.
2. vercel.com -> Add New -> Project -> import the GitHub repo -> **Root Directory: `frontend`** (framework Vite
   is detected) -> Deploy. You get `https://<project>.vercel.app`.
3. Own domain: Project -> Settings -> Domains -> add it and set the DNS records Vercel shows.

Every push to `main` redeploys the page.

## Costs and limits to know

- EC2 is not free: a t3.medium is roughly USD 30-35 a month in Mumbai (plus about USD 3.6 a month for a public IPv4
  address). New AWS accounts get free-plan credits; check the Billing page and set a **budget alert**. Stop the
  instance when it is not needed (the volumes, and so the data, are kept; without an Elastic IP the address changes).
- The server has no login: anyone with the link spends the LLM key. `DAILY_QUESTION_LIMIT` caps questions per UTC
  day (agent mode counts as one question but makes 3-5 LLM calls).
- Vercel stops a proxied request after a time limit; agent-mode answers that take minutes may be cut off.
- The FinanceBench PDF license is not stated upstream (see CLAUDE.md); the hosted viewer serves those PDFs.
- `deploy/hf_space/` (a Hugging Face Docker Space) also works but needs a paid Hugging Face PRO account: free
  Docker Spaces were refused with HTTP 402.
