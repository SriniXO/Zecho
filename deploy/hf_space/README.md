---
title: Zecho
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
startup_duration_timeout: 1h
pinned: false
---

# Zecho API

Backend of Zecho (RAG over SEC filings with page citations). The page itself is hosted on Vercel and calls
this Space through `/api`. Built from `deploy/hf_space/` in the Zecho repo by
`backend/scripts/prepare_deploy.py`.

Settings this Space needs (Settings -> Variables and secrets):

| Name | Kind | Value |
|---|---|---|
| `LLM_API_KEY` | secret | the LLM key (e.g. a Groq key) |
| `HF_TOKEN` | secret | a read token that can open the private data dataset |
| `DATA_REPO` | variable | the data dataset, e.g. `your-name/zecho-data` |
| `DAILY_QUESTION_LIMIT` | variable | most questions a day, e.g. `80` (0 = no limit) |
