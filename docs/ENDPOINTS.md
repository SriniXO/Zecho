# Backend endpoints

- `GET /health` - checks the server is up (no AI call)
- `GET /llm/test` - tests AI (LLM provider) reachability
- `POST /ask` - asks a question, returns the answer with page citations (`{"question": "...", "agent": false}`)
  Each citation and source has `doc_name`, `page` (zero-based), `company`, `form` and `date`, e.g.
  `Johnson & Johnson`, `Form 8-K`, `Aug 30, 2023`.

Filings, for the citation viewer (the frontend never reads `data/` itself):

- `GET /filings/{doc_name}` - company, form, date and page count of a filing
- `GET /filings/{doc_name}/pdf` - the PDF, shown in the browser (add `#page=N` to open at a page)
- `GET /filings/{doc_name}/pages/{page}/image?scale=2` - one page (zero-based) as a PNG
- `POST /filings/{doc_name}/pages/{page}/passage` - where the cited passage is on the page
  (`{"claim": "<answer sentence>", "question": "..."}` -> `{width, height, boxes, text}`; boxes are
  `[x0, y0, x1, y1]` per line in PDF points, `[]` when nothing on the page supports the claim)

Live progress (the chat's "Research activity"):

- `POST /ask/stream` - same body and answer as `/ask`, sent as newline-delimited JSON while it works:
  `{"event": "plan", "stages": [...]}`, then `{"event": "stage", "stage": "scope|search|merge|rerank|compose|answer",
  "status": "active|done", "message"?, "detail"?, "data"?}` lines, then `{"event": "answer", "data": <the /ask response>}`
  (or `{"event": "error", "status": ..., "detail": ...}`). Only the stages the config runs are listed in `plan`.
