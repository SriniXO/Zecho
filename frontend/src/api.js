// Calls the FastAPI backend through the Vite proxy (/api -> http://localhost:8000). See docs/ENDPOINTS.md.

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(`/api${path}`, options)
  } catch (err) {
    if (err.name === 'AbortError') throw err // stopped by the user: the caller handles it
    throw new Error('Cannot reach the backend. Is it running on port 8000?', { cause: err })
  }
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    throw new Error(errorMessage(res.status, body))
  }
  return body
}

function errorMessage(status, body) {
  const detail = body?.detail
  if (Array.isArray(detail)) {
    // 422 from FastAPI: a list of validation errors
    return detail.map((d) => d.msg).join('; ')
  }
  if (typeof detail === 'string') return detail
  if (status === 502 || status === 504) return 'Cannot reach the backend. Is it running on port 8000?'
  return `Request failed (HTTP ${status})`
}

// `signal` lets the caller give up on a backend that does not answer (e.g. AbortSignal.timeout).
export function getHealth({ signal } = {}) {
  return request('/health', { signal })
}

// --- filings for the citation viewer: everything comes from the backend, never from data/ directly ---

const filingPath = (docName) => `/filings/${encodeURIComponent(docName)}`

// {company, form, date, date_short, n_pages}
export function getFiling(docName, { signal } = {}) {
  return request(filingPath(docName), { signal })
}

// Where on `page` (zero-based) the passage that supports `claim` is: {width, height, boxes, text}.
export function getPassage(docName, page, { claim, question = '', signal } = {}) {
  return request(`${filingPath(docName)}/pages/${page}/passage`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ claim, question }),
    signal,
  })
}

export const pageImageUrl = (docName, page, scale = 2) =>
  `/api${filingPath(docName)}/pages/${page}/image?scale=${scale}`

// The PDF opens in the browser's own viewer at that page (1-based in the URL fragment).
export const pdfUrl = (docName, page = 0) => `/api${filingPath(docName)}/pdf#page=${page + 1}`

// /ask with live progress: calls onEvent({event: 'plan'|'stage', ...}) for each line the backend sends,
// and resolves with the answer (the same object as /ask). An older backend without /ask/stream falls back to /ask.
export async function askStream(question, { agent = false, signal, onEvent } = {}) {
  let res
  try {
    res = await fetch('/api/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, agent }),
      signal,
    })
  } catch (err) {
    if (err.name === 'AbortError') throw err
    throw new Error('Cannot reach the backend. Is it running on port 8000?', { cause: err })
  }
  if (res.status === 404 || res.status === 405) return ask(question, { agent, signal })
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(errorMessage(res.status, body))
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let end
    while ((end = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, end).trim()
      buffer = buffer.slice(end + 1)
      if (!line) continue
      const event = JSON.parse(line)
      if (event.event === 'answer') return event.data
      if (event.event === 'error') throw new Error(event.detail || `Request failed (HTTP ${event.status})`)
      onEvent?.(event)
    }
  }
  throw new Error('The backend stopped before sending an answer.')
}

// `signal` (from an AbortController) lets the UI stop waiting for the answer.
export function ask(question, { agent = false, signal } = {}) {
  return request('/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, agent }),
    signal,
  })
}
