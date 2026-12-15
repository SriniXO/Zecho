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

// `signal` (from an AbortController) lets the UI stop waiting for the answer.
export function ask(question, { agent = false, signal } = {}) {
  return request('/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, agent }),
    signal,
  })
}
