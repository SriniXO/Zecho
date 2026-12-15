import { useEffect, useRef, useState } from 'react'
import { ask, getHealth } from './api'
import Message from './components/Message'

const EXAMPLES = [
  'By how much did Pepsico increase its unsecured five year revolving credit agreement on May 26, 2023?',
  'What is the amount of the gain accruing to JnJ as a result of the separation of its Consumer Health business segment, as of August 30, 2023?',
  'Did AMD report customer concentration in FY22?',
]

const HEALTH_EVERY_MS = 5000

// Polls GET /health, so the dot follows the backend going down or coming back without a page reload.
function StatusDot() {
  const [status, setStatus] = useState('checking')
  useEffect(() => {
    let stopped = false
    const check = () => {
      if (document.hidden) return // no polling in a background tab; checked again when it is shown
      getHealth({ signal: AbortSignal.timeout(3000) })
        .then((body) => !stopped && setStatus(body?.status === 'ok' ? 'online' : 'offline'))
        .catch(() => !stopped && setStatus('offline'))
    }
    check()
    const id = setInterval(check, HEALTH_EVERY_MS)
    document.addEventListener('visibilitychange', check)
    return () => {
      stopped = true
      clearInterval(id)
      document.removeEventListener('visibilitychange', check)
    }
  }, [])
  const color = { checking: 'bg-neutral-300', online: 'bg-emerald-500', offline: 'bg-red-400' }[status]
  return (
    <span className="flex items-center gap-1.5 text-xs text-neutral-500">
      <span className={`h-2 w-2 rounded-full ${color}`} />
      backend {status}
    </span>
  )
}

function Thinking() {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(id)
  }, [])
  return (
    <div className="flex items-center gap-2 rounded-2xl border border-neutral-200 bg-white p-4 text-sm text-neutral-500 shadow-sm">
      <span className="flex gap-1">
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-neutral-400 [animation-delay:-0.3s]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-neutral-400 [animation-delay:-0.15s]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-neutral-400" />
      </span>
      Searching the filings… {seconds} s
      {seconds >= 10 && <span className="text-neutral-400">(the reranker takes ~45 s on CPU; Esc to stop)</span>}
    </div>
  )
}

export default function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [agent, setAgent] = useState(false)
  const [loading, setLoading] = useState(false)
  const bottomRef = useRef(null)
  const controllerRef = useRef(null) // AbortController of the request in flight

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function send(text) {
    const question = text.trim()
    if (question.length < 3 || loading) return
    setInput('')
    setMessages((m) => [...m, { role: 'user', text: question }])
    setLoading(true)
    const controller = new AbortController()
    controllerRef.current = controller
    try {
      const data = await ask(question, { agent, signal: controller.signal })
      setMessages((m) => [...m, { role: 'assistant', data }])
    } catch (err) {
      if (err.name === 'AbortError') {
        setMessages((m) => [...m, { role: 'stopped' }])
      } else {
        setMessages((m) => [...m, { role: 'error', text: err.message }])
      }
    } finally {
      controllerRef.current = null
      setLoading(false)
    }
  }

  function stop() {
    controllerRef.current?.abort()
  }

  // Esc stops the answer from anywhere on the page.
  useEffect(() => {
    function onEsc(e) {
      if (e.key === 'Escape') controllerRef.current?.abort()
    }
    window.addEventListener('keydown', onEsc)
    return () => window.removeEventListener('keydown', onEsc)
  }, [])

  function onKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      send(input)
    }
  }

  return (
    <div className="flex h-full flex-col">
      <header className="border-b border-neutral-200 bg-white">
        <div className="mx-auto flex max-w-3xl items-center justify-between px-4 py-3">
          <div>
            <h1 className="text-base font-semibold tracking-tight">Zecho</h1>
            <p className="text-xs text-neutral-500">Answers from SEC filings, with page citations</p>
          </div>
          <div className="flex items-center gap-4">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-neutral-600">
              <input
                type="checkbox"
                checked={agent}
                onChange={(e) => setAgent(e.target.checked)}
                className="accent-neutral-800"
              />
              Agent mode
            </label>
            <StatusDot />
          </div>
        </div>
      </header>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-4 px-4 py-6">
          {messages.length === 0 && (
            <div className="pt-16 text-center">
              <h2 className="text-xl font-semibold text-neutral-800">Ask about a filing</h2>
              <p className="mt-1 text-sm text-neutral-500">
                10-K, 10-Q, 8-K and earnings releases from FinanceBench. Name the company and the period.
              </p>
              <div className="mt-6 grid gap-2 text-left">
                {EXAMPLES.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => send(q)}
                    className="rounded-xl border border-neutral-200 bg-white px-4 py-3 text-sm text-neutral-700 shadow-sm hover:border-neutral-300 hover:bg-neutral-50"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) => (
            <Message key={i} message={m} />
          ))}
          {loading && <Thinking />}
          <div ref={bottomRef} />
        </div>
      </main>

      <footer className="border-t border-neutral-200 bg-white">
        <form
          className="mx-auto flex max-w-3xl items-end gap-2 px-4 py-3"
          onSubmit={(e) => {
            e.preventDefault()
            send(input)
          }}
        >
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask a question about a filing… (Enter to send, Shift+Enter for a new line)"
            className="max-h-40 min-h-11 flex-1 resize-none rounded-xl border border-neutral-300 bg-neutral-50 px-4 py-2.5 text-sm outline-none placeholder:text-neutral-400 focus:border-neutral-500 focus:bg-white"
          />
          {loading ? (
            <button
              type="button"
              onClick={stop}
              title="Stop waiting for this answer (Esc)"
              className="flex h-11 items-center gap-2 rounded-xl border border-neutral-300 bg-white px-5 text-sm font-medium text-neutral-700 hover:bg-neutral-100"
            >
              <span className="h-2.5 w-2.5 rounded-sm bg-neutral-700" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={input.trim().length < 3}
              className="h-11 rounded-xl bg-neutral-800 px-5 text-sm font-medium text-white hover:bg-neutral-700 disabled:cursor-not-allowed disabled:bg-neutral-300"
            >
              Ask
            </button>
          )}
        </form>
      </footer>
    </div>
  )
}
