import { useCallback, useEffect, useRef, useState } from 'react'
import { applyEvent, finishActivity, newActivity } from './activity'
import { askStream, getHealth } from './api'
import FilingViewer from './components/FilingViewer'
import Message from './components/Message'
import ResearchActivity from './components/ResearchActivity'

// `label` is what the page shows; `question` is the FinanceBench question that is sent.
const EXAMPLES = [
  {
    company: 'PepsiCo',
    period: 'May 2023',
    label: 'How much did the revolving credit agreement increase?',
    question: 'By how much did Pepsico increase its unsecured five year revolving credit agreement on May 26, 2023?',
  },
  {
    company: 'Johnson & Johnson',
    period: 'August 2023',
    label: 'What gain did the Consumer Health separation generate?',
    question:
      'What is the amount of the gain accruing to JnJ as a result of the separation of its Consumer Health business segment, as of August 30, 2023?',
  },
  {
    company: 'AMD',
    period: 'FY 2022',
    label: 'Did AMD disclose customer concentration?',
    question: 'Did AMD report customer concentration in FY22?',
  },
]

const HEALTH_EVERY_MS = 5000

// Polls GET /health, so the status follows the backend going down or coming back without a page reload.
// status: checking | starting (models still loading) | online | offline
function useHealth() {
  const [status, setStatus] = useState('checking')
  const stoppedRef = useRef(false)

  const check = useCallback(() => {
    if (document.hidden) return // no polling in a background tab; checked again when it is shown
    getHealth({ signal: AbortSignal.timeout(3000) })
      .then((body) => {
        if (stoppedRef.current) return
        if (body?.status !== 'ok') setStatus('offline')
        else setStatus(body.ready === false ? 'starting' : 'online')
      })
      .catch(() => !stoppedRef.current && setStatus('offline'))
  }, [])

  useEffect(() => {
    stoppedRef.current = false
    check()
    const id = setInterval(check, HEALTH_EVERY_MS)
    document.addEventListener('visibilitychange', check)
    return () => {
      stoppedRef.current = true
      clearInterval(id)
      document.removeEventListener('visibilitychange', check)
    }
  }, [check])

  const retry = useCallback(() => {
    setStatus('checking')
    check()
  }, [check])

  return { status, retry }
}

const STATUS = {
  checking: { dot: 'bg-line', text: 'Checking filing search…' },
  starting: { dot: 'bg-amber-500', text: 'Filing search is starting up…' },
  online: { dot: 'bg-emerald-600', text: 'Filing search is online.' },
  offline: { dot: 'bg-rust', text: 'Filing search is offline.' },
}

function StatusLine({ status, onRetry, className = '' }) {
  const s = STATUS[status]
  return (
    <p className={`flex items-center gap-3 text-ui text-ink ${className}`} role="status">
      <span className={`h-3 w-3 shrink-0 rounded-full ${s.dot}`} />
      <span>{s.text}</span>
      {status === 'offline' && (
        <button
          type="button"
          onClick={onRetry}
          className="font-semibold text-brand underline underline-offset-2 hover:text-brand-dark"
        >
          Retry
        </button>
      )}
    </p>
  )
}

function Toggle({ checked, onChange, children }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="flex items-center gap-3 text-ui font-semibold text-ink"
    >
      <span
        className={`relative inline-flex h-7 w-[52px] shrink-0 items-center rounded-full border transition-colors ${
          checked ? 'border-brand bg-brand' : 'border-line bg-[#ece8e1]'
        }`}
      >
        <span
          className={`h-[22px] w-[22px] rounded-full bg-white shadow-sm transition-transform ${
            checked ? 'translate-x-[26px]' : 'translate-x-[2px]'
          }`}
        />
      </span>
      {children}
    </button>
  )
}

function Composer({ value, onChange, onSend, onStop, loading, agent, onAgentChange, tall }) {
  const ready = value.trim().length >= 3
  return (
    <form
      className="overflow-hidden rounded-lg border border-[#c9c4bb] bg-white transition-colors focus-within:border-muted"
      onSubmit={(e) => {
        e.preventDefault()
        onSend()
      }}
    >
      <textarea
        rows={tall ? 5 : 2}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault()
            onSend()
          }
        }}
        placeholder="Ask a question about a filing…"
        aria-label="Question"
        className="block max-h-60 w-full resize-none bg-white px-5 py-4 text-body text-ink outline-none placeholder:text-muted/80"
      />
      <div className="flex items-center justify-between gap-4 border-t border-line bg-[#fdfcf9] px-4 py-2.5">
        <Toggle checked={agent} onChange={onAgentChange}>
          Agent mode
        </Toggle>
        {loading ? (
          <button
            type="button"
            onClick={onStop}
            title="Stop waiting for this answer (Esc)"
            className="flex h-10 items-center gap-2 rounded-md border border-line bg-white px-5 text-ui font-semibold text-ink hover:bg-paper"
          >
            <span className="h-2.5 w-2.5 rounded-sm bg-ink" />
            Stop
          </button>
        ) : (
          <button
            type="submit"
            disabled={!ready}
            className="h-10 rounded-md bg-brand px-6 text-ui font-semibold text-white transition-colors hover:bg-brand-dark disabled:cursor-not-allowed disabled:bg-[#cfccc6]"
          >
            Ask
          </button>
        )}
      </div>
    </form>
  )
}

// The question box under a conversation: one line and a send button (Agent mode keeps its setting).
function FollowUp({ value, onChange, onSend, onStop, loading }) {
  return (
    <form
      className="flex items-center gap-2 rounded-lg border border-[#c9c4bb] bg-white py-1.5 pr-1.5 pl-5 transition-colors focus-within:border-muted"
      onSubmit={(e) => {
        e.preventDefault()
        onSend()
      }}
    >
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Ask a follow-up…"
        aria-label="Question"
        className="min-w-0 flex-1 bg-transparent py-2 text-body text-ink outline-none placeholder:text-muted/80"
      />
      {loading ? (
        <button
          type="button"
          onClick={onStop}
          aria-label="Stop"
          title="Stop waiting for this answer (Esc)"
          className="flex h-11 w-14 items-center justify-center rounded-md bg-[#ece8e1] hover:bg-[#e2ddd4]"
        >
          <span className="h-3 w-3 rounded-sm bg-ink" />
        </button>
      ) : (
        <button
          type="submit"
          aria-label="Ask"
          disabled={value.trim().length < 3}
          className="flex h-11 w-14 items-center justify-center rounded-md bg-brand text-white transition-colors hover:bg-brand-dark disabled:cursor-not-allowed disabled:bg-[#cfccc6]"
        >
          <svg viewBox="0 0 24 24" className="h-6 w-6" fill="currentColor" aria-hidden="true">
            <path d="M3.4 20.4l17.45-7.48a1 1 0 0 0 0-1.84L3.4 3.6a.99.99 0 0 0-1.39.91L2 9.12c0 .5.37.93.87.99L17 12 2.87 13.88c-.5.07-.87.5-.87 1l.01 4.61c0 .71.73 1.2 1.39.91z" />
          </svg>
        </button>
      )}
    </form>
  )
}

function Arrow() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="h-6 w-6 shrink-0 text-ink transition-transform group-hover:translate-x-1"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M4 12h16M14 6l6 6-6 6" />
    </svg>
  )
}

function Examples({ onPick }) {
  return (
    <section className="mt-12">
      <h2 className="font-serif text-[26px] leading-[34px] font-semibold text-ink">Example questions</h2>
      <ul className="mt-3">
        {EXAMPLES.map((ex) => (
          <li key={ex.question} className="border-b border-line">
            <button
              type="button"
              onClick={() => onPick(ex.question)}
              className="group flex w-full items-center gap-4 py-3 text-left"
            >
              <span className="flex flex-1 flex-col gap-1 sm:flex-row sm:items-center sm:gap-6">
                <span className="shrink-0 sm:w-48">
                  <span className="block text-ui font-semibold text-ink">{ex.company}</span>
                  <span className="block text-meta text-muted">{ex.period}</span>
                </span>
                <span className="text-body text-ink group-hover:text-brand">{ex.label}</span>
              </span>
              <Arrow />
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}

export default function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [agent, setAgent] = useState(false)
  const [loading, setLoading] = useState(false)
  const [activity, setActivity] = useState(null) // live Research activity of the question on its way
  const [viewer, setViewer] = useState(null) // the open citation: {msg, doc_name, page, n, claim, question, ...}
  const { status, retry } = useHealth()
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
    let act = newActivity() // also kept in a local, so the finished answer gets the last state
    setActivity(act)
    try {
      const data = await askStream(question, {
        agent,
        signal: controller.signal,
        onEvent: (event) => {
          act = applyEvent(act, event)
          setActivity(act)
        },
      })
      const headline = data.abstained
        ? 'Not enough evidence in the filings to answer.'
        : data.answer.replace(/\[\d+\]|【[^】]*】/g, '').split(/(?<=[.!?])\s+/)[0].trim()
      setMessages((m) => [...m, { role: 'assistant', data, activity: finishActivity(act, headline) }])
    } catch (err) {
      if (err.name === 'AbortError') {
        setMessages((m) => [...m, { role: 'stopped' }])
      } else {
        setMessages((m) => [...m, { role: 'error', text: err.message }])
      }
    } finally {
      controllerRef.current = null
      setActivity(null)
      setLoading(false)
    }
  }

  function stop() {
    controllerRef.current?.abort()
  }

  function startOver() {
    if (loading) return
    setMessages([])
    setInput('')
    setViewer(null)
  }

  // Esc stops the answer from anywhere on the page; with no answer on the way it closes the filing.
  useEffect(() => {
    function onEsc(e) {
      if (e.key !== 'Escape') return
      if (controllerRef.current) controllerRef.current.abort()
      else setViewer(null)
    }
    window.addEventListener('keydown', onEsc)
    return () => window.removeEventListener('keydown', onEsc)
  }, [])

  const composer = (tall) => (
    <Composer
      value={input}
      onChange={setInput}
      onSend={() => send(input)}
      onStop={stop}
      loading={loading}
      agent={agent}
      onAgentChange={setAgent}
      tall={tall}
    />
  )
  const empty = messages.length === 0 && !loading
  const viewerKey = viewer && [viewer.msg, viewer.doc_name, viewer.page, viewer.n, viewer.claim].join('|')

  return (
    <div className="flex h-full flex-col">
      <header className="border-b border-line">
        <div className="flex items-center gap-5 px-8 py-3">
          <button
            type="button"
            onClick={startOver}
            title="New question"
            className="font-serif text-[24px] leading-8 font-bold text-brand"
          >
            Zecho
          </button>
          <span className="h-7 w-px bg-line" aria-hidden="true" />
          <span className="text-body text-ink/85">SEC filing research</span>
        </div>
      </header>

      {/* Everything under the header is drawn at --body-zoom (index.css), the header at full size. */}
      <div className="app-body flex min-h-0 flex-1 flex-col">
      {empty ? (
        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-5xl px-6 pt-16 pb-16">
            <h1 className="font-serif text-[36px] leading-[44px] font-semibold tracking-[-0.01em] text-ink">
              Ask about a filing
            </h1>
            <p className="mt-2 text-body text-ink">
              Include a company and a reporting period. Answers link to the filing page.
            </p>
            <div className="mt-8">{composer(true)}</div>
            <StatusLine status={status} onRetry={retry} className="mt-5" />
            <Examples onPick={send} />
          </div>
        </main>
      ) : (
        <div className="flex min-h-0 flex-1">
          {/* The chat and the filing scroll on their own, so the answer stays in view while reading the page. */}
          <section className={`flex min-w-0 flex-1 flex-col ${viewer ? 'lg:w-[45%] lg:flex-none' : ''}`}>
            <main className="flex-1 overflow-y-auto">
              <div className={`mx-auto space-y-7 py-8 ${viewer ? 'px-6 lg:px-12' : 'max-w-5xl px-6'}`}>
                {messages.map((m, i) => (
                  <Message
                    key={i}
                    message={m}
                    onCite={(c) => setViewer({ ...c, msg: i })}
                    active={viewer?.msg === i ? viewer : null}
                  />
                ))}
                {loading && activity && <ResearchActivity activity={activity} running />}
                <div ref={bottomRef} />
              </div>
            </main>
            <div className={`w-full pt-2 pb-6 ${viewer ? 'px-6 lg:px-12' : 'mx-auto max-w-5xl px-6'}`}>
              <FollowUp value={input} onChange={setInput} onSend={() => send(input)} onStop={stop} loading={loading} />
              {status !== 'online' && <StatusLine status={status} onRetry={retry} className="mt-3" />}
            </div>
          </section>

          {viewer && (
            <aside className="fixed inset-0 z-30 lg:static lg:z-auto lg:w-[55%] lg:flex-none lg:border-l lg:border-line">
              <FilingViewer key={viewerKey} cite={viewer} onClose={() => setViewer(null)} />
            </aside>
          )}
        </div>
      )}
      </div>
    </div>
  )
}
