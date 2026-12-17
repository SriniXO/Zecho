import { useCallback, useEffect, useRef, useState } from 'react'
import { applyEvent, finishActivity, newActivity } from './activity'
import { askStream, getHealth } from './api'
import FilingViewer from './components/FilingViewer'
import Message from './components/Message'
import ResearchActivity from './components/ResearchActivity'
import { useTheme } from './theme'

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
  checking: { dot: 'bg-line-strong', text: 'Connecting…' },
  starting: { dot: 'bg-amber-500 animate-pulse', text: 'Starting up' },
  online: { dot: 'bg-emerald-500', text: 'Online' },
  offline: { dot: 'bg-rust', text: 'Offline' },
}

function StatusLine({ status, onRetry, className = '' }) {
  const s = STATUS[status]
  return (
    <p className={`flex items-center gap-2 text-meta text-muted ${className}`} role="status">
      <span className={`h-2 w-2 shrink-0 rounded-full ${s.dot}`} />
      <span>{s.text === 'Online' ? 'Filing search online' : s.text}</span>
      {status === 'offline' && (
        <button
          type="button"
          onClick={onRetry}
          className="font-medium text-brand hover:text-brand-dark"
        >
          Retry
        </button>
      )}
    </p>
  )
}

function ThemeSwitch({ theme, onToggle }) {
  const dark = theme === 'dark'
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
      title={dark ? 'Light mode' : 'Dark mode'}
      className="flex h-8 w-8 items-center justify-center rounded-lg text-muted transition-colors hover:bg-sunken hover:text-ink"
    >
      <svg viewBox="0 0 24 24" className="h-[18px] w-[18px]" fill="none" stroke="currentColor" strokeWidth="1.8"
           strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        {dark ? (
          <>
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
          </>
        ) : (
          <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />
        )}
      </svg>
    </button>
  )
}

function Toggle({ checked, onChange, children }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="flex items-center gap-2.5 text-ui font-medium text-ink"
    >
      <span
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors ${
          checked ? 'bg-brand' : 'bg-line-strong'
        }`}
      >
        <span
          className={`h-4 w-4 rounded-full bg-white shadow-sm transition-transform ${
            checked ? 'translate-x-[18px]' : 'translate-x-[2px]'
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
      className="overflow-hidden rounded-2xl border border-line-strong bg-surface shadow-[0_1px_2px_rgba(18,22,28,0.04),0_8px_24px_-12px_rgba(18,22,28,0.12)] transition focus-within:border-brand focus-within:ring-4 focus-within:ring-brand/10"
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
        className="block max-h-60 w-full resize-none bg-transparent px-5 pt-4 pb-2 text-body text-ink outline-none placeholder:text-muted/70"
      />
      <div className="flex items-center justify-between gap-4 px-4 pt-1 pb-3">
        <Toggle checked={agent} onChange={onAgentChange}>
          Agent mode
        </Toggle>
        {loading ? (
          <button
            type="button"
            onClick={onStop}
            title="Stop waiting for this answer (Esc)"
            className="flex h-9 items-center gap-2 rounded-full border border-line-strong bg-surface px-4 text-ui font-medium text-ink hover:bg-sunken"
          >
            <span className="h-2.5 w-2.5 rounded-sm bg-ink" />
            Stop
          </button>
        ) : (
          <button
            type="submit"
            disabled={!ready}
            className="h-9 rounded-full bg-brand px-5 text-ui font-medium text-white transition-colors hover:bg-brand-dark disabled:cursor-not-allowed disabled:bg-line-strong"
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
      className="flex items-center gap-2 rounded-full border border-line-strong bg-surface py-1.5 pr-1.5 pl-5 shadow-[0_8px_24px_-14px_rgba(18,22,28,0.18)] transition focus-within:border-brand focus-within:ring-4 focus-within:ring-brand/10"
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
        className="min-w-0 flex-1 bg-transparent py-1.5 text-body text-ink outline-none placeholder:text-muted/70"
      />
      {loading ? (
        <button
          type="button"
          onClick={onStop}
          aria-label="Stop"
          title="Stop waiting for this answer (Esc)"
          className="flex h-9 w-9 items-center justify-center rounded-full bg-sunken hover:bg-line"
        >
          <span className="h-2.5 w-2.5 rounded-[2px] bg-ink" />
        </button>
      ) : (
        <button
          type="submit"
          aria-label="Ask"
          disabled={value.trim().length < 3}
          className="flex h-9 w-9 items-center justify-center rounded-full bg-brand text-white transition-colors hover:bg-brand-dark disabled:cursor-not-allowed disabled:bg-line-strong"
        >
          <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.4"
               strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M12 19V5M5 12l7-7 7 7" />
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
      className="h-4 w-4 shrink-0 text-muted transition group-hover:translate-x-0.5 group-hover:text-brand"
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
      <h2 className="text-ui font-medium text-muted">Try an example</h2>
      <ul className="mt-2 -mx-3">
        {EXAMPLES.map((ex) => (
          <li key={ex.question}>
            <button
              type="button"
              onClick={() => onPick(ex.question)}
              className="group flex w-full items-center gap-4 rounded-xl px-3 py-3 text-left transition-colors hover:bg-surface"
            >
              <span className="flex flex-1 flex-col gap-0.5 sm:flex-row sm:items-baseline sm:gap-6">
                <span className="shrink-0 sm:w-44">
                  <span className="text-ui font-medium text-ink">{ex.company}</span>
                  <span className="ml-2 text-meta text-muted">{ex.period}</span>
                </span>
                <span className="text-body text-ink/90 group-hover:text-ink">{ex.label}</span>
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
  const { theme, toggle: toggleTheme } = useTheme()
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
      <header className="border-b border-line bg-surface/80 backdrop-blur">
        <div className="flex items-center gap-3 px-6 py-3">
          <button
            type="button"
            onClick={startOver}
            title="New question"
            className="flex items-center gap-2 text-[17px] leading-6 font-semibold tracking-tight text-ink"
          >
            <span className="flex h-6 w-6 items-center justify-center rounded-md bg-ink text-[13px] font-bold text-paper">
              Z
            </span>
            Zecho
          </button>
          <span className="text-ui text-muted">SEC filing research</span>
          <StatusLine status={status} onRetry={retry} className="ml-auto" />
          <span className="h-5 w-px bg-line" aria-hidden="true" />
          <ThemeSwitch theme={theme} onToggle={toggleTheme} />
        </div>
      </header>

      {/* Everything under the header is drawn at --body-zoom (index.css), the header at full size. */}
      <div className="app-body flex min-h-0 flex-1 flex-col">
      {empty ? (
        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl px-6 pt-20 pb-16 sm:pt-28">
            <h1 className="font-display text-[34px] leading-[40px] font-semibold tracking-[-0.025em] text-ink sm:text-[40px] sm:leading-[46px]">
              Ask a filing a question.
            </h1>
            <p className="mt-3 max-w-[56ch] text-body text-muted">
              Name the company and the period. Every figure in the answer links to the page of the 10-K, 10-Q or
              earnings release it came from.
            </p>
            <div className="mt-8">{composer(true)}</div>
            <Examples onPick={send} />
          </div>
        </main>
      ) : (
        <div className="flex min-h-0 flex-1">
          {/* The chat and the filing scroll on their own, so the answer stays in view while reading the page. */}
          <section className={`flex min-w-0 flex-1 flex-col ${viewer ? 'lg:w-[45%] lg:flex-none' : ''}`}>
            <main className="flex-1 overflow-y-auto">
              <div className={`mx-auto space-y-8 py-10 ${viewer ? 'px-6 lg:px-10' : 'max-w-3xl px-6'}`}>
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
            <div className={`w-full pt-2 pb-6 ${viewer ? 'px-6 lg:px-10' : 'mx-auto max-w-3xl px-6'}`}>
              <FollowUp value={input} onChange={setInput} onSend={() => send(input)} onStop={stop} loading={loading} />
              {status !== 'online' && <StatusLine status={status} onRetry={retry} className="mt-3" />}
            </div>
          </section>

          {viewer && (
            <aside className="fixed inset-0 z-30 lg:static lg:z-auto lg:w-[55%] lg:flex-none lg:border-l lg:border-line lg:shadow-[-12px_0_32px_-24px_rgba(18,22,28,0.25)]">
              <FilingViewer key={viewerKey} cite={viewer} onClose={() => setViewer(null)} />
            </aside>
          )}
        </div>
      )}
      </div>
    </div>
  )
}
