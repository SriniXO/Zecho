import { useEffect, useState } from 'react'

const LABELS = {
  scope: 'Scope',
  search: 'Search',
  merge: 'Merge',
  rerank: 'Rerank',
  compose: 'Compose',
  answer: 'Answer',
}
const TITLES = {
  scope: 'Finding the filings',
  search: 'Searching passages',
  merge: 'Merging results',
  rerank: 'Reranking passages',
  compose: 'Composing the answer',
  answer: 'Answer ready',
}

const statusOf = (activity, s) => activity.byStage[s]?.status ?? 'pending'

function currentStage(activity) {
  const { stages } = activity
  const active = stages.filter((s) => statusOf(activity, s) === 'active')
  if (active.length) return active.at(-1)
  const done = stages.filter((s) => statusOf(activity, s) === 'done')
  return done.at(-1) ?? stages[0]
}

// --- view ---

function StepIcon({ status }) {
  if (status === 'done') {
    return (
      <span className="flex h-6 w-6 items-center justify-center rounded-full bg-brand text-white">
        <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="3"
             strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M5 12.5l4.5 4.5L19 7.5" />
        </svg>
      </span>
    )
  }
  if (status === 'active') {
    return (
      <span className="flex h-6 w-6 items-center justify-center rounded-full bg-surface ring-2 ring-brand">
        <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-brand motion-reduce:animate-none" />
      </span>
    )
  }
  return <span className="h-6 w-6 rounded-full border-2 border-line-strong bg-surface" />
}

function Stepper({ activity, shown, onPick }) {
  const { stages } = activity
  return (
    <ol className="flex">
      {stages.map((s, i) => {
        const status = statusOf(activity, s)
        const reached = status !== 'pending'
        return (
          <li key={s} className="relative flex flex-1 flex-col items-center">
            {i > 0 && (
              <span
                aria-hidden="true"
                className={`absolute top-3 right-1/2 h-[2px] w-full -translate-y-1/2 ${reached ? 'bg-brand' : 'bg-line'}`}
              />
            )}
            <button
              type="button"
              disabled={!reached}
              onClick={() => onPick(s)}
              aria-current={status === 'active' ? 'step' : undefined}
              title={reached ? `Show what happened in ${LABELS[s]}` : undefined}
              className="relative z-10 flex flex-col items-center disabled:cursor-default"
            >
              <span className="flex h-6 items-center">
                <StepIcon status={status} />
              </span>
              <span
                className={`mt-2 text-meta ${
                  status === 'active' ? 'font-medium text-brand' : status === 'done' ? 'text-ink' : 'text-muted'
                } ${shown === s && status !== 'active' ? 'underline decoration-line-strong underline-offset-4' : ''}`}
              >
                {LABELS[s] ?? s}
              </span>
            </button>
          </li>
        )
      })}
    </ol>
  )
}

function useElapsed(startedAt, finishedAt) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (finishedAt) return
    const id = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(id)
  }, [finishedAt])
  return Math.max(0, Math.round(((finishedAt ?? now) - startedAt) / 1000))
}

function StageDetail({ activity, stage, seconds, running }) {
  const info = activity.byStage[stage] ?? { details: [] }
  const k = activity.stages.indexOf(stage)
  const slowRerank = running && stage === 'rerank' && info.status === 'active' && seconds >= 10
  return (
    <div className="mt-5 border-t border-line pt-4">
      <p className="text-meta text-muted">
        Step {k + 1} of {activity.stages.length}
      </p>
      <h3 className="mt-0.5 text-[16px] leading-6 font-semibold text-ink">{TITLES[stage] ?? stage}</h3>
      {info.message && <p className="mt-0.5 text-ui text-muted">{info.message}</p>}
      {info.filings?.length > 0 && (
        <ul className="mt-3 flex flex-wrap gap-2">
          {info.filings.slice(0, 6).map((f) => (
            <li key={f.doc_name} className="rounded-full border border-line bg-paper px-3 py-1 text-meta text-ink">
              {f.company} · {f.label}
            </li>
          ))}
          {info.filings.length > 6 && (
            <li className="px-1 py-1 text-meta text-muted">and {info.filings.length - 6} more</li>
          )}
        </ul>
      )}
      {(info.details.length > 0 || slowRerank) && (
        <ul className="mt-3 space-y-1 text-ui text-muted">
          {info.details.map((d) => (
            <li key={d} className="flex gap-2">
              <span className="text-brand" aria-hidden="true">✓</span>
              {d}
            </li>
          ))}
          {slowRerank && <li>The reranker runs on the CPU, so this step takes about 20–45 s.</li>}
        </ul>
      )}
    </div>
  )
}

// The live pipeline while an answer is on its way; collapsed to one line above the answer afterwards.
export default function ResearchActivity({ activity, running }) {
  const [picked, setPicked] = useState(null)
  const [open, setOpen] = useState(false)
  const seconds = useElapsed(activity.startedAt, activity.finishedAt)
  const current = currentStage(activity)
  const shown = picked && activity.byStage[picked] ? picked : current

  if (!running && !open) {
    return (
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="flex items-center gap-2 text-meta text-muted hover:text-ink"
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4 text-brand" fill="none" stroke="currentColor" strokeWidth="2.2"
             strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M5 12.5l4.5 4.5L19 7.5" />
        </svg>
        Research activity · {activity.stages.length} stages · {seconds} s
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2"
             strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M9 6l6 6-6 6" />
        </svg>
      </button>
    )
  }

  return (
    <section className="rounded-2xl border border-line bg-surface px-6 py-5 shadow-[0_1px_2px_rgba(18,22,28,0.04)]" aria-live="polite">
      <div className="flex items-baseline justify-between gap-4">
        <h2 className="text-ui font-semibold text-ink">Research activity</h2>
        <span className="flex items-center gap-4 text-meta text-muted">
          {seconds} s
          {!running && (
            <button type="button" onClick={() => setOpen(false)} className="text-brand hover:underline">
              Hide
            </button>
          )}
        </span>
      </div>
      <div className="mt-4">
        <Stepper activity={activity} shown={shown} onPick={setPicked} />
      </div>
      <StageDetail activity={activity} stage={shown} seconds={seconds} running={running} />
    </section>
  )
}
