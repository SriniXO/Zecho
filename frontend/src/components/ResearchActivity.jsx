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
      <span className="flex h-12 w-12 items-center justify-center rounded-full border-2 border-brand bg-white text-brand">
        <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="2.2"
             strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M5 12.5l4.5 4.5L19 7.5" />
        </svg>
      </span>
    )
  }
  if (status === 'active') {
    return (
      <span className="flex h-14 w-14 items-center justify-center rounded-full bg-brand text-white ring-[10px] ring-brand/10">
        <svg viewBox="0 0 24 24" className="h-7 w-7" fill="none" stroke="currentColor" strokeWidth="2.2"
             strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M4 12h15M13 6l6 6-6 6" />
        </svg>
      </span>
    )
  }
  return <span className="h-8 w-8 rounded-full border-2 border-[#b9b5ae] bg-white" />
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
                className={`absolute top-8 right-1/2 h-[2px] w-full -translate-y-1/2 ${reached ? 'bg-brand' : 'bg-[#cfcbc4]'}`}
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
              <span className="flex h-16 items-center">
                <StepIcon status={status} />
              </span>
              <span
                className={`mt-2 text-body ${
                  status === 'active' ? 'font-semibold text-brand' : 'text-ink'
                } ${shown === s && status !== 'active' ? 'underline decoration-line underline-offset-4' : ''}`}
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
    <div className="mt-6 border-t border-line pt-5">
      <p className="text-ui text-brand">
        Stage {k + 1} of {activity.stages.length}
      </p>
      <h3 className="mt-1 font-serif text-[26px] leading-9 font-semibold text-ink">{TITLES[stage] ?? stage}</h3>
      {info.message && <p className="mt-1 text-body text-ink">{info.message}</p>}
      {info.filings?.length > 0 && (
        <ul className="mt-3 flex flex-wrap gap-2">
          {info.filings.slice(0, 6).map((f) => (
            <li key={f.doc_name} className="rounded-md border border-line bg-paper px-3 py-1 text-meta text-ink">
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
        className="flex items-center gap-2 text-ui text-muted hover:text-brand"
      >
        <svg viewBox="0 0 24 24" className="h-5 w-5 text-brand" fill="none" stroke="currentColor" strokeWidth="2.2"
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
    <section className="rounded-lg border border-line bg-[#fdfcfa] px-9 py-7" aria-live="polite">
      <div className="flex items-baseline justify-between gap-4">
        <h2 className="font-serif text-[30px] leading-10 font-semibold text-ink">Research activity</h2>
        <span className="flex items-center gap-4 text-meta text-muted">
          {seconds} s
          {!running && (
            <button type="button" onClick={() => setOpen(false)} className="text-brand hover:underline">
              Hide
            </button>
          )}
        </span>
      </div>
      <div className="mt-5">
        <Stepper activity={activity} shown={shown} onPick={setPicked} />
      </div>
      <StageDetail activity={activity} stage={shown} seconds={seconds} running={running} />
    </section>
  )
}
