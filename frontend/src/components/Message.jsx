import { useState } from 'react'
import ResearchActivity from './ResearchActivity'

// The LLM cites sources as [n]; gpt-oss sometimes writes 【n】 or 【n†L31-L38】 (the backend turns those into [n]).
const CITATION = /\[(\d+)\]|【(\d+)(?:†[^】]*)?】/g
const stripCitations = (text) => text.replace(CITATION, '').replace(/\s+([.,;:])/g, '$1').trim()

// Sentences of the answer, each keeping the citation markers that follow its full stop.
function sentences(text) {
  return text.split(/(?<=[.!?](?:\s*(?:\[\d+\]|【[^】]*】))*)\s+(?=["“(]?[A-Z0-9$])/)
}

// The sentences that cite source n: what the highlight on the page has to support.
function claimFor(text, n) {
  const marker = new RegExp(`\\[${n}\\]|【${n}(?:†[^】]*)?】`)
  const cited = sentences(text).filter((s) => marker.test(s))
  return stripCitations((cited.length ? cited : [text]).join(' '))
}

function CiteButton({ n, active, onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={`Open source ${n} in the filing`}
      className={`mx-0.5 inline-flex h-[1.25em] min-w-[1.25em] items-center justify-center rounded-full px-[0.35em] align-[0.12em] font-sans text-[0.62em] leading-none font-semibold transition-colors ${
        active ? 'bg-brand text-white ring-4 ring-brand/15' : 'bg-brand-soft text-brand hover:bg-brand hover:text-white'
      }`}
    >
      {n}
    </button>
  )
}

function InlineText({ text, onCite, activeN }) {
  const parts = []
  let last = 0
  for (const m of text.matchAll(CITATION)) {
    if (m.index > last) parts.push(text.slice(last, m.index))
    const n = Number(m[1] ?? m[2])
    parts.push(<CiteButton key={`${m.index}-${n}`} n={n} active={activeN === n} onClick={() => onCite(n)} />)
    last = m.index + m[0].length
  }
  if (last < text.length) parts.push(text.slice(last))
  return parts
}

function DocIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4 shrink-0 text-brand" fill="none" stroke="currentColor"
         strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" />
      <path d="M14 3v5h5M9 13h6M9 17h6" />
    </svg>
  )
}

const sourceLabel = (s) => [s.form, s.date, `p. ${s.page + 1}`].filter(Boolean).join(' · ')

function Sources({ sources, meta, onOpen }) {
  const [open, setOpen] = useState(false)
  if (!sources?.length) return null
  return (
    <div className="mt-6 border-t border-line">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center justify-between py-3 text-left text-ui font-medium text-muted hover:text-ink"
      >
        {sources.length} passages searched
        <svg viewBox="0 0 24 24" className={`h-4 w-4 transition-transform ${open ? 'rotate-90' : ''}`} fill="none"
             stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M9 6l6 6-6 6" />
        </svg>
      </button>
      {open && (
        <div className="pb-4">
          <ol className="space-y-2">
            {sources.map((s) => (
              <li key={s.n} className="rounded-xl border border-line bg-surface p-3.5">
                <button
                  type="button"
                  onClick={() => onOpen(s)}
                  className="mb-1 flex flex-wrap items-center gap-x-2 text-left text-meta text-muted hover:text-brand"
                >
                  <span className="flex h-5 min-w-5 items-center justify-center rounded-full bg-brand-soft px-1 text-[11px] font-semibold text-brand">
                    {s.n}
                  </span>
                  <span className="font-medium text-ink hover:text-brand">
                    {s.company ? `${s.company} · ` : ''}
                    {sourceLabel(s)}
                  </span>
                  {s.chunk_type && s.chunk_type !== 'text' && <span>· {s.chunk_type}</span>}
                  {typeof s.score === 'number' && <span>· score {s.score.toFixed(3)}</span>}
                </button>
                <p className="max-h-40 overflow-y-auto text-meta whitespace-pre-wrap text-ink/80">{s.text}</p>
              </li>
            ))}
          </ol>
          <p className="mt-3 flex flex-wrap gap-x-3 text-meta text-muted">{meta}</p>
        </div>
      )}
    </div>
  )
}

function AssistantMessage({ data, onCite, active }) {
  const sources = data.sources ?? []
  const byN = Object.fromEntries(sources.map((s) => [s.n, s]))
  const activeN = active?.n

  function open(n, claim) {
    const s = byN[n]
    if (s) onCite({ ...s, n, claim: claim ?? claimFor(data.answer, n), question: data.question })
  }

  // First sentence as the headline, unless it is long or the model abstained.
  const parts = sentences(data.answer)
  const headline = !data.abstained && parts.length && stripCitations(parts[0]).length <= 140 ? parts[0] : null
  const rest = headline ? parts.slice(1).join(' ') : data.answer

  // One link per cited page, opened at the first [n] that points to it.
  const links = (data.citations ?? []).map((c) => {
    const s = sources.find((x) => x.doc_name === c.doc_name && x.page === c.page)
    return { ...c, n: s?.n }
  })

  const meta = [
    data.config,
    data.agent && `agent${data.route ? `: ${data.route}` : ''}`,
    data.model,
    `${(data.latency_ms / 1000).toFixed(1)} s${data.cached ? ' (cached)' : ''}`,
  ]
    .filter(Boolean)
    .map((m) => <span key={m}>{m}</span>)

  return (
    <div>
      {data.abstained && (
        <span className="mb-3 inline-flex items-center gap-1.5 rounded-full bg-rust-soft px-3 py-1 text-meta font-medium text-rust">
          Abstained: not enough evidence in the filings
        </span>
      )}
      {headline && (
        <p className="font-display text-[26px] leading-[34px] font-semibold tracking-[-0.02em] text-ink">
          <InlineText text={headline} onCite={(n) => open(n)} activeN={activeN} />
        </p>
      )}
      {rest && (
        <p className={`max-w-[68ch] text-body whitespace-pre-wrap text-ink/90 ${headline ? 'mt-3' : ''}`}>
          <InlineText text={rest} onCite={(n) => open(n)} activeN={activeN} />
        </p>
      )}

      {links.length > 0 && (
        <div className="mt-5 flex flex-wrap gap-2">
          {links.map((c) => {
            const isActive = active && active.doc_name === c.doc_name && active.page === c.page
            return (
              <button
                key={`${c.doc_name}-${c.page}`}
                type="button"
                onClick={() => c.n && open(c.n)}
                title={`${c.company ?? c.doc_name}, page ${c.page_label}`}
                className={`flex items-center gap-2 rounded-full border py-1.5 pr-3.5 pl-2.5 text-ui transition-colors ${
                  isActive ? 'border-brand bg-brand-soft' : 'border-line bg-surface hover:border-line-strong hover:bg-sunken'
                }`}
              >
                <DocIcon />
                <span className="font-medium text-ink">
                  {[c.form, c.date, `p. ${c.page_label}`].filter(Boolean).join(' · ')}
                </span>
              </button>
            )
          })}
        </div>
      )}

      <Sources sources={sources} meta={meta} onOpen={(s) => open(s.n, stripCitations(data.answer))} />
    </div>
  )
}

export default function Message({ message, onCite, active }) {
  if (message.role === 'user') {
    return (
      <div className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-md bg-sunken px-4 py-2.5 text-body whitespace-pre-wrap text-ink">
        {message.text}
      </div>
    )
  }
  if (message.role === 'stopped') {
    return <div className="text-meta text-muted italic">Stopped. Ask again or try another question.</div>
  }
  if (message.role === 'error') {
    return (
      <div className="rounded-xl border border-rust/30 bg-rust-soft px-4 py-3 text-ui text-ink">
        <span className="font-medium text-rust">The question was not answered.</span> {message.text}
      </div>
    )
  }
  return (
    <div className="space-y-4">
      {message.activity && <ResearchActivity activity={message.activity} running={false} />}
      <AssistantMessage data={message.data} onCite={onCite} active={active} />
    </div>
  )
}
