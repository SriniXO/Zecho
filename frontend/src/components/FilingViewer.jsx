import { useEffect, useRef, useState } from 'react'
import { getFiling, getPassage, pageImageUrl, pdfUrl } from '../api'

const ZOOMS = [50, 75, 100, 125, 150, 175, 200]

function IconButton({ label, onClick, disabled, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      title={label}
      className="flex h-8 w-8 items-center justify-center rounded-lg text-ink hover:bg-sunken disabled:cursor-not-allowed disabled:opacity-35"
    >
      {children}
    </button>
  )
}

const Svg = ({ d, className = 'h-4 w-4' }) => (
  <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="1.8"
       strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={d} />
  </svg>
)

// The cited page with the supporting passage highlighted and the citation number in the margin.
// `cite`: {doc_name, page (zero-based), n, claim, question, company?, form?, date?}
export default function FilingViewer({ cite, onClose }) {
  const [page, setPage] = useState(cite.page)
  const [zoom, setZoom] = useState(100)
  const [info, setInfo] = useState(null)
  const [passage, setPassage] = useState(null) // null while loading; {boxes: []} when not found
  const [loaded, setLoaded] = useState(false) // page image
  const markRef = useRef(null)
  const onCitedPage = page === cite.page

  useEffect(() => {
    const c = new AbortController()
    getFiling(cite.doc_name, { signal: c.signal }).then(setInfo).catch(() => {})
    getPassage(cite.doc_name, cite.page, { claim: cite.claim, question: cite.question, signal: c.signal })
      .then(setPassage)
      .catch((e) => e.name !== 'AbortError' && setPassage({ boxes: [], error: e.message }))
    return () => c.abort()
  }, [cite])

  // Bring the highlight into view once the page and the passage are both there, and again after a zoom.
  useEffect(() => {
    if (loaded && onCitedPage && passage?.boxes?.length) {
      markRef.current?.scrollIntoView({ block: 'center', inline: 'center', behavior: 'smooth' })
    }
  }, [loaded, onCitedPage, passage, zoom])

  function goTo(p) {
    setLoaded(false)
    setPage(p)
  }

  function zoomBy(step) {
    const next = ZOOMS[ZOOMS.indexOf(zoom) + step]
    if (next > 125 !== zoom > 125) setLoaded(false) // a sharper image is loaded above 125%
    setZoom(next)
  }

  const nPages = info?.n_pages
  const boxes = onCitedPage && passage ? passage.boxes : []
  const pct = (v, total) => `${(v / total) * 100}%`
  // The margin number sits beside the line that starts furthest left (where a reader's eye goes first).
  const anchor = boxes.length ? boxes.reduce((a, b) => (b[0] < a[0] ? b : a)) : null
  const company = info?.company ?? cite.company ?? cite.doc_name
  const subtitle = [info?.form ?? cite.form, info?.date ?? cite.date].filter(Boolean).join(' · ')

  return (
    <div className="flex h-full flex-col bg-surface">
      <div className="flex items-start justify-between gap-4 border-b border-line px-6 py-4">
        <div className="min-w-0">
          <h2 className="truncate text-[17px] leading-6 font-semibold tracking-tight text-ink">{company}</h2>
          {subtitle && <p className="text-meta text-muted">{subtitle}</p>}
        </div>
        <button type="button" onClick={onClose} aria-label="Close filing" title="Close (Esc)"
                className="-mr-2 rounded-lg p-1.5 text-muted hover:bg-sunken hover:text-ink">
          <Svg d="M6 6l12 12M18 6L6 18" className="h-5 w-5" />
        </button>
      </div>

      <div className="flex items-center gap-1.5 border-b border-line bg-surface px-6 py-2">
        <IconButton label="Previous page" onClick={() => goTo(page - 1)} disabled={page <= 0}>
          <Svg d="M15 6l-6 6 6 6" />
        </IconButton>
        <span className="w-28 text-center text-meta text-ink" title={nPages ? `of ${nPages}` : undefined}>
          Page {page + 1}
          {nPages ? <span className="text-muted"> of {nPages}</span> : null}
        </span>
        <IconButton label="Next page" onClick={() => goTo(page + 1)} disabled={nPages != null && page >= nPages - 1}>
          <Svg d="M9 6l6 6-6 6" />
        </IconButton>

        <div className="ml-auto flex items-center gap-1.5">
          <IconButton label="Zoom out" onClick={() => zoomBy(-1)} disabled={zoom === ZOOMS[0]}>
            <Svg d="M5 12h14" />
          </IconButton>
          <span className="w-12 text-center text-meta text-ink">{zoom}%</span>
          <IconButton label="Zoom in" onClick={() => zoomBy(1)} disabled={zoom === ZOOMS.at(-1)}>
            <Svg d="M12 5v14M5 12h14" />
          </IconButton>
          <span className="mx-1.5 h-5 w-px bg-line" aria-hidden="true" />
          <a href={pdfUrl(cite.doc_name, page)} target="_blank" rel="noopener noreferrer"
             aria-label="Open the PDF in a new tab" title="Open the PDF in a new tab"
             className="flex h-8 w-8 items-center justify-center rounded-lg text-ink hover:bg-sunken">
            <Svg d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" />
          </a>
        </div>
      </div>

      <div className="flex-1 overflow-auto bg-sunken px-10 py-6">
        {onCitedPage && passage && !passage.boxes.length && (
          <p className="mx-auto mb-3 max-w-xl rounded-full bg-surface px-4 py-1.5 text-center text-meta text-muted shadow-sm">
            {passage.error
              ? `Could not load the highlight: ${passage.error}`
              : `The exact passage could not be located on this page; the answer cites page ${cite.page + 1}.`}
          </p>
        )}
        <div className="relative mx-auto rounded-sm bg-white shadow-[0_1px_3px_rgba(18,22,28,0.08),0_12px_32px_-16px_rgba(18,22,28,0.25)]" style={{ width: `${zoom}%`, minWidth: 280 }}>
          <img
            key={`${page}-${zoom > 125}`}
            src={pageImageUrl(cite.doc_name, page, zoom > 125 ? 3 : 2)}
            alt={`${company}, page ${page + 1}`}
            onLoad={() => setLoaded(true)}
            className={`block w-full select-none transition-opacity ${loaded ? 'opacity-100' : 'opacity-0'}`}
            style={!loaded ? { aspectRatio: passage ? `${passage.width} / ${passage.height}` : '8.5 / 11' } : undefined}
            draggable={false}
          />
          {!loaded && (
            <div className="absolute inset-0 flex items-center justify-center text-meta text-muted">Loading page…</div>
          )}
          {loaded &&
            boxes.map(([x0, y0, x1, y1], i) => (
              <span
                key={i}
                className="pointer-events-none absolute rounded-[2px] bg-marker/70 mix-blend-multiply"
                style={{ left: pct(x0, passage.width), top: pct(y0, passage.height),
                         width: pct(x1 - x0, passage.width), height: pct(y1 - y0, passage.height) }}
              />
            ))}
          {loaded && anchor && (
            <span
              ref={markRef}
              className="absolute flex h-6 min-w-6 -translate-x-full -translate-y-1/2 items-center justify-center rounded-full bg-brand px-1.5 text-[12px] leading-none font-semibold text-white shadow-sm"
              style={{ left: `calc(${pct(anchor[0], passage.width)} - 8px)`,
                       top: pct((anchor[1] + anchor[3]) / 2, passage.height) }}
            >
              {cite.n}
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
