// Research activity state, built from the backend's progress events (POST /ask/stream):
//   {stages: ['scope', ...], byStage: {scope: {status, message, details, filings}}, startedAt, finishedAt}

export function newActivity() {
  return { stages: ['scope', 'search', 'compose', 'answer'], byStage: {}, startedAt: Date.now() }
}

export function applyEvent(activity, event) {
  if (event.event === 'plan') return { ...activity, stages: event.stages }
  if (event.event !== 'stage') return activity
  const stages = activity.stages.includes(event.stage) ? activity.stages : [...activity.stages, event.stage]
  const k = stages.indexOf(event.stage)
  const byStage = { ...activity.byStage }
  const prev = byStage[event.stage] ?? { details: [] }
  const details = event.detail && !prev.details.includes(event.detail) ? [...prev.details, event.detail] : prev.details
  byStage[event.stage] = {
    ...prev,
    status: event.status,
    message: event.message ?? prev.message,
    details,
    filings: event.data?.filings ?? prev.filings,
  }
  // A stage starting means the ones before it are finished; ones after it (an agent retry) start over.
  stages.forEach((s, j) => {
    if (!byStage[s]) return
    if (j < k && byStage[s].status !== 'done') byStage[s] = { ...byStage[s], status: 'done' }
    if (j > k && event.status === 'active') byStage[s] = { ...byStage[s], status: 'pending' }
  })
  return { ...activity, stages, byStage }
}

export function finishActivity(activity, answerText) {
  const byStage = Object.fromEntries(
    activity.stages.map((s) => [s, { details: [], ...activity.byStage[s], status: 'done' }]),
  )
  byStage.answer = { ...byStage.answer, message: answerText }
  return { ...activity, byStage, finishedAt: Date.now() }
}

