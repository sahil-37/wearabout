// Developer dashboard: serving health, drift, feedback, retraining triggers,
// training jobs (live), and the model registry with promote / rollback.
import { useCallback, useEffect, useRef, useState } from 'react'
import { admin, AuthError, clearToken, getToken, setToken } from './api'
import { BarChart, BarList, ChartCard, DataTable, LineChart } from './charts'
import { C } from './colors'

const STATUS = { good: '#0aac23', warning: '#fbb315', critical: '#dc3c3d' }
const fmtAgo = (ts) => {
  if (!ts) return '–'
  const s = Date.now() / 1000 - ts
  if (s < 60) return `${Math.round(s)}s ago`
  if (s < 3600) return `${Math.round(s / 60)}m ago`
  if (s < 86400) return `${(s / 3600).toFixed(1)}h ago`
  return `${(s / 86400).toFixed(1)}d ago`
}
const fmtDur = (a, b) => (a && b ? `${Math.round(b - a)}s` : '–')
const pct = (v) => (v == null ? '–' : `${(v * 100).toFixed(1)}%`)
const num = (v, d = 3) => (v == null ? '–' : Number(v).toFixed(d))

// Poll an endpoint every `ms`; `key` restarts polling when the query changes.
function usePoll(fn, ms, key = '') {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const fnRef = useRef(fn)
  useEffect(() => { fnRef.current = fn })
  const load = useCallback(() => fnRef.current().then((d) => { setData(d); setError(null) }).catch(setError), [])
  useEffect(() => {
    load()
    const id = setInterval(load, ms)
    return () => clearInterval(id)
  }, [load, ms, key])
  return [data, error, load]
}

export default function AdminApp() {
  const [token, setTok] = useState(getToken())
  if (!token) return <Login onLogin={(t) => { setToken(t); setTok(t) }} />
  return <Dashboard onLogout={() => { clearToken(); setTok('') }} />
}

function Login({ onLogin }) {
  const [value, setValue] = useState('')
  return (
    <div className="min-h-screen bg-[#0a0a0a] flex items-center justify-center px-6">
      <form onSubmit={(e) => { e.preventDefault(); if (value) onLogin(value) }}
        className="w-full max-w-sm flex flex-col gap-4 rounded-2xl border border-white/10 bg-[#121212] p-6">
        <Brand />
        <p className="text-sm text-white/40">Enter the admin token (<code className="text-white/60">ADMIN_TOKEN</code> in your .env).</p>
        <input type="password" autoFocus value={value} onChange={(e) => setValue(e.target.value)}
          className="rounded-xl bg-black border border-white/10 px-3 py-2 text-sm text-white outline-none focus:border-white/30" placeholder="Admin token" />
        <button className="px-5 py-2 bg-white hover:bg-white/90 text-black text-sm font-semibold rounded-xl">Open dashboard</button>
      </form>
    </div>
  )
}

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="w-6 h-6 rounded-md bg-white flex items-center justify-center text-black text-xs font-bold">W</div>
      <span className="text-sm font-semibold text-white/90 tracking-tight">Wearabout</span>
      <span className="text-xs text-white/30 border border-white/10 rounded-full px-2 py-0.5">Developer</span>
    </div>
  )
}

function Dashboard({ onLogout }) {
  const [hours, setHours] = useState(24)
  const [overview, ovErr, reloadOverview] = usePoll(() => admin('/overview'), 5000)
  const [triggers, , reloadTriggers] = usePoll(() => admin('/triggers'), 5000)
  const [jobs, , reloadJobs] = usePoll(() => admin('/jobs?limit=25'), 3000)
  const [models, , reloadModels] = usePoll(() => admin('/models'), 10000)
  const [serving] = usePoll(() => admin(`/serving?hours=${hours}`), 10000, String(hours))
  const [feedback] = usePoll(() => admin('/feedback'), 10000)
  const [events] = usePoll(() => admin('/events?limit=25'), 10000)
  const [toast, setToast] = useState(null)

  useEffect(() => { if (ovErr instanceof AuthError) onLogout() }, [ovErr, onLogout])

  async function act(label, fn) {
    try {
      await fn()
      setToast({ ok: true, text: label })
    } catch (e) {
      setToast({ ok: false, text: e.message })
    }
    reloadOverview(); reloadJobs(); reloadModels(); reloadTriggers()
    setTimeout(() => setToast(null), 4000)
  }

  const s = overview?.serving
  return (
    <div className="min-h-screen bg-[#0a0a0a] text-white">
      <header className="border-b border-white/5 sticky top-0 z-20 bg-[#0a0a0a]/90 backdrop-blur-xl">
        <div className="max-w-7xl mx-auto px-6 h-14 flex items-center justify-between gap-4">
          <Brand />
          <nav className="flex items-center gap-4 text-xs text-white/40">
            {overview && <>
              <a className="hover:text-white/80" href={overview.links.mlflow} target="_blank" rel="noreferrer">MLflow ↗</a>
              <a className="hover:text-white/80" href={overview.links.prometheus} target="_blank" rel="noreferrer">Prometheus ↗</a>
              <a className="hover:text-white/80" href="/metrics" target="_blank" rel="noreferrer">/metrics</a>
              <a className="hover:text-white/80" href="/docs" target="_blank" rel="noreferrer">API docs</a>
            </>}
            <a className="hover:text-white/80" href="/">User app</a>
            <button className="hover:text-white/80" onClick={onLogout}>Sign out</button>
          </nav>
        </div>
      </header>

      {toast && (
        <div className={`fixed bottom-6 right-6 z-30 rounded-xl px-4 py-3 text-sm border ${toast.ok ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300' : 'bg-red-500/10 border-red-500/30 text-red-300'}`}>
          {toast.text}
        </div>
      )}

      <main className="max-w-7xl mx-auto px-6 py-8 flex flex-col gap-10">
        {/* KPIs */}
        <section className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
          <Tile label="Serving model" value={s?.version ? `v${s.version}` : '–'}
            sub={s ? `${s.kind ?? ''} · from ${s.parent ?? '–'} · loaded ${fmtAgo(s.loaded_at)}` : ''}
            status={s?.error ? 'critical' : s?.version ? 'good' : 'warning'} statusText={s?.error || (s?.version ? 'healthy' : 'loading')} />
          <Tile label="Requests (24h)" value={overview?.last_24h.requests ?? '–'}
            sub={overview ? `${overview.last_24h.ok} ok` : ''} />
          <Tile label={`p95 latency (${hours}h)`} value={serving?.totals.p95_ms != null ? `${Math.round(serving.totals.p95_ms)} ms` : '–'}
            sub={serving?.totals.p50_ms != null ? `p50 ${Math.round(serving.totals.p50_ms)} ms` : ''} />
          <Tile label={`Mean top-1 similarity (${hours}h)`} value={num(serving?.totals.mean_top1)} sub="cosine, best match per query" />
          <Tile label="Feedback" value={overview?.feedback.total ?? '–'}
            sub={overview?.feedback.total ? `${pct(overview.feedback.up / overview.feedback.total)} thumbs up` : 'no ratings yet'} />
          <Tile label="Worker" value={overview?.worker.alive ? 'Online' : 'Offline'}
            sub={`heartbeat ${fmtAgo(overview?.worker.last_seen)}`}
            status={overview?.worker.alive ? 'good' : 'critical'} statusText={overview?.worker.alive ? 'polling triggers' : 'not running'} />
        </section>

        {/* Retraining */}
        <Section title="Retraining" subtitle={triggers?.blocked ? `Automatic triggers paused: ${triggers.blocked}` : 'Automatic triggers armed; the worker checks them every poll'}
          right={<div className="flex gap-2">
            <Btn onClick={() => act('Training job queued', () => admin('/jobs', { method: 'POST', body: { kind: 'train' } }))}>Retrain now</Btn>
            <Btn subtle onClick={() => act('Reindex job queued', () => admin('/jobs', { method: 'POST', body: { kind: 'reindex' } }))}>Reindex catalog</Btn>
          </div>}>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
            {triggers && Object.entries(triggers.triggers).map(([name, t]) => <TriggerCard key={name} name={name} t={t} />)}
          </div>
          {overview?.active_job && <ActiveJob id={overview.active_job.id} onCancel={(id) => act('Cancel requested', () => admin(`/jobs/${id}/cancel`, { method: 'POST' }))} />}
        </Section>

        {/* Jobs */}
        <Section title="Training jobs" subtitle="Every run is logged to MLflow; click a row for its log and gate decision">
          <JobsTable jobs={jobs ?? []} />
        </Section>

        {/* Registry */}
        <Section title="Model registry" subtitle={`MLflow model “wearabout-encoder”; aliases: champion (served), challenger (latest candidate), previous (rollback target)`}
          right={<Btn subtle onClick={() => act('Rolled back', () => admin('/rollback', { method: 'POST' }))}>Roll back to previous</Btn>}>
          <ModelsSection models={models} onPromote={(v) => act(`v${v} promoted`, () => admin(`/models/${v}/promote`, { method: 'POST' }))} />
        </Section>

        {/* Serving */}
        <Section title="Serving" subtitle="Live traffic from the request log"
          right={<Segmented value={hours} onChange={setHours} options={[[1, '1h'], [24, '24h'], [168, '7d']]} />}>
          <ServingSection serving={serving} hours={hours} />
        </Section>

        {/* Drift + feedback */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-10">
          <Section title="Drift" subtitle="First vs latest window of requests served by the champion">
            <DriftSection drift={triggers?.drift} threshold={triggers?.triggers.drift.threshold} />
          </Section>
          <Section title="Feedback" subtitle="Thumbs up / down from the user app, the retraining signal">
            <FeedbackSection feedback={feedback} />
          </Section>
        </div>

        <Section title="Events" subtitle="Promotions, rollbacks, reloads and trigger firings">
          <div className="rounded-2xl border border-white/5 bg-[#121212] divide-y divide-white/5">
            {(events ?? []).map((e) => (
              <div key={e.id} className="px-4 py-2 flex items-center gap-4 text-xs">
                <span className="w-20 text-white/30">{fmtAgo(e.ts)}</span>
                <span className="w-16 font-medium text-white/70">{e.kind}</span>
                <span className="text-white/40 truncate">{describeEvent(e)}</span>
              </div>
            ))}
          </div>
        </Section>
      </main>
    </div>
  )
}

function describeEvent(e) {
  const d = e.detail || {}
  if (e.kind === 'promote') return `v${d.version} → champion${d.previous ? ` (was v${d.previous})` : ''} by ${d.by}`
  if (e.kind === 'rollback') return `champion back to v${d.version} (v${d.demoted} demoted)`
  if (e.kind === 'reload') return `API now serving v${d.version}${d.previous ? ` (was v${d.previous})` : ''}`
  if (e.kind === 'trigger') return `job ${d.job_id} (${d.kind}) ← ${d.trigger}: ${d.reason}`
  return JSON.stringify(d)
}

/* ---------- building blocks ---------- */
function Section({ title, subtitle, right, children }) {
  return (
    <section className="flex flex-col gap-4 min-w-0">
      <div className="flex items-end justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-white/90">{title}</h2>
          {subtitle && <p className="text-xs text-white/35 mt-1">{subtitle}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  )
}

function Tile({ label, value, sub, status, statusText }) {
  return (
    <div className="rounded-2xl border border-white/5 bg-[#121212] p-4 flex flex-col gap-1 min-w-0">
      <span className="text-xs text-white/35">{label}</span>
      <span className="text-2xl font-semibold tabular-nums text-white">{value}</span>
      {status && (
        <span className="flex items-center gap-1.5 text-xs text-white/60 truncate" title={statusText}>
          <StatusIcon status={status} /> {statusText}
        </span>
      )}
      {sub && <span className="text-xs text-white/30 truncate" title={sub}>{sub}</span>}
    </div>
  )
}

function StatusIcon({ status }) {
  const color = STATUS[status]
  const glyph = status === 'good' ? '✓' : status === 'warning' ? '!' : '×'
  return <span className="w-3.5 h-3.5 rounded-full inline-flex items-center justify-center text-[9px] font-bold text-black shrink-0" style={{ background: color }}>{glyph}</span>
}

function Btn({ children, onClick, subtle }) {
  return (
    <button onClick={onClick} className={subtle
      ? 'px-3 py-1.5 text-xs text-white/50 hover:text-white/80 bg-white/5 hover:bg-white/10 rounded-lg border border-white/5'
      : 'px-3 py-1.5 text-xs font-semibold text-black bg-white hover:bg-white/90 rounded-lg'}>
      {children}
    </button>
  )
}

function Segmented({ value, onChange, options }) {
  return (
    <div className="flex rounded-lg border border-white/10 overflow-hidden text-xs">
      {options.map(([v, l]) => (
        <button key={v} onClick={() => onChange(v)} className={`px-3 py-1 ${value === v ? 'bg-white text-black' : 'text-white/40 hover:text-white/70'}`}>{l}</button>
      ))}
    </div>
  )
}

const TRIGGER_TEXT = {
  feedback: ['Feedback volume', (t) => `${t.value} / ${t.threshold} ratings`],
  drift: ['Data drift (PSI)', (t) => (t.value == null ? 'collecting' : `${num(t.value)} / ${t.threshold}`)],
  schedule: ['Schedule', (t) => (t.value == null ? '–' : `${t.value} h / ${t.threshold} h`)],
  catalog: ['Catalog change', (t) => (t.fired ? 'changed → reindex' : 'in sync')],
}

function TriggerCard({ name, t }) {
  const [label, fmt] = TRIGGER_TEXT[name]
  const frac = name === 'catalog' ? (t.fired ? 1 : 0) : t.value == null ? 0 : Math.min(1, t.value / t.threshold)
  return (
    <div className="rounded-2xl border border-white/5 bg-[#121212] p-4 flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <span className="text-xs text-white/50">{label}</span>
        <span className="flex items-center gap-1.5 text-xs text-white/60">
          <StatusIcon status={t.fired ? 'warning' : 'good'} />{t.fired ? 'fired' : 'armed'}
        </span>
      </div>
      <span className="text-lg font-semibold tabular-nums">{fmt(t)}</span>
      <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
        <div className="h-full rounded-full transition-all" style={{ width: `${frac * 100}%`, background: t.fired ? STATUS.warning : C.blue }} />
      </div>
      <span className="text-xs text-white/30 truncate" title={t.detail}>{t.detail}</span>
    </div>
  )
}

function ActiveJob({ id, onCancel }) {
  const [job] = usePoll(() => admin(`/jobs/${id}`), 2000, String(id))
  if (!job) return null
  const lines = (job.log || '').trim().split('\n').slice(-8)
  return (
    <div className="rounded-2xl border border-white/10 bg-[#121212] p-4 flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium">Job {job.id} · {job.kind} <span className="text-white/40">({job.trigger})</span> · {job.status}</span>
        <div className="flex items-center gap-3">
          <span className="text-xs text-white/40 tabular-nums">{Math.round((job.progress || 0) * 100)}%</span>
          <Btn subtle onClick={() => onCancel(job.id)}>Cancel</Btn>
        </div>
      </div>
      <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
        <div className="h-full rounded-full bg-emerald-400 transition-all" style={{ width: `${(job.progress || 0) * 100}%` }} />
      </div>
      <pre className="text-[11px] leading-5 text-white/50 bg-black/40 rounded-lg p-3 overflow-x-auto">{lines.join('\n')}</pre>
    </div>
  )
}

const STATUS_STYLE = {
  succeeded: 'text-emerald-400', failed: 'text-red-400', running: 'text-sky-400', queued: 'text-white/50',
  cancelled: 'text-white/30', cancelling: 'text-amber-400',
}

function JobsTable({ jobs }) {
  const [open, setOpen] = useState(null)
  return (
    <div className="rounded-2xl border border-white/5 bg-[#121212] overflow-hidden">
      <table className="w-full text-xs">
        <thead className="text-white/30 bg-white/[0.02]">
          <tr>{['Job', 'Kind', 'Trigger', 'Status', 'Started', 'Duration', 'mAP@10 (cand / champ)', 'Feedback acc', 'Version', 'Decision'].map((h) => (
            <th key={h} className="text-left font-medium px-3 py-2">{h}</th>))}</tr>
        </thead>
        <tbody className="tabular-nums">
          {jobs.map((j) => (
            <JobRow key={j.id} j={j} open={open === j.id} onToggle={() => setOpen(open === j.id ? null : j.id)} />
          ))}
          {!jobs.length && <tr><td colSpan={10} className="px-3 py-6 text-center text-white/25">No jobs yet</td></tr>}
        </tbody>
      </table>
    </div>
  )
}

function JobRow({ j, open, onToggle }) {
  const [detail, setDetail] = useState(null)
  useEffect(() => { if (open) admin(`/jobs/${j.id}`).then(setDetail).catch(() => {}) }, [open, j.id, j.status])
  const m = j.metrics || {}, cm = j.champion_metrics || {}
  return (
    <>
      <tr onClick={onToggle} className="border-t border-white/5 hover:bg-white/[0.03] cursor-pointer text-white/70">
        <td className="px-3 py-2">#{j.id}</td>
        <td className="px-3 py-2">{j.kind}</td>
        <td className="px-3 py-2">{j.trigger}</td>
        <td className={`px-3 py-2 font-medium ${STATUS_STYLE[j.status] || ''}`}>{j.status}{j.status === 'running' ? ` ${Math.round(j.progress * 100)}%` : ''}</td>
        <td className="px-3 py-2 text-white/40">{fmtAgo(j.started || j.created)}</td>
        <td className="px-3 py-2">{fmtDur(j.started, j.finished)}</td>
        <td className="px-3 py-2">{num(m.map_at_10)} / {num(cm.map_at_10)}</td>
        <td className="px-3 py-2">{m.feedback_pair_acc != null ? `${num(m.feedback_pair_acc, 2)} / ${num(cm.feedback_pair_acc, 2)}` : '–'}</td>
        <td className="px-3 py-2">{j.version ? `v${j.version}` : '–'}</td>
        <td className="px-3 py-2 text-white/50 max-w-[220px] truncate" title={j.decision}>{j.decision || j.stage}</td>
      </tr>
      {open && (
        <tr className="border-t border-white/5 bg-black/30">
          <td colSpan={10} className="px-3 py-3">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="flex flex-col gap-2">
                <span className="text-white/40">Reason</span>
                <span className="text-white/70">{j.reason}</span>
                {j.gate && <>
                  <span className="text-white/40 mt-2">Promotion gate</span>
                  {j.gate.checks.map((c) => (
                    <span key={c.name} className="flex items-start gap-2 text-white/70">
                      <StatusIcon status={c.passed ? 'good' : 'critical'} /> <span><strong className="font-medium">{c.name}</strong> · {c.detail}</span>
                    </span>
                  ))}
                </>}
              </div>
              <pre className="lg:col-span-2 text-[11px] leading-5 text-white/50 bg-black/40 rounded-lg p-3 max-h-64 overflow-auto whitespace-pre-wrap">{detail?.log || '…'}</pre>
            </div>
          </td>
        </tr>
      )}
    </>
  )
}

function ModelsSection({ models, onPromote }) {
  const versions = models?.versions ?? []
  const chron = [...versions].reverse()
  const champIdx = chron.findIndex((v) => v.aliases.includes('champion'))
  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
      <div className="lg:col-span-2 rounded-2xl border border-white/5 bg-[#121212] overflow-auto">
        <table className="w-full text-xs">
          <thead className="text-white/30 bg-white/[0.02]">
            <tr>{['Version', 'Aliases', 'Kind', 'Trigger', 'mAP@10', 'Recall@10', 'Feedback acc', 'Gate', 'Created', ''].map((h) => (
              <th key={h} className="text-left font-medium px-3 py-2">{h}</th>))}</tr>
          </thead>
          <tbody className="tabular-nums text-white/70">
            {versions.map((v) => (
              <tr key={v.version} className="border-t border-white/5">
                <td className="px-3 py-2 font-medium">v{v.version}</td>
                <td className="px-3 py-2 flex gap-1 flex-wrap">{v.aliases.map((a) => (
                  <span key={a} className={`px-1.5 py-0.5 rounded-md border text-[10px] ${a === 'champion' ? 'border-emerald-400/40 text-emerald-300' : 'border-white/10 text-white/50'}`}>{a}</span>
                ))}</td>
                <td className="px-3 py-2">{v.tags.kind}</td>
                <td className="px-3 py-2">{v.tags.trigger}</td>
                <td className="px-3 py-2">{num(v.metrics.map_at_10)}</td>
                <td className="px-3 py-2">{num(v.metrics.recall_at_10)}</td>
                <td className="px-3 py-2">{num(v.metrics.feedback_pair_acc, 2)}</td>
                <td className="px-3 py-2"><span className="flex items-center gap-1.5"><StatusIcon status={v.tags.gate === 'passed' ? 'good' : 'critical'} />{v.tags.gate}</span></td>
                <td className="px-3 py-2 text-white/40">{fmtAgo(v.created)}</td>
                <td className="px-3 py-2 text-right">{v.tags.artifacts === 'pruned' ? (
                  <span className="text-white/25" title="Model files removed by the retention policy (KEEP_MODEL_VERSIONS); metrics stay in MLflow">files pruned</span>
                ) : !v.aliases.includes('champion') && (
                  <button onClick={() => onPromote(v.version)} className="text-white/40 hover:text-white">Promote</button>
                )}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ChartCard title="Offline quality by version" subtitle="mAP@10 on the public test split; champion at full strength"
        table={{ columns: ['Version', 'mAP@10', 'Recall@10'], rows: chron.map((v) => [`v${v.version}`, num(v.metrics.map_at_10), num(v.metrics.recall_at_10)]) }}>
        <BarChart labels={chron.map((v) => `v${v.version}`)} series={[{ label: 'mAP@10', color: C.blue, values: chron.map((v) => v.metrics.map_at_10 ?? 0) }]}
          yFormat={(v) => v.toFixed(2)} highlight={champIdx >= 0 ? champIdx : null} />
      </ChartCard>
    </div>
  )
}

function ServingSection({ serving, hours }) {
  if (!serving) return null
  const span = hours * 3600
  const stageOrder = ['decode', 'detect', 'embed', 'search', 'store']
  const stages = stageOrder.filter((k) => serving.stages[k])
  const series = serving.series
  const timeTable = (cols, keys) => ({ columns: ['Time', ...cols], rows: series.map((d) => [new Date(d.t * 1000).toLocaleString(), ...keys.map((k) => d[k])]) })
  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
      <ChartCard title="Requests" subtitle={`${serving.totals.requests} in window · ${serving.totals.errors} errors · ${Math.round(serving.bucket_seconds / 60)}-min buckets`}
        table={timeTable(['Requests', 'Errors'], ['requests', 'errors'])}>
        <BarChart labels={series.map((d) => new Date(d.t * 1000).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }))}
          series={[{ label: 'requests', color: C.blue, values: series.map((d) => d.requests) }]} />
      </ChartCard>
      <ChartCard title="Latency" subtitle="End to end, successful requests"
        legend={[{ label: 'p50', color: C.blue }, { label: 'p95', color: C.orange }]}
        table={timeTable(['p50 ms', 'p95 ms'], ['p50_ms', 'p95_ms'])}>
        <LineChart data={series} span={span} yFormat={(v) => `${Math.round(v)}ms`}
          series={[{ key: 'p50_ms', label: 'p50', color: C.blue }, { key: 'p95_ms', label: 'p95', color: C.orange }]} />
      </ChartCard>
      <ChartCard title="Top-1 similarity" subtitle="Mean cosine similarity of the best match; a sustained drop means queries the model hasn't seen"
        table={timeTable(['Mean top-1'], ['top1'])}>
        <LineChart data={series} span={span} yMax={1} yFormat={(v) => v.toFixed(2)} series={[{ key: 'top1', label: 'top-1', color: C.blue }]} />
      </ChartCard>
      <div className="grid grid-cols-1 gap-3">
        <ChartCard title="Latency by pipeline stage" subtitle="p50 bar, p95 value"
          table={{ columns: ['Stage', 'p50 ms', 'p95 ms'], rows: stages.map((k) => [k, serving.stages[k].p50, serving.stages[k].p95]) }}>
          <BarList rows={stages.map((k) => ({ label: k, value: serving.stages[k].p50 }))}
            format={(v) => `${v} ms`} />
          <p className="text-[11px] text-white/30">p95: {stages.map((k) => `${k} ${serving.stages[k].p95} ms`).join(' · ')}</p>
        </ChartCard>
        <ChartCard title="Garments searched by category" table={{ columns: ['Category', 'Queries'], rows: Object.entries(serving.categories) }}>
          <BarList rows={Object.entries(serving.categories).map(([label, value]) => ({ label, value }))} />
        </ChartCard>
      </div>
    </div>
  )
}

function DriftSection({ drift, threshold }) {
  if (!drift) return null
  if (!drift.ready) {
    return (
      <div className="rounded-2xl border border-white/5 bg-[#121212] p-6 text-sm text-white/40">
        Collecting a baseline: {drift.n} of {drift.needed} requests served by the current champion.
      </div>
    )
  }
  const bins = drift.similarity_bins.slice(0, -1).map((b, i) => `${b.toFixed(1)}–${drift.similarity_bins[i + 1].toFixed(1)}`)
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3">
        <Tile label="PSI · top-1 similarity" value={num(drift.psi_similarity)} status={drift.psi_similarity >= threshold ? 'warning' : 'good'}
          statusText={drift.psi_similarity >= threshold ? `above ${threshold}` : `below ${threshold}`}
          sub={`mean ${num(drift.mean_top1_reference)} → ${num(drift.mean_top1_current)}`} />
        <Tile label="PSI · category mix" value={num(drift.psi_category)} status={drift.psi_category >= threshold ? 'warning' : 'good'}
          statusText={drift.psi_category >= threshold ? `above ${threshold}` : `below ${threshold}`} />
      </div>
      <ChartCard title="Top-1 similarity distribution" legend={[{ label: 'reference', color: C.blue }, { label: 'latest', color: C.orange }]}
        table={{ columns: ['Bin', 'Reference', 'Latest'], rows: bins.map((b, i) => [b, drift.similarity_reference[i], drift.similarity_current[i]]) }}>
        <BarChart labels={bins} series={[
          { label: 'reference', color: C.blue, values: drift.similarity_reference },
          { label: 'latest', color: C.orange, values: drift.similarity_current },
        ]} />
      </ChartCard>
    </div>
  )
}

function FeedbackSection({ feedback }) {
  if (!feedback) return null
  const rows = feedback.by_category.map((r) => ({ label: r.category, value: r.up / Math.max(1, r.up + r.down), n: r.up + r.down }))
  return (
    <div className="flex flex-col gap-3">
      <ChartCard title="Thumbs-up rate by category" subtitle="Share of rated results the shopper liked"
        table={{ columns: ['Category', 'Up', 'Down'], rows: feedback.by_category.map((r) => [r.category, r.up, r.down]) }}>
        {rows.length ? <BarList rows={rows} format={pct} /> : <p className="text-xs text-white/25">No ratings yet</p>}
      </ChartCard>
      <ChartCard title="Thumbs-up rate by model version" subtitle="Did retraining make users happier?">
        <DataTable columns={['Version', 'Up', 'Down', 'Up rate']}
          rows={feedback.by_version.map((r) => [`v${r.model_version}`, r.up, r.down, pct(r.up / Math.max(1, r.up + r.down))])} />
      </ChartCard>
    </div>
  )
}
