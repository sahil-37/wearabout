// Small dependency-free SVG charts for the developer dashboard.
// Colours: dark-mode categorical slots 1-2 (blue, orange); text stays in text inks.
import { useMemo, useRef, useState } from 'react'
import { C } from './colors'

const H = 180
const PAD = { l: 44, r: 56, t: 12, b: 24 }

function useWidth() {
  const ref = useRef(null)
  const [w, setW] = useState(560)
  const cb = useMemo(() => (el) => {
    if (!el) return
    ref.current = el
    const ro = new ResizeObserver(([e]) => setW(Math.max(240, e.contentRect.width)))
    ro.observe(el)
  }, [])
  return [cb, w]
}

const fmtTime = (t, span) => {
  const d = new Date(t * 1000)
  return span > 2 * 86400
    ? d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
    : d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
}

function niceMax(v) {
  if (!v || v <= 0) return 1
  const p = 10 ** Math.floor(Math.log10(v))
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= v)
}

export function ChartCard({ title, subtitle, legend, table, children, right }) {
  const [showTable, setShowTable] = useState(false)
  return (
    <div className="rounded-2xl border border-white/5 bg-[#121212] p-4 flex flex-col gap-3 min-w-0">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-white/80">{title}</h3>
          {subtitle && <p className="text-xs text-white/30 mt-0.5">{subtitle}</p>}
        </div>
        <div className="flex items-center gap-3 shrink-0">
          {legend && (
            <div className="flex items-center gap-3 text-xs text-white/50">
              {legend.map((l) => (
                <span key={l.label} className="flex items-center gap-1.5">
                  <span className="w-3 h-0.5 rounded-full" style={{ background: l.color }} />
                  {l.label}
                </span>
              ))}
            </div>
          )}
          {right}
          {table && (
            <button onClick={() => setShowTable((s) => !s)} className="text-xs text-white/30 hover:text-white/70">
              {showTable ? 'Chart' : 'Table'}
            </button>
          )}
        </div>
      </div>
      {showTable && table ? <DataTable {...table} /> : children}
    </div>
  )
}

export function DataTable({ columns, rows }) {
  return (
    <div className="max-h-56 overflow-auto">
      <table className="w-full text-xs">
        <thead className="text-white/30 sticky top-0 bg-[#121212]">
          <tr>{columns.map((c) => <th key={c} className="text-left font-medium py-1 pr-3">{c}</th>)}</tr>
        </thead>
        <tbody className="text-white/70 tabular-nums">
          {rows.map((r, i) => (
            <tr key={i} className="border-t border-white/5">{r.map((v, j) => <td key={j} className="py-1 pr-3">{v ?? '–'}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Tooltip({ x, y, w, children }) {
  const left = Math.min(Math.max(x + 12, 0), w - 150)
  return (
    <div className="absolute pointer-events-none z-10 rounded-lg border border-white/10 bg-black/90 px-2.5 py-1.5 text-xs shadow-xl"
      style={{ left, top: Math.max(0, y - 10) }}>
      {children}
    </div>
  )
}

// Time-series lines with a crosshair that lists every series at the hovered X.
export function LineChart({ data, series, yFormat = (v) => v, yMax, span = 86400 }) {
  const [ref, w] = useWidth()
  const [hover, setHover] = useState(null)
  const pts = data.filter((d) => series.some((s) => d[s.key] != null))
  const xs = pts.map((d) => d.t)
  const x0 = Math.min(...xs), x1 = Math.max(...xs)
  const top = yMax ?? niceMax(Math.max(...pts.flatMap((d) => series.map((s) => d[s.key] ?? 0))))
  const sx = (t) => PAD.l + (x1 === x0 ? (w - PAD.l - PAD.r) / 2 : ((t - x0) / (x1 - x0)) * (w - PAD.l - PAD.r))
  const sy = (v) => PAD.t + (1 - v / top) * (H - PAD.t - PAD.b)

  if (!pts.length) return <Empty ref={ref} />

  function onMove(e) {
    const r = e.currentTarget.getBoundingClientRect()
    const mx = e.clientX - r.left
    let best = 0
    pts.forEach((d, i) => { if (Math.abs(sx(d.t) - mx) < Math.abs(sx(pts[best].t) - mx)) best = i })
    setHover(best)
  }
  const last = pts[pts.length - 1]
  return (
    <div ref={ref} className="relative">
      <svg width={w} height={H} onPointerMove={onMove} onPointerLeave={() => setHover(null)} className="block">
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={PAD.l} x2={w - PAD.r} y1={sy(top * f)} y2={sy(top * f)} stroke={C.grid} />
            <text x={PAD.l - 6} y={sy(top * f) + 3} textAnchor="end" fontSize="10" fill={C.axis}>{yFormat(top * f)}</text>
          </g>
        ))}
        {(pts.length > 1 ? [pts[0], last] : [pts[0]]).map((d, i) => (
          <text key={i} x={sx(d.t)} y={H - 6} fontSize="10" fill={C.axis} textAnchor={pts.length === 1 ? 'middle' : i ? 'end' : 'start'}>{fmtTime(d.t, span)}</text>
        ))}
        {series.map((s, si) => {
          const seg = pts.filter((d) => d[s.key] != null)
          const ends = series.map((o) => (last[o.key] != null ? sy(last[o.key]) : null))
          let ly = ends[si]
          if (si > 0 && ends[si - 1] != null && ly != null && Math.abs(ly - ends[si - 1]) < 11) ly = ends[si - 1] + (ly >= ends[si - 1] ? 11 : -11)
          return (
            <g key={s.key}>
              <path d={seg.map((d, i) => `${i ? 'L' : 'M'}${sx(d.t)},${sy(d[s.key])}`).join('')}
                fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
              {seg.length < 3 && seg.map((d) => <circle key={d.t} cx={sx(d.t)} cy={sy(d[s.key])} r="4" fill={s.color} stroke="#121212" strokeWidth="2" />)}
              {series.length > 1 && last[s.key] != null && (
                <text x={sx(last.t) + 8} y={ly + 3} fontSize="10" fill="rgba(255,255,255,0.6)">{s.label}</text>
              )}
            </g>
          )
        })}
        {hover != null && (
          <g>
            <line x1={sx(pts[hover].t)} x2={sx(pts[hover].t)} y1={PAD.t} y2={H - PAD.b} stroke="rgba(255,255,255,0.25)" />
            {series.map((s) => pts[hover][s.key] != null && (
              <circle key={s.key} cx={sx(pts[hover].t)} cy={sy(pts[hover][s.key])} r="4" fill={s.color} stroke="#121212" strokeWidth="2" />
            ))}
          </g>
        )}
      </svg>
      {hover != null && (
        <Tooltip x={sx(pts[hover].t)} y={PAD.t} w={w}>
          <div className="text-white/40 mb-1">{fmtTime(pts[hover].t, 0)}</div>
          {series.map((s) => (
            <div key={s.key} className="flex items-center gap-2">
              <span className="w-3 h-0.5 rounded-full" style={{ background: s.color }} />
              <strong className="text-white tabular-nums">{pts[hover][s.key] != null ? yFormat(pts[hover][s.key]) : '–'}</strong>
              <span className="text-white/40">{s.label}</span>
            </div>
          ))}
        </Tooltip>
      )}
    </div>
  )
}

// Vertical bars; one or two series (grouped). Each bar is its own hover target.
export function BarChart({ labels, series, yFormat = (v) => v, height = H, highlight }) {
  const [ref, w] = useWidth()
  const [hover, setHover] = useState(null)
  const top = niceMax(Math.max(0, ...series.flatMap((s) => s.values)))
  const n = labels.length
  if (!n) return <Empty ref={ref} />
  const pad = { ...PAD, r: 12 }
  const band = (w - pad.l - pad.r) / n
  const gap = 2
  const bw = Math.min(40, Math.max(2, (band * 0.8 - gap * (series.length - 1)) / series.length))
  const sy = (v) => pad.t + (1 - v / top) * (height - pad.t - pad.b)
  const every = Math.ceil(n / Math.max(1, Math.floor((w - pad.l) / 56)))
  return (
    <div ref={ref} className="relative">
      <svg width={w} height={height} className="block" onPointerLeave={() => setHover(null)}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={pad.l} x2={w - pad.r} y1={sy(top * f)} y2={sy(top * f)} stroke={C.grid} />
            <text x={pad.l - 6} y={sy(top * f) + 3} textAnchor="end" fontSize="10" fill={C.axis}>{yFormat(top * f)}</text>
          </g>
        ))}
        {labels.map((lab, i) => {
          const x = pad.l + i * band + (band - (bw * series.length + gap * (series.length - 1))) / 2
          return (
            <g key={i} onPointerEnter={() => setHover(i)}>
              <rect x={pad.l + i * band} y={pad.t} width={band} height={height - pad.t - pad.b} fill="transparent" />
              {series.map((s, j) => {
                const v = s.values[i] ?? 0
                const y = sy(v), h = Math.max(0, height - pad.b - y)
                const r = Math.min(4, bw / 2, h)
                const bx = x + j * (bw + gap)
                return (
                  <path key={j} fill={s.color} opacity={highlight != null && highlight !== i ? 0.45 : hover === i || hover == null ? 1 : 0.7}
                    d={h <= 0 ? '' : `M${bx},${height - pad.b} V${y + r} Q${bx},${y} ${bx + r},${y} H${bx + bw - r} Q${bx + bw},${y} ${bx + bw},${y + r} V${height - pad.b} Z`} />
                )
              })}
              {i % every === 0 && (
                <text x={pad.l + i * band + band / 2} y={height - 8} fontSize="10" fill={C.axis} textAnchor="middle">{lab}</text>
              )}
            </g>
          )
        })}
      </svg>
      {hover != null && (
        <Tooltip x={pad.l + hover * band + band / 2} y={pad.t} w={w}>
          <div className="text-white/40 mb-1">{labels[hover]}</div>
          {series.map((s) => (
            <div key={s.label} className="flex items-center gap-2">
              <span className="w-3 h-0.5 rounded-full" style={{ background: s.color }} />
              <strong className="text-white tabular-nums">{yFormat(s.values[hover] ?? 0)}</strong>
              <span className="text-white/40">{s.label}</span>
            </div>
          ))}
        </Tooltip>
      )}
    </div>
  )
}

// Horizontal single-series bars with the value written at the end of each bar.
export function BarList({ rows, format = (v) => v, color = C.blue }) {
  const max = Math.max(1, ...rows.map((r) => r.value))
  return (
    <div className="flex flex-col gap-2">
      {rows.map((r) => (
        <div key={r.label} className="flex items-center gap-3 text-xs" title={`${r.label}: ${format(r.value)}`}>
          <span className="w-24 text-white/50 capitalize truncate">{r.label}</span>
          <div className="flex-1 h-2 rounded-full bg-white/5 overflow-hidden">
            <div className="h-full rounded-full" style={{ width: `${(r.value / max) * 100}%`, background: color }} />
          </div>
          <span className="w-16 text-right text-white/70 tabular-nums">{format(r.value)}</span>
        </div>
      ))}
    </div>
  )
}

const Empty = ({ ref }) => (
  <div ref={ref} className="h-[180px] flex items-center justify-center text-xs text-white/25">
    No data in this window yet
  </div>
)
