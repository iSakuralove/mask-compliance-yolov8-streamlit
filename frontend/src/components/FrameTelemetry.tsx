import { useId } from 'react'
import { Activity } from 'lucide-react'
import type { FrameTiming } from '@/hooks/useFrameStream'

const WIDTH = 320
const HEIGHT = 72

function trace(values: number[], ceiling: number) {
  const points = values.map((value, index) => ({
    x: 6 + (WIDTH - 12) * (values.length === 1 ? 1 : index / (values.length - 1)),
    y: HEIGHT - 6 - value / ceiling * (HEIGHT - 12),
  }))
  const first = points[0]
  const last = points.at(-1)
  if (!first || !last) return null
  let line = `M ${first.x} ${first.y}`
  points.slice(1).forEach((point, index) => {
    const previous = points[index]
    const middle = (previous.x + point.x) / 2
    line += ` C ${middle} ${previous.y}, ${middle} ${point.y}, ${point.x} ${point.y}`
  })
  return { line, area: `${line} L ${last.x} ${HEIGHT - 6} H ${first.x} Z`, last }
}

export function FrameTelemetry({ timings, running }: { timings: FrameTiming[]; running: boolean }) {
  const id = useId()
  const latest = timings.at(-1)
  const msMax = Math.max(1, Math.ceil(Math.max(0, ...timings.map(item => item.inference))))
  const fpsMax = Math.max(1, Math.ceil(Math.max(0, ...timings.map(item => item.fps))))
  const latency = trace(timings.map(item => item.inference), msMax)
  const fps = trace(timings.map(item => item.fps), fpsMax)

  return <section className="summary-section frame-telemetry">
    <div className="section-heading"><h3 className="section-label"><Activity size={15} />推理波形</h3><span>{latest ? `最近 ${timings.length} 帧` : '等待采样'}</span></div>
    <div className="telemetry-legend">
      <span><i className="dot-blue" />推理耗时 <strong>{latest ? `${latest.inference.toFixed(1)} ms` : '—'}</strong></span>
      <span><i className="dot-green" />平均帧率 <strong>{latest ? `${latest.fps.toFixed(1)} FPS` : '—'}</strong></span>
    </div>
    {latest && latency && fps ? <div className="telemetry-plot" role="img" aria-label={`最近 ${timings.length} 帧的推理耗时与累计平均帧率`}>
      <div className="plot-axis" aria-hidden="true"><span>{msMax} ms</span><span>0</span></div>
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" aria-hidden="true">
        <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop stopColor="var(--blue)" stopOpacity=".22" /><stop offset="1" stopColor="var(--blue)" stopOpacity="0" />
        </linearGradient></defs>
        <path className="plot-grid" d="M0 6H320 M0 36H320 M0 66H320" />
        <path d={latency.area} fill={`url(#${id})`} />
        <path d={fps.line} className="plot-line plot-fps" />
        <path d={latency.line} className="plot-line plot-latency" />
        <circle className="plot-point plot-fps" cx={fps.last.x} cy={fps.last.y} r="2.5" />
        <circle className="plot-point plot-latency" cx={latency.last.x} cy={latency.last.y} r="2.5" />
        {running && <circle className="plot-pulse" cx={latency.last.x} cy={latency.last.y} r="5" />}
      </svg>
      <div className="plot-axis" aria-hidden="true"><span>{fpsMax} FPS</span><span>0</span></div>
    </div> : <p className="telemetry-empty">开始检测后显示实测波形</p>}
  </section>
}
