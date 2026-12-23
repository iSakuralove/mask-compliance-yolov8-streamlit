import { Activity, Cpu, Download, FileJson, ScanFace, ShieldAlert, ShieldCheck } from 'lucide-react'
import { useId } from 'react'
import { CLASSES, milliseconds, percent } from '@/lib/classes'
import { downloadImage, downloadJson } from '@/lib/api'
import type { ModelInfo, Prediction, Summary } from '@/lib/types'
import { Button } from './ui/button'
import { Badge } from './Status'

export function ModelCard({ model }: { model: ModelInfo | null }) {
  const filename = model?.weights_path.replaceAll(String.fromCharCode(92), '/').split('/').pop() ?? '等待模型文件'
  const runtime = model
    ? model.engine + ' · ' + (model.device === 'webgpu' ? 'WebGPU' : model.device === 'wasm' ? 'WASM CPU' : model.device.startsWith('cuda') ? 'CUDA' : 'CPU')
    : '等待服务'
  const rawClasses = model ? Object.values(model.raw_class_names).join(' / ') : ''
  return <div className="model-card"><Cpu size={20} /><div><strong>{model?.display_name ?? '等待模型'}</strong><span>{filename}</span>{model && <><small title={rawClasses}>原始 {model.class_count} 类 · {rawClasses}</small><small className="model-semantic">统一语义：已佩戴 / 未佩戴 / 不规范</small></>}</div>
    <Badge tone="blue">{runtime}</Badge>
  </div>
}

function ClassCounts({ summary }: { summary: Summary | null }) {
  return <div className="class-counts">{CLASSES.map(item => <div className="class-count-row" key={item.id}>
    <span className="class-label"><i style={{ backgroundColor: item.color }} />{item.label}</span>
    <strong>{summary?.[item.name] ?? '—'}</strong>
  </div>)}</div>
}

function complianceRate(summary: Summary | null) {
  return summary?.total ? summary.with_mask / summary.total : null
}

export function visibleSummary(result: Prediction | null, confidence = 0): Summary | null {
  if (!result || confidence <= result.parameters.conf) return result?.summary ?? null
  const summary: Summary = { total: 0, with_mask: 0, without_mask: 0, mask_weared_incorrect: 0 }
  for (const item of result.detections) {
    if (item.confidence < confidence) continue
    summary.total++
    summary[item.class_name]++
  }
  return summary
}

export function DetectionMetrics({ result, summary, fps }: { result: Prediction | null; summary: Summary | null; fps?: number | null }) {
  const rate = complianceRate(summary)
  const live = fps !== undefined
  const tiles = [
    { label: '检测框总数', value: summary?.total, icon: ScanFace, tone: 'blue' },
    { label: '合规佩戴率', value: rate === null ? null : percent(rate, 0), icon: ShieldCheck, tone: 'green' },
    { label: '未佩戴口罩', value: summary?.without_mask, icon: ShieldAlert, tone: 'amber' },
    live
      ? { label: '处理帧率', value: fps?.toFixed(1), icon: Activity, tone: 'blue', unit: 'FPS' }
      : { label: '推理耗时', value: result?.timing_ms.inference.toFixed(1), icon: Activity, tone: 'blue', unit: 'ms' },
  ]
  return <div className="summary-metrics">{tiles.map(({ label, value, icon: Icon, tone, unit }) => <div className="metric-tile" key={label} data-tone={tone}>
    <span><Icon size={15} strokeWidth={1.65} />{label}</span>
    <strong>{value ?? '—'}{unit && <small>{unit}</small>}</strong>
  </div>)}</div>
}

export function ComplianceBreakdown({ summary }: { summary: Summary | null }) {
  const gradientId = useId()
  const rate = complianceRate(summary)
  return <section className="summary-section compliance-section">
    <h3 className="section-label">佩戴分布</h3>
    <div className="compliance-content">
      <div className="compliance-ring" role="img" aria-label={rate === null ? '合规佩戴率暂无数据' : `合规佩戴率 ${percent(rate, 0)}`}>
        <svg viewBox="0 0 112 112" aria-hidden="true">
          <defs><linearGradient id={gradientId} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="var(--blue)" /><stop offset="100%" stopColor="var(--green)" />
          </linearGradient></defs>
          <circle className="ring-inner" cx="56" cy="56" r="39" />
          <circle className="ring-track" cx="56" cy="56" r="47" />
          <circle className="ring-value" data-empty={rate === null} cx="56" cy="56" r="47" pathLength="100" stroke={`url(#${gradientId})`}
            strokeDasharray="100" strokeDashoffset={(1 - (rate ?? 0)) * 100} transform="rotate(-90 56 56)" />
        </svg>
        <div aria-hidden="true"><strong>{rate === null ? '—' : percent(rate, 0)}</strong><span>合规</span></div>
      </div>
      <ClassCounts summary={summary} />
    </div>
  </section>
}

export function CurrentAlerts({ result, confidence = 0 }: { result: Prediction | null; confidence?: number }) {
  const alerts = result?.detections.flatMap((item, index) => item.class_id === 0 || item.confidence < confidence ? [] : [{ item, index }]) ?? []
  return <section className="summary-section alert-section">
    <div className="section-heading"><h3 className="section-label"><ShieldAlert size={15} strokeWidth={1.7} />当前告警</h3><span>{result ? alerts.length : '—'}</span></div>
    {alerts.length ? <ul className="alert-list">
      {alerts.slice(0, 3).map(({ item, index }) => <li key={index} data-tone={CLASSES[item.class_id].tone}>
        <i /><span>{item.label_zh}</span><small>#{String(index + 1).padStart(2, '0')}</small><strong>{percent(item.confidence, 1)}</strong>
      </li>)}
    </ul> : <p className="alert-empty">{result ? '当前画面无异常检测框' : '等待检测结果'}</p>}
    {alerts.length > 3 && <p className="counting-note">其余 {alerts.length - 3} 个告警见检测明细</p>}
  </section>
}

export function ResultDownloads({ result }: { result: Prediction | null }) {
  return <div className="result-downloads"><Button className="pill-button shadow-none" disabled={!result?.annotation} onClick={() => result?.annotation && downloadImage(result)}>
    <Download />下载检测结果 PNG</Button>
    <Button size="sm" variant="ghost" className="json-download" disabled={!result} onClick={() => result && downloadJson(result)}><FileJson />JSON</Button>
  </div>
}

export function ResultTiming({ result }: { result: Prediction }) {
  return <div className="result-timing"><span>模型推理 <strong>{milliseconds(result.timing_ms.inference)}</strong></span>
    <span>完整请求 <strong>{milliseconds(result.client_elapsed_ms ?? result.processing_ms.total)}</strong></span></div>
}

export function DetectionDetails({ result, confidence = 0 }: { result: Prediction; confidence?: number }) {
  const detections = result.detections.flatMap((item, index) => item.confidence < confidence ? [] : [{ item, index }])
  return <section className="panel detection-details"><div className="panel-heading"><div><h2>检测明细</h2><p>原图 {result.image_width} × {result.image_height} px · xyxy 像素坐标</p></div><span className="muted">{detections.length} 个检测框</span></div>
    <div className="table-scroll"><table><thead><tr><th>检测框</th><th>类别</th><th>置信度</th><th>原图坐标 (x1, y1, x2, y2)</th></tr></thead>
      <tbody>{detections.length ? detections.map(({ item, index }) => <tr key={index}><td>#{String(index + 1).padStart(2, '0')}</td><td><span className={`detection-label tone-${CLASSES[item.class_id].tone}`}>{item.label_zh}</span></td><td>{percent(item.confidence, 1)}</td><td>{item.bbox.map(value => value.toFixed(1)).join(', ')}</td></tr>)
        : <tr><td colSpan={4} className="empty-table">当前阈值下未检出目标，可调低置信度后重试。</td></tr>}</tbody></table></div>
  </section>
}
