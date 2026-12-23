import { Cpu, Download, FileJson } from 'lucide-react'
import { CLASSES, milliseconds, percent } from '@/lib/classes'
import { downloadImage, downloadJson } from '@/lib/api'
import type { FramePrediction, ModelInfo, Prediction } from '@/lib/types'
import { Button } from './ui/button'
import { Badge } from './Status'

export function ModelCard({ model }: { model: ModelInfo | null }) {
  const filename = model?.weights_path.replaceAll(String.fromCharCode(92), '/').split('/').pop() ?? '等待模型文件'
  const runtime = model ? model.engine + ' · ' + (model.device.startsWith('cuda') ? 'CUDA' : 'CPU') : '等待服务'
  const rawClasses = model ? Object.values(model.raw_class_names).join(' / ') : ''
  return <div className="model-card"><Cpu size={20} /><div><strong>{model?.display_name ?? '等待模型'}</strong><span>{filename}</span>{model && <><small title={rawClasses}>原始 {model.class_count} 类 · {rawClasses}</small><small className="model-semantic">统一语义：已佩戴 / 未佩戴 / 不规范</small></>}</div>
    <Badge tone="blue">{runtime}</Badge>
  </div>
}

export function ClassCounts({ result }: { result: FramePrediction | null }) {
  return <div className="class-counts">{CLASSES.map(item => <div className="class-count-row" key={item.id}>
    <span className="class-label"><i style={{ backgroundColor: item.color }} />{item.label}</span>
    <strong>{result ? result.summary[item.name] : '—'}</strong>
    <span>{result ? percent(result.summary.total ? result.summary[item.name] / result.summary.total : 0, 0) : '—'}</span>
  </div>)}</div>
}

export function SummaryMetrics({ result }: { result: FramePrediction | null }) {
  return <div className="summary-metrics">{CLASSES.map(item => <div className="metric-tile" key={item.id}>
    <span><i style={{ backgroundColor: item.color }} />{item.label}</span><strong>{result ? result.summary[item.name] : '—'}</strong>
  </div>)}</div>
}

export function ResultDownloads({ result, onDownloadImage }: { result: (FramePrediction & Partial<Prediction>) | null; onDownloadImage?: () => void }) {
  return <div className="result-downloads"><Button className="pill-button shadow-none" disabled={!result || (!onDownloadImage && !result.annotation)} onClick={() => {
    if (onDownloadImage) onDownloadImage()
    else if (result?.annotation) downloadImage(result.annotation)
  }}>
    <Download />下载检测结果 PNG</Button>
    <Button size="sm" variant="ghost" className="json-download" disabled={!result} onClick={() => result && downloadJson(result)}><FileJson />JSON</Button>
  </div>
}

export function ResultTiming({ result }: { result: FramePrediction }) {
  return <div className="result-timing"><span>模型推理 <strong>{milliseconds(result.timing_ms.inference)}</strong></span>
    <span>完整请求 <strong>{milliseconds(result.client_elapsed_ms ?? result.processing_ms.request_total)}</strong></span></div>
}

export function DetectionDetails({ result }: { result: FramePrediction }) {
  return <section className="panel detection-details"><div className="panel-heading"><div><h2>检测明细</h2><p>原图 {result.image_width} × {result.image_height} px · xyxy 像素坐标</p></div><span className="muted">{result.summary.total} 个检测框</span></div>
    <div className="table-scroll"><table><thead><tr><th>类别</th><th>置信度</th><th>原图坐标 (x1, y1, x2, y2)</th></tr></thead>
      <tbody>{result.detections.length ? result.detections.map((item, index) => <tr key={index}><td><span className={`detection-label tone-${CLASSES[item.class_id].tone}`}>{item.label_zh}</span></td><td>{percent(item.confidence, 1)}</td><td className="numeric">{item.bbox.map(value => value.toFixed(1)).join(', ')}</td></tr>)
        : <tr><td colSpan={3} className="empty-table">当前阈值下未检出目标，可调低置信度后重试。</td></tr>}</tbody></table></div>
  </section>
}
