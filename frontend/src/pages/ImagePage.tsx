import { useEffect, useRef, useState } from 'react'
import { ImagePlus, RefreshCw, Upload } from 'lucide-react'
import { api, errorMessage } from '@/lib/api'
import type { InferenceClient, ModelInfo, Prediction, Sample, Thresholds } from '@/lib/types'
import { Badge, CompleteBadge, ErrorBanner, Loading } from '@/components/Status'
import { ClassCounts, DetectionDetails, ModelCard, ResultDownloads, ResultTiming, SummaryMetrics } from '@/components/DetectionSummary'
import { ThresholdControls } from '@/components/ThresholdControls'
import { Button } from '@/components/ui/button'
import { DetectionImage } from '@/components/DetectionImage'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'

type Source = { type: 'sample'; sample: Sample } | { type: 'upload'; file: File }

interface Props {
  model: ModelInfo | null
  thresholds: Thresholds
  onThresholds: (value: Thresholds) => void
  ready: boolean
  client: InferenceClient
}

export default function ImagePage({ model, thresholds, onThresholds, ready, client }: Props) {
  const [samples, setSamples] = useState<Sample[]>([])
  const [source, setSource] = useState<Source | null>(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const [view, setView] = useState('annotated')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [sampleRetry, setSampleRetry] = useState(0)
  const fileInput = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!ready) return
    const controller = new AbortController()
    api.samples(controller.signal).then(data => {
      setSamples(data.samples)
      setSource(current => current ?? (data.samples[0] ? { type: 'sample', sample: data.samples[0] } : null))
      setError('')
    }).catch(error => { if (!controller.signal.aborted) setError(errorMessage(error)) })
    return () => controller.abort()
  }, [ready, sampleRetry])

  useEffect(() => {
    if (!source) return
    if (source.type === 'sample') {
      setPreview(source.sample.image_url)
      return
    }
    const url = URL.createObjectURL(source.file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [source])

  useEffect(() => {
    if (!source) return
    if (!ready) {
      setBusy(false)
      setError('')
      setResult(null)
      return
    }
    const controller = new AbortController()
    setBusy(true)
    setError('')
    setResult(null)
    const timer = setTimeout(() => {
      const task = source.type === 'sample'
        ? client.predictSample(source.sample.id, thresholds, controller.signal)
        : client.predictFile(source.file, thresholds, controller.signal, 'image')
      task.then(result => { if (!controller.signal.aborted) setResult(result) })
        .catch(error => { if (!controller.signal.aborted) setError(errorMessage(error)) })
        .finally(() => { if (!controller.signal.aborted) setBusy(false) })
    }, 350)
    return () => { clearTimeout(timer); controller.abort() }
  }, [client, source, thresholds.conf, thresholds.iou, ready, retry, model?.model_id])

  const chooseFile = (file?: File) => {
    if (!file) return
    if (!/\.(jpe?g|png)$/i.test(file.name) || file.size > 20 * 1024 * 1024 || file.size === 0) {
      setError('请选择 20 MB 以内的 JPG、JPEG 或 PNG 图片。')
      return
    }
    setSource({ type: 'upload', file })
    setView('annotated')
  }
  const label = source?.type === 'sample' ? source.sample.label : source?.file.name ?? '选择待检测图片'
  const displayedImage = view === 'annotated' && result ? result.annotation.data_url : result?.original?.data_url ?? preview

  return <div className="image-page">
    <section className="panel source-toolbar" aria-label="图片来源">
      <strong>照片来源</strong><Badge tone="blue" className="source-name">{source?.type === 'sample' ? '内置示例 · ' : ''}{label}</Badge>
      <span className="source-or">或</span><Button className="pill-button shadow-none" onClick={() => fileInput.current?.click()}><Upload />上传本地图片</Button>
      <Badge tone="neutral">JPG / PNG / JPEG</Badge>
      <input ref={fileInput} aria-label="上传检测图片" type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" className="file-input"
        onChange={event => { chooseFile(event.target.files?.[0]); event.target.value = '' }} />
    </section>
    {error && <ErrorBanner message={error} onRetry={() => samples.length ? setRetry(value => value + 1) : setSampleRetry(value => value + 1)} />}
    <div className="image-grid">
      <section className="evidence-stage" aria-label="检测结果画面" onDragOver={event => event.preventDefault()} onDrop={event => { event.preventDefault(); chooseFile(event.dataTransfer.files[0]) }}>
        <div className="stage-heading"><div><h2>检测结果</h2><p>{label}</p></div><div className="stage-actions">
          <Tabs value={view} onValueChange={setView}><TabsList className="stage-tabs"><TabsTrigger value="original">原图</TabsTrigger><TabsTrigger value="annotated">检测图</TabsTrigger></TabsList></Tabs>
          <span className="stage-count">{result ? `${result.summary.total} 个目标` : busy ? '检测中' : '等待检测'}</span>
        </div></div>
        <div className="image-viewport">
          {view === 'annotated' && result ? <DetectionImage result={result} alt={`${label} · 三分类中文检测标注`} />
            : displayedImage ? <img src={displayedImage} alt={`${label} · 原始图片`} />
            : <div className="stage-empty"><ImagePlus size={48} /><h3>上传图片或选择内置示例</h3><p>支持拖入 JPG / PNG 图片</p></div>}
          {busy && <div className="stage-loading"><Loading text="正在进行三分类检测" /></div>}
        </div>
        <div className="stage-footer"><span>{model?.display_name ?? '等待模型'}</span><span>{(result?.parameters.conf ?? thresholds.conf).toFixed(2)} / IoU {(result?.parameters.iou ?? thresholds.iou).toFixed(2)}</span>
          {result ? <ResultTiming result={result} /> : <span>等待真实检测结果</span>}</div>
      </section>
      <aside className="panel detection-summary">
        <div className="panel-heading"><div><h2>检测摘要</h2><p>{result ? `本次识别到 ${result.summary.total} 个检测框` : busy ? '正在返回检测结果' : '请选择图片开始检测'}</p></div>{result ? <CompleteBadge /> : <Badge tone="neutral">{busy ? '检测中' : '待检测'}</Badge>}</div>
        <SummaryMetrics result={result} />
        <section className="summary-section"><h3 className="section-label">分类分布</h3><ClassCounts result={result} /><p className="counting-note">按检测框计数 · 三类独立统计</p></section>
        <section className="summary-section"><h3 className="section-label">当前模型</h3><ModelCard model={model} /></section>
        <ThresholdControls value={thresholds} onChange={onThresholds} />
        <div className="summary-bottom"><ResultDownloads result={result} /><p>导出原图尺寸的标注与当前参数</p>
          <button className="text-action" disabled={!source || busy || !ready} onClick={() => setRetry(value => value + 1)}><RefreshCw size={13} />重新检测</button></div>
      </aside>
    </div>
    <section className="panel sample-strip" aria-label="内置测试示例"><div className="sample-strip-heading"><h2>内置测试示例</h2><p>6 张真实样本 · 点击切换照片</p></div>
      <div className="sample-list">{samples.map(sample => <button key={sample.id} className={`sample-button ${source?.type === 'sample' && source.sample.id === sample.id ? 'selected' : ''}`}
        aria-pressed={source?.type === 'sample' && source.sample.id === sample.id} onClick={() => { setSource({ type: 'sample', sample }); setView('annotated') }}>
        <img src={sample.image_url} alt="" /><span>{sample.label}</span></button>)}</div>
    </section>
    {result && <DetectionDetails result={result} />}
  </div>
}
