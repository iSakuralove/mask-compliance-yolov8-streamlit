import { useEffect, useRef, useState } from 'react'
import { Cpu, ImagePlus, RefreshCw, Scan, Upload } from 'lucide-react'
import { api, errorMessage } from '@/lib/api'
import type { Prediction, Sample } from '@/lib/types'
import { Badge, CompleteBadge, ErrorBanner, Loading } from '@/components/Status'
import { ComplianceBreakdown, CurrentAlerts, DetectionDetails, DetectionMetrics, ModelCard, ResultDownloads, ResultTiming, visibleSummary } from '@/components/DetectionSummary'
import { ControlDock, OpticalHud, type DetectionPageProps } from '@/components/VisionStage'
import { Button } from '@/components/ui/button'
import { DetectionImage } from '@/components/DetectionImage'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'

type Source = { type: 'sample'; sample: Sample } | { type: 'upload'; file: File }

export default function ImagePage({ model, ready, client, thresholds, onThresholds, layers, onLayers }: DetectionPageProps) {
  const [samples, setSamples] = useState<Sample[]>([])
  const [source, setSource] = useState<Source | null>(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const [view, setView] = useState('annotated')
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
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
    if (!ready || !source) return
    const controller = new AbortController()
    setBusy(true)
    setError('')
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
    chooseSource({ type: 'upload', file })
  }

  const chooseSource = (next: Source) => {
    setResult(null)
    setSource(next)
    setView('annotated')
  }

  const currentResult = result && result.model_id === model?.model_id ? result : null
  const confidence = currentResult && thresholds.conf > currentResult.parameters.conf ? thresholds.conf : 0
  const summary = visibleSummary(currentResult, confidence)
  const label = source?.type === 'sample' ? source.sample.label : source?.file.name ?? '检测画面'
  const displayedImage = currentResult?.original?.data_url ?? preview

  return <div className="image-page">
    <input ref={fileInput} aria-label="上传检测图片" type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" className="file-input"
      onChange={event => { chooseFile(event.target.files?.[0]); event.target.value = '' }} />
    {error && <ErrorBanner message={error} onRetry={() => samples.length ? setRetry(value => value + 1) : setSampleRetry(value => value + 1)} />}
    <div className="image-grid">
      <div className="image-workspace">
        <section className="panel evidence-stage" aria-label="检测结果画面" onDragOver={event => { event.preventDefault(); setDragging(true) }}
          onDragLeave={event => { if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragging(false) }}
          onDrop={event => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files[0]) }}>
          <div className="stage-heading">
            <div className="stage-source"><span className="stage-icon"><Scan size={19} strokeWidth={1.6} /></span><div>
              <h2 title={label}>{label}</h2>
              <p>{source?.type === 'sample' ? '内置示例' : source?.type === 'upload' ? '本地图片' : 'JPG / JPEG / PNG'}</p>
            </div></div>
            <div className="stage-actions">
              <Tabs value={view} onValueChange={setView}><TabsList className="stage-tabs"><TabsTrigger value="original">原图</TabsTrigger><TabsTrigger value="annotated">检测图</TabsTrigger></TabsList></Tabs>
            </div>
          </div>
          <div className="image-viewport" data-dragging={dragging}>
            {view === 'annotated' && currentResult
              ? <DetectionImage result={currentResult} labels={layers.labels} confidence={confidence} alt={`${label} · 三分类中文检测标注`} />
              : displayedImage ? <img src={displayedImage} alt={`${label} · 原始图片`} />
                : <div className="stage-empty"><ImagePlus size={44} strokeWidth={1.25} /><h3>上传图片或选择内置示例</h3><p>支持拖入 JPG / JPEG / PNG 图片</p></div>}
            <OpticalHud layers={layers} scanning={view === 'annotated' && !!displayedImage} />
            {currentResult && <span className="viewport-resolution">{currentResult.image_width} × {currentResult.image_height} px</span>}
            {busy && !currentResult && <div className="stage-loading"><Loading text="正在进行三分类检测" /></div>}
            {dragging && <div className="drop-overlay"><Upload size={23} />松开以检测图片</div>}
          </div>
          <ControlDock {...{ thresholds, onThresholds, layers, onLayers }}>
            <Button className="pill-button" onClick={() => fileInput.current?.click()}><Upload />上传本地图片</Button>
          </ControlDock>
          <div className="stage-footer"><span>{currentResult?.model_label ?? model?.display_name ?? '等待模型'}</span>
            {currentResult && <ResultTiming result={currentResult} />}</div>
        </section>
        {samples.length > 0 && <section className="panel sample-strip" aria-label="内置测试示例">
          <h2>内置测试示例 <span>{samples.length}</span></h2>
          <div className="sample-list">{samples.map(sample => <button key={sample.id} className="sample-button"
            aria-pressed={source?.type === 'sample' && source.sample.id === sample.id}
            onClick={() => chooseSource({ type: 'sample', sample })}>
            <img src={sample.image_url} alt="" /><span>{sample.label}</span>
          </button>)}</div>
        </section>}
      </div>
      <aside className="panel detection-summary">
        <div className="panel-heading"><div><h2>检测摘要</h2><p>{summary ? `${summary.total} 个目标 · 按检测框统计` : '单张图片结果'}</p></div>
          {busy ? <Badge tone="blue">{currentResult ? '更新中' : '检测中'}</Badge> : currentResult ? <CompleteBadge /> : <Badge tone="neutral">待检测</Badge>}</div>
        <DetectionMetrics result={currentResult} summary={summary} />
        <ComplianceBreakdown summary={summary} />
        <CurrentAlerts result={currentResult} confidence={confidence} />
        <details className="model-disclosure"><summary><Cpu size={15} />模型信息</summary><ModelCard model={model} /></details>
        <div className="summary-bottom"><ResultDownloads result={busy ? null : currentResult} />
          <button className="text-action" disabled={!source || busy || !ready} onClick={() => setRetry(value => value + 1)}><RefreshCw size={14} />重新检测</button></div>
      </aside>
    </div>
    {currentResult && <DetectionDetails result={currentResult} confidence={confidence} />}
  </div>
}
