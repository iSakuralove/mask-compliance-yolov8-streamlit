import { useEffect, useRef, useState } from 'react'
import { Camera, Check, Image, Power, RotateCcw, ShieldCheck } from 'lucide-react'
import { useCamera } from '@/hooks/useCamera'
import { captureFrame } from '@/lib/media'
import { errorMessage } from '@/lib/api'
import type { InferenceClient, ModelInfo, Prediction, Thresholds } from '@/lib/types'
import { Badge, CompleteBadge, ErrorBanner, Loading } from '@/components/Status'
import { ClassCounts, DetectionDetails, ModelCard, ResultDownloads, ResultTiming } from '@/components/DetectionSummary'
import { DetectionImage } from '@/components/DetectionImage'
import { ThresholdControls } from '@/components/ThresholdControls'
import { Button } from '@/components/ui/button'

interface Props {
  model: ModelInfo | null
  thresholds: Thresholds
  onThresholds: (value: Thresholds) => void
  ready: boolean
  client: InferenceClient
}

export default function CameraPage({ model, thresholds, onThresholds, ready, client }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const camera = useCamera(videoRef)
  const controllerRef = useRef<AbortController | null>(null)
  const [result, setResult] = useState<Prediction | null>(null)
  const [viewOriginal, setViewOriginal] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => () => controllerRef.current?.abort(), [])

  useEffect(() => {
    controllerRef.current?.abort()
    setBusy(false)
    setResult(null)
    setViewOriginal(false)
    setError('')
  }, [client, model?.model_id])

  const capture = async () => {
    if (!videoRef.current || camera.status !== 'ready' || busy) return
    const controller = new AbortController()
    controllerRef.current?.abort()
    controllerRef.current = controller
    setBusy(true)
    setError('')
    setViewOriginal(false)
    setResult(null)
    try {
      const frame = await captureFrame(videoRef.current)
      const detected = await client.predictFile(frame, thresholds, controller.signal, 'camera')
      if (!controller.signal.aborted) setResult(detected)
    } catch (error) {
      if (!controller.signal.aborted) setError(errorMessage(error))
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  const enable = () => { setResult(null); setError(''); camera.start() }
  const stop = () => { controllerRef.current?.abort(); setBusy(false); camera.stop() }

  return <div className="media-page">
    {(camera.error || error) && <ErrorBanner message={camera.error || error} onRetry={camera.error ? enable : capture} />}
    <div className="media-grid">
      <section className="evidence-stage media-stage camera-stage" aria-label="拍照检测画面">
        <div className="stage-heading"><h2><Camera size={18} />拍照检测</h2>{result ? <CompleteBadge /> : <Badge tone={camera.status === 'ready' ? 'green' : 'amber'}><Camera size={13} />{camera.status === 'ready' ? '相机已就绪' : camera.status === 'requesting' ? '等待摄像头授权' : '摄像头未开启'}</Badge>}</div>
        <div className="media-viewport">
          <video ref={videoRef} autoPlay muted playsInline className="camera-preview" hidden={!!result || camera.status !== 'ready'} />
          {result && (viewOriginal && result.original
            ? <img src={result.original.data_url} alt="拍照原图" />
            : <DetectionImage result={result} alt="拍照三分类检测结果" />)}
          {camera.status !== 'ready' && !result && <div className="stage-empty"><Camera size={48} /><h3>{camera.status === 'requesting' ? '等待浏览器摄像头权限' : '开启摄像头，拍摄一张照片'}</h3><p>允许浏览器访问后，画面会显示在这里</p>
            <Button className="pill-button shadow-none" disabled={camera.status === 'requesting'} onClick={enable}><Camera />开启摄像头</Button></div>}
          {busy && <div className="stage-loading"><Loading text="正在检测拍摄照片" /></div>}
        </div>
        <div className="capture-actions"><div>{result ? <ResultTiming result={result} /> : <span>拍摄一张照片，返回三分类结果</span>}</div><div>
          {result && <Button size="sm" variant="ghost" className="stage-ghost" onClick={() => { setResult(null); setViewOriginal(false) }}><RotateCcw />返回预览</Button>}
          <Button className="pill-button shadow-none" disabled={camera.status !== 'ready' || busy || !ready} onClick={capture}><Camera />拍照并检测</Button></div></div>
      </section>
      <aside className="panel media-controls"><div className="panel-heading"><div><h2>拍照控制</h2><p>浏览器摄像头拍照 · 结果即时返回</p></div></div>
        <section><h3 className="section-label">输入设备</h3><div className="camera-device"><Badge tone="blue"><Camera size={14} />浏览器摄像头</Badge>
          {camera.status === 'ready' ? <button className="text-action" onClick={stop}><Power size={14} />关闭</button> : <button className="text-action" disabled={camera.status === 'requesting'} onClick={enable}>开启</button>}</div>
          {camera.devices.length > 0 && <select aria-label="选择拍照摄像头" value={camera.deviceId} disabled={busy} onChange={event => { setResult(null); camera.start(event.target.value) }}>{camera.devices.map((device, index) => <option value={device.deviceId} key={device.deviceId}>{device.label || `摄像头 ${index + 1}`}</option>)}</select>}
        </section>
        <section><h3 className="section-label">检测模型</h3><ModelCard model={model} /></section>
        {result ? <section><h3 className="section-label">拍照结果</h3><ClassCounts result={result} /><Button variant="ghost" size="sm" className="text-action" onClick={() => setViewOriginal(value => !value)}><Image />{viewOriginal ? '查看标注图' : '查看原始照片'}</Button></section>
          : <section><h3 className="section-label">拍照后显示</h3><ul className="capture-features">{['原始照片', '三分类标注框', '检测明细', '实际推理耗时'].map(label => <li key={label}><Check size={15} />{label}</li>)}</ul></section>}
        <ThresholdControls value={thresholds} onChange={onThresholds} disabled={busy} />
        <div className="media-controls-bottom">{result && <ResultDownloads result={result} />}<p>建议保持人脸清晰、光线均匀</p><Badge tone={camera.status === 'ready' ? 'green' : 'amber'}><ShieldCheck size={14} />{camera.status === 'ready' ? '浏览器摄像头已授权' : '需要浏览器摄像头权限'}</Badge><p>阈值用于下一次拍照检测</p></div>
      </aside>
    </div>
    {result && <DetectionDetails result={result} />}
  </div>
}
