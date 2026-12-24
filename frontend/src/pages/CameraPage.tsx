import { useEffect, useRef, useState } from 'react'
import { Camera, Cpu, Image, Power, RotateCcw } from 'lucide-react'
import { useCamera } from '@/hooks/useCamera'
import { captureFrame } from '@/lib/media'
import { errorMessage } from '@/lib/inference'
import type { Prediction } from '@/lib/types'
import { Badge, CompleteBadge, ErrorBanner, Loading } from '@/components/Status'
import { ComplianceBreakdown, CurrentAlerts, DetectionDetails, DetectionMetrics, ModelCard, ResultDownloads } from '@/components/DetectionSummary'
import { DetectionImage } from '@/components/DetectionImage'
import { ControlDock, OpticalHud, type DetectionPageProps } from '@/components/VisionStage'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'

export default function CameraPage({ model, ready, client, thresholds, onThresholds, layers, onLayers }: DetectionPageProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const camera = useCamera(videoRef)
  const controllerRef = useRef<AbortController | null>(null)
  const [result, setResult] = useState<Prediction | null>(null)
  const [viewOriginal, setViewOriginal] = useState(false)
  const [snapshot, setSnapshot] = useState<Blob | null>(null)
  const [snapshotUrl, setSnapshotUrl] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => () => controllerRef.current?.abort(), [])

  useEffect(() => {
    if (!snapshot) { setSnapshotUrl(''); return }
    const url = URL.createObjectURL(snapshot)
    setSnapshotUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [snapshot])

  useEffect(() => {
    controllerRef.current?.abort()
    setBusy(false)
    setResult(null)
    setSnapshot(null)
    setViewOriginal(false)
    setError('')
  }, [client, model?.model_id])

  const capture = async () => {
    if (!ready || !client || !videoRef.current || camera.status !== 'ready' || busy) return
    const controller = new AbortController()
    controllerRef.current?.abort()
    controllerRef.current = controller
    setBusy(true)
    setError('')
    setViewOriginal(false)
    setResult(null)
    setSnapshot(null)
    try {
      const frame = await captureFrame(videoRef.current)
      if (controller.signal.aborted) return
      setSnapshot(frame)
      const detected = await client.predictFile(frame, thresholds, controller.signal, 'camera')
      if (!controller.signal.aborted) setResult(detected)
    } catch (error) {
      if (!controller.signal.aborted) setError(errorMessage(error))
    } finally {
      if (!controller.signal.aborted) { setBusy(false); setSnapshot(null) }
    }
  }

  const enable = () => { setResult(null); setError(''); camera.start() }
  const stop = () => { controllerRef.current?.abort(); setBusy(false); setSnapshot(null); camera.stop() }
  const summary = result?.summary ?? null
  const hasCamera = camera.status === 'ready'
  const hasCapture = busy || !!snapshotUrl || !!result
  const cameraEngaged = hasCamera || camera.status === 'requesting'
  const stageStatus = busy
    ? { label: '正在检测', tone: 'blue', live: false }
    : hasCamera
      ? { label: '相机已就绪', tone: 'green', live: true }
      : camera.status === 'requesting'
        ? { label: '等待摄像头授权', tone: 'blue', live: false }
        : camera.status === 'error'
          ? { label: '摄像头异常', tone: 'amber', live: false }
          : { label: '摄像头未开启', tone: 'neutral', live: false }

  return <div className="media-page">
    {(camera.error || error) && <ErrorBanner message={camera.error || error} onRetry={camera.error ? enable : capture} />}
    <div className="media-grid">
      <section className="panel evidence-stage media-stage camera-stage" aria-label="拍照检测画面">
        <div className="stage-heading"><div className="stage-source"><span className="stage-icon"><Camera size={19} strokeWidth={1.6} /></span><div><h2>相机取景</h2><p>浏览器摄像头</p></div></div>
          <Badge tone={stageStatus.tone}>{stageStatus.live && <span className="badge-dot" aria-hidden="true" />}{stageStatus.label}</Badge></div>
        <div className="camera-views" data-split={hasCamera && hasCapture}>
          {/* fix: 实时视频保持挂载，拍照结果放在独立区域，避免替换或遮挡取景。 */}
          <div className="media-viewport camera-live-viewport" role="group" aria-label="实时取景" hidden={!hasCamera && hasCapture}>
            <video ref={videoRef} autoPlay muted playsInline className="camera-preview" aria-label="实时摄像头画面" hidden={!hasCamera} />
            {!hasCamera && <div className="stage-empty"><Camera size={46} strokeWidth={1.25} /><h3>{camera.status === 'requesting' ? '等待浏览器摄像头权限' : '摄像头待命'}</h3><p>开启摄像头后即可取景拍照</p></div>}
            <OpticalHud layers={layers} scanning={false} />
            {hasCamera && <span className="viewport-resolution camera-view-label">实时取景</span>}
            {snapshot && !result && <div className="shutter-flash" aria-hidden="true" />}
          </div>
          {hasCapture && <div className="media-viewport camera-result-viewport" role="group" aria-label="本次拍照结果">
            {snapshotUrl && !result && <img src={snapshotUrl} alt="已定格的照片" />}
            {result && (viewOriginal && result.original
              ? <img src={result.original.data_url} alt="拍照原图" />
              : <DetectionImage result={result} labels={layers.labels} alt="拍照三分类检测结果" />)}
            <OpticalHud layers={layers} scanning={busy || (!!result && !viewOriginal)} />
            <span className="viewport-resolution camera-view-label">{busy ? '本次拍照' : viewOriginal ? '拍照原图' : '检测结果'}</span>
            {result && <span className="viewport-resolution">{result.image_width} × {result.image_height} px</span>}
            {busy && <div className="stage-loading"><Loading text="正在检测拍摄照片" /></div>}
          </div>}
        </div>
        <ControlDock
          {...{ thresholds, onThresholds, layers, onLayers }}
          disabled={busy}
          tools={result ? <>
            <button
              type="button"
              className="icon-button"
              title={viewOriginal ? '查看标注图' : '查看原始画面'}
              aria-label={viewOriginal ? '查看标注图' : '查看原始画面'}
              aria-pressed={viewOriginal}
              onClick={() => setViewOriginal(value => !value)}
            >
              <Image size={17} strokeWidth={1.65} />
            </button>
            {hasCamera && <button
              type="button"
              className="icon-button"
              title="清除检测结果"
              aria-label="清除检测结果"
              onClick={() => { setResult(null); setViewOriginal(false) }}
            >
              <RotateCcw size={17} strokeWidth={1.65} />
            </button>}
          </> : undefined}
        >
          {hasCamera ? <div className="dock-camera-pair">
            <Button className="pill-button" disabled={busy || !ready} onClick={capture}><Camera />拍照并检测</Button>
            <Button type="button" className="pill-button dock-stop-pill" title="关闭摄像头" aria-label="关闭摄像头" onClick={stop}><Power />关闭摄像头</Button>
          </div>
            : cameraEngaged
              ? <Button type="button" className="pill-button dock-stop-pill" onClick={stop}><Power />关闭摄像头</Button>
              : <Button className="pill-button" onClick={enable}><Camera />打开摄像头</Button>}
        </ControlDock>
      </section>
      <aside className="panel detection-summary media-controls">
        <div className="panel-heading"><div><h2>检测摘要</h2><p>单次拍照 · 按检测框统计</p></div>{result ? <CompleteBadge /> : <Badge tone="neutral">{busy ? '检测中' : '待检测'}</Badge>}</div>
        <DetectionMetrics result={result} summary={summary} />
        <ComplianceBreakdown summary={summary} />
        <CurrentAlerts result={result} />
        {camera.devices.length > 0 && <section className="summary-section">
          <div className="section-heading"><h3 className="section-label">输入设备</h3>{hasCamera && <button className="text-action" onClick={stop}><Power size={14} />关闭摄像头</button>}</div>
          <Select
            className="device-select"
            aria-label="选择拍照摄像头"
            value={camera.deviceId}
            disabled={busy}
            onValueChange={next => { setResult(null); camera.start(next) }}
            options={camera.devices.map((device, index) => ({ value: device.deviceId, label: device.label || `摄像头 ${index + 1}` }))}
          />
        </section>}
        {hasCamera && camera.devices.length === 0 && <section className="summary-section camera-device"><span>浏览器摄像头</span><button className="text-action" onClick={stop}><Power size={14} />关闭摄像头</button>
        </section>
        }
        <details className="model-disclosure"><summary><Cpu size={15} />模型信息</summary><ModelCard model={model} /></details>
        <div className="summary-bottom"><ResultDownloads result={result} /></div>
      </aside>
    </div>
    {result && <DetectionDetails result={result} />}
  </div>
}
