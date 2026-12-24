import { useEffect, useRef, useState } from 'react'
import { Camera, Cpu, Image, Power } from 'lucide-react'
import { useCamera } from '@/hooks/useCamera'
import { useCameraHistory } from '@/hooks/useCameraHistory'
import { useDraggablePip } from '@/hooks/useDraggablePip'
import { captureFrame } from '@/lib/media'
import { errorMessage } from '@/lib/inference'
import { cameraThumbnail, completedCameraPhoto, type CameraEntry } from '@/lib/cameraHistory'
import { Badge, CompleteBadge, ErrorBanner, Loading } from '@/components/Status'
import { ComplianceBreakdown, CurrentAlerts, DetectionDetails, DetectionMetrics, ModelCard, ResultDownloads } from '@/components/DetectionSummary'
import { DetectionImage } from '@/components/DetectionImage'
import { CameraHistory } from '@/components/CameraHistory'
import { ControlDock, OpticalHud, type DetectionPageProps } from '@/components/VisionStage'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'

export default function CameraPage({ model, ready, client, thresholds, onThresholds, layers, onLayers }: DetectionPageProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const camera = useCamera(videoRef)
  const history = useCameraHistory()
  const controllerRef = useRef<AbortController | null>(null)
  const captureLock = useRef(false)
  const [mainView, setMainView] = useState<'live' | 'photo'>('photo')
  const [viewOriginal, setViewOriginal] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => () => controllerRef.current?.abort(), [])

  useEffect(() => {
    controllerRef.current?.abort()
    setError('')
  }, [client, model?.model_id])

  useEffect(() => { setViewOriginal(false) }, [history.selectedId])

  const capture = async (previous?: CameraEntry): Promise<void> => {
    if (!ready || !client || captureLock.current || history.loading || history.selecting || history.mutating
      || history.items.some(item => item.saveState === 'saving')
      || (!previous && (!videoRef.current || camera.status !== 'ready'))) return
    captureLock.current = true
    const controller = new AbortController()
    controllerRef.current?.abort()
    controllerRef.current = controller
    setBusy(true)
    setError('')
    setViewOriginal(false)
    setMainView('photo')
    const capturedAt = previous?.record.capturedAt ?? Date.now()
    const id = previous?.record.id ?? crypto.randomUUID()
    let entry: CameraEntry | null = null
    try {
      const frame = previous?.photo.frame ?? await captureFrame(videoRef.current!)
      const thumbnail = previous?.record.thumbnail ?? await cameraThumbnail(frame).catch(() => frame)
      entry = {
        record: { id, capturedAt, modelId: model?.model_id ?? '', modelLabel: model?.display_name ?? '浏览器模型',
          parameters: { ...thresholds }, status: 'detecting', summary: null, error: '', thumbnail },
        photo: { id, frame, result: null, original: null, annotation: null },
      }
      await history.save(entry, true)
      if (controller.signal.aborted) return
      const detected = await client.predictFile(frame, thresholds, controller.signal, 'camera')
      if (!controller.signal.aborted) entry = {
        record: { ...entry.record, modelId: detected.model_id, modelLabel: detected.model_label, parameters: { ...thresholds },
          status: 'completed', summary: detected.summary },
        photo: completedCameraPhoto(entry.photo, detected),
      }
    } catch (error) {
      if (entry && !controller.signal.aborted) entry = { ...entry, record: { ...entry.record, status: 'failed', error: errorMessage(error) } }
      else if (!controller.signal.aborted) setError(errorMessage(error))
    } finally {
      // SAFE: 拍照已完成后即使停止、切换模型或离开页面，也保存原照片和中断状态。
      if (entry) {
        if (entry.record.status === 'detecting') entry = { ...entry, record: { ...entry.record, status: 'interrupted', error: '检测已中断，可使用原照片重试。' } }
        await history.save(entry)
      }
      captureLock.current = false
      setBusy(false)
    }
  }

  const enable = (): void => { setError(''); void camera.start() }
  const stop = (): void => { controllerRef.current?.abort(); camera.stop() }
  const { result, selected, frameUrl } = history
  const summary = result?.summary ?? null
  const hasCamera = camera.status === 'ready'
  const hasPhoto = !!selected || history.selecting
  const photoMain = hasPhoto && (!hasCamera || mainView === 'photo')
  const pip = useDraggablePip(stageRef, hasCamera && hasPhoto, () => setMainView(value => value === 'photo' ? 'live' : 'photo'))
  const historyDisabled = busy || history.loading || history.selecting || history.mutating || history.items.some(item => item.saveState === 'saving')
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
    {(camera.error || error) && <ErrorBanner message={camera.error || error} onRetry={camera.error ? enable : () => { void capture() }} />}
    {history.error && <ErrorBanner message={history.error} />}
    {selected?.record.error && <ErrorBanner message={selected.record.error} onRetry={!busy && ready ? () => { void capture(selected) } : undefined} />}
    <div className="media-grid">
      <div className="camera-workspace">
      <section className="panel evidence-stage media-stage camera-stage" aria-label="拍照检测画面">
        <div className="stage-heading"><div className="stage-source"><span className="stage-icon"><Camera size={19} strokeWidth={1.6} /></span><div><h2>相机取景</h2><p>浏览器摄像头</p></div></div>
          <Badge tone={stageStatus.tone}>{stageStatus.live && <span className="badge-dot" aria-hidden="true" />}{stageStatus.label}</Badge></div>
        <div ref={stageRef} className="media-viewport camera-viewport" style={pip.style} data-main-view={photoMain ? 'photo' : 'live'} data-pip-dragging={pip.controls['data-dragging']}>
          {/* fix: 两个画面只改变尺寸和位置，视频始终挂载，交换时不重启摄像头。 */}
          <div className="camera-feed camera-live-view" role="group" aria-label="实时取景" data-pip={hasCamera && photoMain} hidden={!hasCamera && hasPhoto}>
            <video ref={videoRef} autoPlay muted playsInline className="camera-preview" aria-label="实时摄像头画面" hidden={!hasCamera} />
            {!hasCamera && <div className="stage-empty"><Camera size={46} strokeWidth={1.25} /><h3>{camera.status === 'requesting' ? '等待浏览器摄像头权限' : '摄像头待命'}</h3><p>开启摄像头后即可取景拍照</p></div>}
            <OpticalHud layers={layers} scanning={false} />
            {hasCamera && <span className="viewport-resolution camera-view-label">实时取景</span>}
          </div>
          {hasPhoto && <div className="camera-feed camera-photo-view" role="group" aria-label="选中拍照结果" data-pip={hasCamera && !photoMain}>
            {frameUrl && !result && <img src={frameUrl} alt="已拍摄的照片" />}
            {result && (viewOriginal && result.original
              ? <img src={result.original.data_url} alt="拍照原图" />
              : <DetectionImage result={result} frameUrl={frameUrl} labels={layers.labels} alt="拍照三分类检测结果" />)}
            <OpticalHud layers={layers} scanning={selected?.record.status === 'detecting' || (!!result && !viewOriginal)} />
            <span className="viewport-resolution camera-view-label">{selected?.record.status === 'detecting' ? '本次拍照' : viewOriginal && result ? '拍照原图' : result ? '检测结果' : '拍照照片'}</span>
            {result && photoMain && <span className="viewport-resolution">{result.image_width} × {result.image_height} px</span>}
            {selected?.record.status === 'detecting' && <div className="stage-loading"><Loading text="正在检测拍摄照片" /></div>}
            {history.selecting && <div className="stage-loading"><Loading text="正在读取记录照片" /></div>}
          </div>}
          {hasCamera && hasPhoto && <button type="button" className="camera-pip-control" {...pip.controls}
            aria-label={photoMain ? '实时取景小窗，点击交换主画面' : '检测结果小窗，点击交换主画面'}
            title="点击交换画面，拖动移动小窗；方向键也可移动" />}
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
          </> : undefined}
        >
          {hasCamera ? <div className="dock-camera-pair">
            <Button className="pill-button" disabled={historyDisabled || !ready} onClick={() => { void capture() }}><Camera />拍照并检测</Button>
            <Button type="button" className="pill-button dock-stop-pill" title="关闭摄像头" aria-label="关闭摄像头" onClick={stop}><Power />关闭摄像头</Button>
          </div>
            : cameraEngaged
              ? <Button type="button" className="pill-button dock-stop-pill" onClick={stop}><Power />关闭摄像头</Button>
              : <Button className="pill-button" onClick={enable}><Camera />打开摄像头</Button>}
        </ControlDock>
        <div className="stage-footer"><span>{hasCamera && hasPhoto ? '点击小窗交换画面 · 拖动小窗调整位置' : '拍照后自动保存检测记录'}</span>
          {selected && <span className="camera-current-save" data-saved={selected.saveState === 'saved'} role="status">{selected.saveState === 'saved' ? '本条记录已保存' : selected.saveState === 'saving' ? '正在保存记录' : '记录未保存'}</span>}
        </div>
      </section>
      <CameraHistory items={history.items} selectedId={history.selectedId} loading={history.loading} disabled={historyDisabled}
        onSelect={item => { setMainView('photo'); void history.select(item) }} onDelete={history.remove} onClear={history.clear} />
      </div>
      <aside className="panel detection-summary media-controls">
        <div className="panel-heading"><div><h2>检测摘要</h2><p>{selected ? new Date(selected.record.capturedAt).toLocaleString('zh-CN', { hour12: false }) : '单次拍照 · 按检测框统计'}</p>
          {selected && <p>{selected.record.modelLabel}</p>}</div>{result ? <CompleteBadge /> : <Badge tone="neutral">{selected?.record.status === 'detecting' ? '检测中' : selected?.record.status === 'failed' ? '检测失败' : selected?.record.status === 'interrupted' ? '已中断' : '待检测'}</Badge>}</div>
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
            onValueChange={next => { void camera.start(next) }}
            options={camera.devices.map((device, index) => ({ value: device.deviceId, label: device.label || `摄像头 ${index + 1}` }))}
          />
        </section>}
        {hasCamera && camera.devices.length === 0 && <section className="summary-section camera-device"><span>浏览器摄像头</span><button className="text-action" onClick={stop}><Power size={14} />关闭摄像头</button>
        </section>
        }
        <details className="model-disclosure"><summary><Cpu size={15} />模型信息</summary><ModelCard model={model} /></details>
        <div className="summary-bottom"><ResultDownloads result={busy ? null : result} />
          {selected && frameUrl && !busy && <a className="text-action" href={frameUrl} download={'camera-' + selected.record.capturedAt + '.jpg'}>下载拍照原图</a>}
          {selected?.saveState === 'failed' && <button type="button" className="text-action" disabled={busy || history.mutating}
            onClick={() => { void history.save(selected) }}>重试保存记录</button>}
        </div>
      </aside>
    </div>
    {result && <DetectionDetails result={result} />}
  </div>
}
