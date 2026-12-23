import { useEffect, useRef, useState } from 'react'
import { Camera, Clock3, Gauge, Pause, Play, Square, Upload, Video } from 'lucide-react'
import { useCamera } from '@/hooks/useCamera'
import { useFrameStream } from '@/hooks/useFrameStream'
import { downloadFrame, mediaTime } from '@/lib/media'
import { errorMessage } from '@/lib/api'
import { milliseconds } from '@/lib/classes'
import type { ModelInfo, Thresholds } from '@/lib/types'
import { Badge, ErrorBanner, Loading } from '@/components/Status'
import { ClassCounts, DetectionDetails, ResultDownloads } from '@/components/DetectionSummary'
import { ThresholdControls } from '@/components/ThresholdControls'
import { Button } from '@/components/ui/button'

interface Props {
  model: ModelInfo | null
  thresholds: Thresholds
  onThresholds: (value: Thresholds) => void
  ready: boolean
}

export default function LivePage({ model, thresholds, onThresholds, ready }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const camera = useCamera(videoRef)
  const stream = useFrameStream(videoRef, canvasRef, thresholds)
  const [source, setSource] = useState<'none' | 'video' | 'camera'>('none')
  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [videoUrl, setVideoUrl] = useState('')
  const [duration, setDuration] = useState(0)
  const [position, setPosition] = useState(0)
  const [videoReady, setVideoReady] = useState(false)
  const [error, setError] = useState('')
  const [showAnnotation, setShowAnnotation] = useState(true)
  const active = stream.status === 'running' || stream.status === 'connecting'

  useEffect(() => {
    const shouldResume = active
    stream.reset()
    setError('')
    setShowAnnotation(true)
    if (!shouldResume) return
    const timer = window.setTimeout(async () => {
      if (!videoRef.current) return
      try {
        await videoRef.current.play()
        stream.start()
      } catch (error) {
        setError(errorMessage(error))
      }
    }, 0)
    return () => window.clearTimeout(timer)
  }, [model?.model_id])

  useEffect(() => {
    if (!videoFile) { setVideoUrl(''); return }
    const url = URL.createObjectURL(videoFile)
    setVideoUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [videoFile])

  const chooseVideo = (file?: File) => {
    if (!file) return
    if (!/\.(mp4|mov|avi|m4v|webm)$/i.test(file.name) || file.size === 0) {
      setError('请选择 MP4、MOV、AVI、M4V 或 WebM 视频。')
      return
    }
    stream.reset()
    camera.stop()
    setError('')
    setDuration(0)
    setPosition(0)
    setVideoReady(false)
    setSource('video')
    setVideoFile(file)
  }

  const openCamera = () => {
    stream.reset()
    setVideoFile(null)
    setError('')
    setSource('camera')
    camera.start()
  }

  const start = async () => {
    if (!videoRef.current) return
    setError('')
    try {
      if (source === 'video' && videoRef.current.ended) videoRef.current.currentTime = 0
      await videoRef.current.play()
      stream.start()
    } catch (error) { setError(errorMessage(error)) }
  }

  const pause = () => { stream.stop('paused'); videoRef.current?.pause() }
  const stop = () => {
    stream.stop()
    videoRef.current?.pause()
    if (source === 'video' && videoRef.current) { videoRef.current.currentTime = 0; setPosition(0) }
    if (source === 'camera') camera.stop()
  }

  const statusLabel = stream.status === 'running' ? '正在实时检测' : stream.status === 'connecting' ? '正在连接服务'
    : stream.status === 'paused' ? '检测已暂停' : stream.status === 'error' ? '检测已中断'
      : source === 'video' && videoReady ? '视频已就绪' : source === 'camera' && camera.status === 'ready' ? '相机已就绪' : '等待输入源'
  const canStart = ready && !active && (source === 'video' ? videoReady : source === 'camera' && camera.status === 'ready')

  return <div className="media-page">
    {(error || camera.error || stream.error) && <ErrorBanner message={error || camera.error || stream.error} />}
    <div className="media-grid">
      <section className="evidence-stage media-stage live-stage" aria-label="实时媒体检测画面">
        <div className="stage-heading"><h2><Video size={18} />实时媒体检测</h2><Badge tone={stream.status === 'running' ? 'green' : 'amber'}><Clock3 size={13} />{statusLabel}</Badge></div>
        <div className="media-viewport live-viewport">
          <video ref={videoRef} src={source === 'video' ? videoUrl || undefined : undefined} muted playsInline
            onLoadedMetadata={event => { if (source === 'video') { setDuration(event.currentTarget.duration); setVideoReady(true) } }}
            onTimeUpdate={event => setPosition(event.currentTarget.currentTime)}
            onEnded={() => stream.stop('paused')}
            onError={() => { if (source === 'video') { stream.stop(); setVideoReady(false); setError('浏览器无法解码此视频，请转换为 H.264 MP4 或 WebM 后重试。') } }}
            className="live-preview" hidden={source === 'none' || (source === 'camera' && camera.status !== 'ready')} />
          <canvas ref={canvasRef} className="live-annotation" role="img" aria-label="最近完成帧的三分类检测标注"
            hidden={!stream.result || !showAnnotation} />
          {(source === 'none' || (source === 'camera' && camera.status !== 'ready')) && !stream.result && <div className="stage-empty"><Video size={48} /><h3>选择视频或开启摄像头</h3><p>检测结果随实际处理帧更新</p><div><Button className="pill-button shadow-none" onClick={() => inputRef.current?.click()}><Upload />上传本地视频</Button><Button variant="outline" className="stage-outline" onClick={openCamera}><Camera />打开摄像头</Button></div></div>}
          {stream.status === 'connecting' && <div className="stage-loading"><Loading text="正在建立实时检测连接" /></div>}
        </div>
        <div className="capture-actions"><span>{source === 'video' ? videoFile?.name : source === 'camera' ? '浏览器摄像头' : '上传视频或打开摄像头后开始检测'}</span><div>
          {stream.result && <button className="stage-ghost text-action" onClick={() => setShowAnnotation(value => !value)}>{showAnnotation ? '查看原画面' : '查看检测图'}</button>}
          {active ? <Button className="pill-button shadow-none" onClick={pause}><Pause />暂停检测</Button> : <Button className="pill-button shadow-none" disabled={!canStart} onClick={start}><Play />{stream.status === 'paused' ? '继续检测' : '开始检测'}</Button>}
        </div></div>
        <div className="video-playback"><button aria-label={active ? '暂停视频检测' : '开始视频检测'} disabled={!canStart && !active} onClick={active ? pause : start}>{active ? <Pause size={17} /> : <Play size={17} />}</button>
          <input type="range" aria-label="视频播放进度" min={0} max={duration || 1} step={0.1} value={Math.min(position, duration || 1)} disabled={source !== 'video' || !videoReady || active}
            onChange={event => { if (videoRef.current) { videoRef.current.currentTime = Number(event.target.value); setPosition(Number(event.target.value)); stream.reset() } }} />
          <span>{source === 'video' ? `${mediaTime(position)} / ${mediaTime(duration)}` : '实时摄像头'}</span>
        </div>
      </section>
      <aside className="panel media-controls live-controls"><div className="panel-heading"><div><h2>实时状态</h2><p>帧率统计最近 2 秒的完成帧</p></div></div>
        <div className="live-metrics"><div className="metric-tile"><span><Gauge size={14} />处理帧率</span><strong>{stream.fps === null ? '—' : stream.fps.toFixed(1)}<small>FPS</small></strong></div>
          <div className="metric-tile"><span><Clock3 size={14} />推理耗时</span><strong>{stream.result ? stream.result.timing_ms.inference.toFixed(1) : '—'}<small>ms</small></strong></div></div>
        <section><h3 className="section-label">输入源</h3><div className="live-source-actions"><Button variant="secondary" size="sm" onClick={() => inputRef.current?.click()}><Upload />上传本地视频</Button><Button variant="secondary" size="sm" onClick={openCamera}><Camera />浏览器摄像头</Button></div>
          <input ref={inputRef} aria-label="上传检测视频" type="file" accept="video/*,.mp4,.mov,.avi,.m4v,.webm" className="file-input" onChange={event => { chooseVideo(event.target.files?.[0]); event.target.value = '' }} />
          {source === 'camera' && camera.devices.length > 0 && <select aria-label="选择实时摄像头" value={camera.deviceId} onChange={event => { stream.reset(); camera.start(event.target.value) }}>{camera.devices.map((device, index) => <option value={device.deviceId} key={device.deviceId}>{device.label || `摄像头 ${index + 1}`}</option>)}</select>}
          {source === 'video' && <p className="source-filename">{videoFile?.name}</p>}
        </section>
        <section><h3 className="section-label">实时分类</h3><ClassCounts result={stream.result} /><p className="counting-note">当前帧检测框 · 已完成 {stream.frames} 帧</p></section>
        <ThresholdControls value={thresholds} onChange={onThresholds} />
        <div className="media-controls-bottom"><Button variant="destructive" className="pill-button shadow-none" disabled={!active && stream.status !== 'paused' && camera.status !== 'ready'} onClick={stop}><Square />停止检测</Button>
          {stream.result && <><ResultDownloads result={stream.result} onDownloadImage={() => {
            if (canvasRef.current) void downloadFrame(canvasRef.current).catch(error => setError(errorMessage(error)))
          }} /><p>最近完成帧 · 完整处理 {milliseconds(stream.result.client_elapsed_ms)}</p>
            {stream.result.client_timing_ms && <p>采集编码 {milliseconds(stream.result.client_timing_ms.capture)} · 等待 {milliseconds(stream.result.client_timing_ms.queue)} · 往返 {milliseconds(stream.result.client_timing_ms.round_trip)}</p>}</>}
          <p>{model?.display_name ?? '等待模型'} · {model?.device ?? '等待设备'} · 帧最长边 1280 px</p></div>
      </aside>
    </div>
    {stream.result && <DetectionDetails result={stream.result} />}
  </div>
}
