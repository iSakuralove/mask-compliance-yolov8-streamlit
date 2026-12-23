import { useEffect, useRef, useState } from 'react'
import { Camera, FastForward, Image, Pause, Play, Power, Rewind, Square, Upload, Video } from 'lucide-react'
import { useCamera } from '@/hooks/useCamera'
import { useFrameStream } from '@/hooks/useFrameStream'
import { mediaTime } from '@/lib/media'
import { errorMessage } from '@/lib/inference'
import { milliseconds } from '@/lib/classes'
import { DetectionImage } from '@/components/DetectionImage'
import { FrameTelemetry } from '@/components/FrameTelemetry'
import { Badge, ErrorBanner } from '@/components/Status'
import { ComplianceBreakdown, CurrentAlerts, DetectionDetails, DetectionMetrics, ResultDownloads, visibleSummary } from '@/components/DetectionSummary'
import { ControlDock, OpticalHud, type DetectionPageProps } from '@/components/VisionStage'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'

export default function LivePage({ model, ready, client, thresholds, onThresholds, layers, onLayers }: DetectionPageProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const resumeAfterModelChange = useRef(false)
  const camera = useCamera(videoRef)
  const stream = useFrameStream(videoRef, thresholds, client)
  const [source, setSource] = useState<'none' | 'video' | 'camera'>('none')
  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [videoUrl, setVideoUrl] = useState('')
  const [duration, setDuration] = useState(0)
  const [position, setPosition] = useState(0)
  const [videoReady, setVideoReady] = useState(false)
  const [videoPlaying, setVideoPlaying] = useState(false)
  const [error, setError] = useState('')
  const [showAnnotation, setShowAnnotation] = useState(true)
  const active = stream.status === 'running'
  const frame = stream.frame
  const result = frame?.result.model_id === model?.model_id ? frame?.result ?? null : null
  const confidence = result && thresholds.conf > result.parameters.conf ? thresholds.conf : 0
  const summary = visibleSummary(result, confidence)
  const hasSource = source === 'video' || (source === 'camera' && camera.status === 'ready')

  useEffect(() => {
    if (source === 'camera' && (camera.status === 'error' || camera.status === 'idle') && stream.status !== 'idle') {
      stream.reset()
    }
  }, [source, camera.status, stream.status])

  useEffect(() => {
    // 模型加载期间暂时未就绪，保留此前的检测状态以便新模型就绪后恢复。
    const shouldResume = active || resumeAfterModelChange.current
    resumeAfterModelChange.current = shouldResume
    stream.reset()
    setError('')
    setShowAnnotation(true)
    if (!shouldResume || !ready || !client) return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      if (!videoRef.current || !resumeAfterModelChange.current) return
      try {
        await videoRef.current.play()
        if (cancelled || !resumeAfterModelChange.current) return
        resumeAfterModelChange.current = false
        stream.start()
      } catch (error) {
        if (cancelled) return
        resumeAfterModelChange.current = false
        setError(errorMessage(error))
      }
    }, 0)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [client, model?.model_id, ready])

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
    resumeAfterModelChange.current = false
    stream.reset()
    camera.stop()
    setError('')
    setDuration(0)
    setPosition(0)
    setVideoReady(false)
    setVideoPlaying(false)
    setShowAnnotation(true)
    setSource('video')
    setVideoFile(file)
  }

  const openCamera = () => {
    resumeAfterModelChange.current = false
    stream.reset()
    setVideoFile(null)
    setVideoPlaying(false)
    setShowAnnotation(true)
    setError('')
    setSource('camera')
    camera.start()
  }

  const start = async () => {
    if (!ready || !client || !videoRef.current) return
    resumeAfterModelChange.current = false
    setError('')
    try {
      if (source === 'video' && videoRef.current.ended) videoRef.current.currentTime = 0
      await videoRef.current.play()
      stream.start()
    } catch (error) { setError(errorMessage(error)) }
  }

  const pause = () => {
    resumeAfterModelChange.current = false
    if (active) stream.stop('paused')
    videoRef.current?.pause()
    setVideoPlaying(false)
  }
  const seekTo = (nextPosition: number) => {
    const video = videoRef.current
    if (!video || !videoReady) return
    const maximum = Number.isFinite(video.duration) ? video.duration : duration
    const clampedPosition = Math.min(Math.max(nextPosition, 0), maximum || 0)
    resumeAfterModelChange.current = false
    stream.reset()
    video.pause()
    video.currentTime = clampedPosition
    setPosition(clampedPosition)
    setVideoPlaying(false)
  }
  const seekBy = (seconds: number) => {
    if (!videoRef.current) return
    seekTo(videoRef.current.currentTime + seconds)
  }
  const toggleVideoPlayback = async () => {
    const video = videoRef.current
    if (!video || !videoReady) return
    if (video.paused || video.ended) {
      if (video.ended) video.currentTime = 0
      setError('')
      try {
        if (stream.status === 'paused' && ready) await start()
        else await video.play()
      } catch (error) { setError(errorMessage(error)) }
      return
    }
    pause()
  }
  const stop = () => {
    resumeAfterModelChange.current = false
    videoRef.current?.pause()
    setVideoPlaying(false)
    stream.reset()
    setShowAnnotation(true)
    setError('')
    if (source === 'video') {
      setVideoFile(null)
      setVideoReady(false)
      setDuration(0)
      setPosition(0)
    } else {
      camera.stop()
    }
    setSource('none')
  }

  const stageStatus = !hasSource
    ? camera.status === 'requesting'
      ? { label: '等待摄像头授权', tone: 'blue', live: false }
      : camera.status === 'error'
        ? { label: '摄像头异常', tone: 'amber', live: false }
        : { label: '等待输入源', tone: 'neutral', live: false }
    : stream.status === 'running'
      ? { label: '正在实时检测', tone: 'green', live: true }
      : stream.status === 'paused'
        ? { label: '检测已暂停', tone: 'amber', live: false }
        : stream.status === 'error'
          ? { label: '检测已中断', tone: 'amber', live: false }
          : source === 'video'
            ? { label: videoReady ? '视频已就绪' : '正在加载视频', tone: 'blue', live: false }
            : { label: '相机已就绪', tone: 'blue', live: false }
  const canStart = ready && !active && (source === 'video' ? videoReady : source === 'camera' && camera.status === 'ready')
  const label = source === 'video' ? videoFile?.name ?? '本地视频' : source === 'camera' ? '浏览器摄像头' : '媒体取景'
  const fps = hasSource && stream.status === 'running' ? frame?.timings.at(-1)?.fps ?? null : null

  return <div className="media-page">
    {(error || camera.error || stream.error) && <ErrorBanner message={error || camera.error || stream.error} />}
    <input ref={inputRef} aria-label="上传检测视频" type="file" accept="video/*,.mp4,.mov,.avi,.m4v,.webm" className="file-input" onChange={event => { chooseVideo(event.target.files?.[0]); event.target.value = '' }} />
    <div className="media-grid">
      <section className="panel evidence-stage media-stage live-stage" aria-label="实时媒体检测画面">
        <div className="stage-heading"><div className="stage-source"><span className="stage-icon"><Video size={19} strokeWidth={1.6} /></span><div>
          <h2 title={label}>{label}</h2><p>{source === 'video' ? '本地视频' : source === 'camera' ? '实时输入' : '本地视频 / 摄像头'}</p>
        </div></div><Badge tone={stageStatus.tone}>{stageStatus.live && <span className="badge-dot" aria-hidden="true" />}{stageStatus.label}</Badge></div>
        <div className="media-viewport live-viewport">
          <video ref={videoRef} src={source === 'video' ? videoUrl || undefined : undefined} muted playsInline
            onLoadedMetadata={event => { if (source === 'video') { setDuration(event.currentTarget.duration); setVideoReady(true) } }}
            onPlay={() => setVideoPlaying(true)}
            onPause={() => setVideoPlaying(false)}
            onTimeUpdate={event => setPosition(event.currentTarget.currentTime)}
            onEnded={() => { if (active) stream.stop('paused'); setVideoPlaying(false) }}
            onError={() => { if (source === 'video') { stream.stop(); setVideoReady(false); setError('浏览器无法解码此视频，请转换为 H.264 MP4 或 WebM 后重试。') } }}
            className="live-preview" hidden={!hasSource || (!!result && showAnnotation)} />
          {result && showAnnotation && <DetectionImage result={result} frameUrl={frame?.frameUrl} labels={layers.labels} confidence={confidence} alt="最近完成帧的三分类检测标注" />}
          {!hasSource && !(result && showAnnotation) && <div className="stage-empty"><Video size={46} strokeWidth={1.25} /><h3>选择视频或开启摄像头</h3><p>MP4 / MOV / AVI / M4V / WebM</p></div>}
          <OpticalHud layers={layers} scanning={active && showAnnotation} />
          {result && showAnnotation && <span className="viewport-resolution">{result.image_width} × {result.image_height} px</span>}
        </div>
        <ControlDock
          {...{ thresholds, onThresholds, layers, onLayers }}
          tools={<>
            <button type="button" className="icon-button" title="上传本地视频" aria-label="上传本地视频" onClick={() => inputRef.current?.click()}><Upload size={17} strokeWidth={1.65} /></button>
            {result && <button
              type="button"
              className="icon-button"
              title={showAnnotation ? '查看原始画面' : '查看检测画面'}
              aria-label={showAnnotation ? '查看原始画面' : '查看检测画面'}
              aria-pressed={!showAnnotation}
              onClick={() => setShowAnnotation(value => !value)}
            >
              <Image size={17} strokeWidth={1.65} />
            </button>}
          </>}
        >
          {hasSource ? <div className="dock-split-actions" role="group" aria-label="实时检测控制">
            {active
              ? <button type="button" className="dock-split-btn dock-play-btn" data-playing="true" title="暂停检测" aria-label="暂停检测" onClick={pause}><Pause size={17} strokeWidth={2.2} /></button>
              : <button type="button" className="dock-split-btn dock-play-btn" title={stream.status === 'paused' ? '继续检测' : '开始检测'} aria-label={stream.status === 'paused' ? '继续检测' : '开始检测'} disabled={!canStart} onClick={start}><Play size={18} strokeWidth={2.2} /></button>}
            <button type="button" className="dock-split-btn dock-stop-btn" title={source === 'camera' ? '停止检测并关闭摄像头' : '停止检测并关闭视频'} aria-label={source === 'camera' ? '关闭摄像头' : '停止检测'} onClick={stop}><Square size={15} strokeWidth={2.2} /></button>
          </div>
            : camera.status === 'requesting'
              ? <Button type="button" className="pill-button dock-stop-pill" onClick={stop}><Power />关闭摄像头</Button>
              : <Button className="pill-button" onClick={openCamera}><Camera />打开摄像头</Button>}
        </ControlDock>
        {source === 'video' && <div className="video-playback" aria-label="视频播放控制">
          <div className="playback-actions">
            <Button variant="ghost" size="icon" className="playback-button" aria-label="后退 5 秒" title="后退 5 秒" disabled={!videoReady} onClick={() => seekBy(-5)}><Rewind /></Button>
            <Button variant="ghost" size="icon" className="playback-button" aria-label={videoPlaying ? '暂停视频' : '播放视频'} title={videoPlaying ? '暂停视频' : '播放视频'} disabled={!videoReady} onClick={() => { void toggleVideoPlayback() }}>{videoPlaying ? <Pause /> : <Play />}</Button>
            <Button variant="ghost" size="icon" className="playback-button" aria-label="快进 5 秒" title="快进 5 秒" disabled={!videoReady} onClick={() => seekBy(5)}><FastForward /></Button>
          </div>
          <input type="range" aria-label="视频播放进度" min={0} max={duration || 1} step={0.1} value={Math.min(position, duration || 1)} disabled={!videoReady}
            onChange={event => seekTo(Number(event.target.value))} />
          <span>{mediaTime(position)} / {mediaTime(duration)}</span>
        </div>}
        {source === 'video' && <div className="stage-footer">
          <div className="capture-actions">
            <button className="text-action" disabled={camera.status === 'requesting'} onClick={openCamera}><Camera size={14} />打开摄像头</button>
          </div>
        </div>}
      </section>
      <aside className="panel detection-summary media-controls live-controls">
        <div className="panel-heading"><div><h2>实时遥测</h2><p className="counting-note">当前帧检测框 · 已完成 {frame?.frames ?? 0} 帧</p></div></div>
        <DetectionMetrics result={result} summary={summary} fps={fps} />
        <ComplianceBreakdown summary={summary} />
        <FrameTelemetry timings={frame?.timings ?? []} running={stream.status === 'running'} />
        <CurrentAlerts result={result} confidence={confidence} />
        {source === 'camera' && camera.devices.length > 0 && <Select
          className="device-select"
          aria-label="选择实时摄像头"
          value={camera.deviceId}
          onValueChange={next => { stream.reset(); camera.start(next) }}
          options={camera.devices.map((device, index) => ({ value: device.deviceId, label: device.label || `摄像头 ${index + 1}` }))}
        />}
        <div className="summary-bottom">
          <ResultDownloads result={confidence ? null : result} />
          {result && <p className="counting-note">最近完成帧 · 往返 {milliseconds(result.client_elapsed_ms)}</p>}
        </div>
      </aside>
    </div>
    {result && <DetectionDetails result={result} confidence={confidence} />}
  </div>
}
