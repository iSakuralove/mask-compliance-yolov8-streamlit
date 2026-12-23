import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { captureFrame, drawFrame, encodeFrame } from '@/lib/media'
import { errorMessage, validatePrediction } from '@/lib/api'
import { CLASSES } from '@/lib/classes'
import type { FramePrediction, Thresholds } from '@/lib/types'

type StreamStatus = 'idle' | 'connecting' | 'running' | 'paused' | 'error'

interface StreamMessage {
  type: string
  frame_protocol?: string
  max_frame_bytes?: number
  frame_id?: number
  result?: FramePrediction
  error?: { message?: string }
}

interface PreparedFrame {
  image: Blob
  canvas: HTMLCanvasElement
  capturedAt: number
  encodedAt: number
}

export function useFrameStream(videoRef: RefObject<HTMLVideoElement | null>, canvasRef: RefObject<HTMLCanvasElement | null>, thresholds: Thresholds) {
  const [status, setStatus] = useState<StreamStatus>('idle')
  const [result, setResult] = useState<FramePrediction | null>(null)
  const [error, setError] = useState('')
  const [fps, setFps] = useState<number | null>(null)
  const [frames, setFrames] = useState(0)
  const socketRef = useRef<WebSocket | null>(null)
  const epoch = useRef(0)
  const animation = useRef<number | null>(null)
  const videoCallback = useRef<number | null>(null)
  const callbackVideo = useRef<HTMLVideoElement | null>(null)
  const timeout = useRef<ReturnType<typeof setTimeout> | null>(null)
  const thresholdsRef = useRef(thresholds)
  thresholdsRef.current = thresholds

  const release = useCallback(() => {
    epoch.current += 1
    if (animation.current !== null) cancelAnimationFrame(animation.current)
    if (videoCallback.current !== null) callbackVideo.current?.cancelVideoFrameCallback(videoCallback.current)
    if (timeout.current) clearTimeout(timeout.current)
    animation.current = null
    videoCallback.current = null
    callbackVideo.current = null
    timeout.current = null
    const socket = socketRef.current
    socketRef.current = null
    if (socket) {
      socket.onopen = null
      socket.onmessage = null
      socket.onerror = null
      socket.onclose = null
      socket.close()
    }
  }, [])

  const stop = useCallback((nextStatus: StreamStatus = 'idle') => {
    release()
    setStatus(nextStatus)
    setFps(null)
  }, [release])

  const reset = useCallback(() => {
    stop()
    setResult(null)
    setFrames(0)
    setError('')
    const canvas = canvasRef.current
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
  }, [stop, canvasRef])

  const start = useCallback(() => {
    release()
    const current = epoch.current
    setError('')
    setResult(null)
    setFps(null)
    setFrames(0)
    setStatus('connecting')
    const socket = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/api/v1/stream`)
    socketRef.current = socket
    let frameId = 0
    let pendingId = -1
    let completed = 0
    let sentAt = 0
    let maxFrameBytes = 0
    let lastMediaTime = -1
    let pendingFrame: PreparedFrame | null = null
    let latestFrame: PreparedFrame | null = null
    let capturing = false
    const completions: number[] = []
    const captureCanvases = [document.createElement('canvas'), document.createElement('canvas')]
    const theme = getComputedStyle(document.documentElement)
    const colors = CLASSES.map(item => theme.getPropertyValue(item.color.slice(4, -1)).trim())

    const fail = (message: string) => {
      if (current !== epoch.current) return
      release()
      videoRef.current?.pause()
      setStatus('error')
      setFps(null)
      setError(message)
    }

    const sendLatestFrame = (): void => {
      if (current !== epoch.current || socket.readyState !== WebSocket.OPEN || pendingId >= 0 || !latestFrame || socket.bufferedAmount > 0) return
      pendingFrame = latestFrame
      latestFrame = null
      pendingId = frameId++
      const packet = encodeFrame(pendingFrame.image, pendingId, thresholdsRef.current)
      sentAt = performance.now()
      socket.send(packet)
      timeout.current = setTimeout(() => fail('视频帧响应超时，请检查后端后重新开始检测。'), 45_000)
    }

    const prepareFrame = async (): Promise<void> => {
      const video = videoRef.current
      if (current !== epoch.current || socket.readyState !== WebSocket.OPEN || !video || video.paused || video.ended) {
        if (current === epoch.current) stop('paused')
        return
      }
      if (capturing || video.currentTime === lastMediaTime) return
      const captureCanvas = captureCanvases.find(canvas => canvas !== pendingFrame?.canvas)!
      capturing = true
      latestFrame = null
      try {
        const capturedAt = performance.now()
        lastMediaTime = video.currentTime
        const frame = await captureFrame(video, 1280, captureCanvas)
        if (current !== epoch.current || socket.readyState !== WebSocket.OPEN) return
        if (frame.size > maxFrameBytes) throw new Error('视频帧超过服务上限，请使用较小的输入画面。')
        latestFrame = { image: frame, canvas: captureCanvas, capturedAt, encodedAt: performance.now() }
        sendLatestFrame()
      } catch (error) {
        fail(errorMessage(error))
      } finally {
        capturing = false
      }
    }

    const scheduleFrame = (): void => {
      const video = videoRef.current
      if (current !== epoch.current || !video || videoCallback.current !== null || animation.current !== null) return
      if (video.paused || video.ended) {
        stop('paused')
        return
      }
      // 两张采集画布分别保留提交帧和最新帧，JPEG 编码与服务推理重叠执行。
      if (typeof video.requestVideoFrameCallback === 'function') {
        callbackVideo.current = video
        videoCallback.current = video.requestVideoFrameCallback(() => {
          videoCallback.current = null
          void prepareFrame()
          scheduleFrame()
        })
      } else {
        animation.current = requestAnimationFrame(() => {
          animation.current = null
          void prepareFrame()
          scheduleFrame()
        })
      }
    }

    timeout.current = setTimeout(() => fail('实时连接超时，请检查后端后重试。'), 15_000)
    socket.onmessage = event => {
      if (current !== epoch.current) return
      try {
        const message = JSON.parse(event.data) as StreamMessage
        if (message.type === 'ready') {
          if (message.frame_protocol !== 'binary-v1' || !Number.isInteger(message.max_frame_bytes) || (message.max_frame_bytes ?? 0) <= 0) {
            throw new Error('实时服务协议不匹配，请更新服务并刷新页面后重试。')
          }
          if (timeout.current) clearTimeout(timeout.current)
          maxFrameBytes = message.max_frame_bytes!
          setStatus('running')
          scheduleFrame()
          return
        }
        if (message.type === 'error') {
          fail(message.error?.message ?? '视频帧检测失败，请重新开始。')
          return
        }
        if (message.type !== 'result' || message.frame_id !== pendingId || !message.result || !pendingFrame) {
          fail('实时结果的帧编号不一致，请重新开始检测。')
          return
        }
        if (timeout.current) clearTimeout(timeout.current)
        const detected = validatePrediction(message.result)
        const received = performance.now()
        const canvas = canvasRef.current
        if (!canvas) throw new Error('检测画布不可用，请重新开始检测。')
        drawFrame(canvas, pendingFrame.canvas, detected, colors)
        canvas.dataset.frameId = String(message.frame_id)
        const now = performance.now()
        completed += 1
        setResult({ ...detected, frame_id: message.frame_id, client_elapsed_ms: now - pendingFrame.capturedAt,
          client_timing_ms: { capture: pendingFrame.encodedAt - pendingFrame.capturedAt, queue: sentAt - pendingFrame.encodedAt,
            round_trip: received - sentAt, render: now - received, total: now - pendingFrame.capturedAt } })
        setFrames(completed)
        completions.push(now)
        while (completions.length > 1 && completions[0] < now - 2000) completions.shift()
        setFps(completions.length > 1 ? (completions.length - 1) * 1000 / (now - completions[0]) : null)
        pendingId = -1
        pendingFrame = null
        sendLatestFrame()
      } catch (error) {
        fail(errorMessage(error))
      }
    }
    socket.onerror = () => fail('实时服务连接失败，请检查后端运行状态后重试。')
    socket.onclose = () => fail('实时连接已断开，请重新开始检测。')
  }, [release, stop, videoRef, canvasRef])

  useEffect(() => release, [release])
  return { status, result, error, fps, frames, start, stop, reset }
}
