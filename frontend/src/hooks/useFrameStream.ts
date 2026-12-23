import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { captureFrame, blobBase64 } from '@/lib/media'
import { errorMessage, validatePrediction } from '@/lib/api'
import type { InferenceClient, Prediction, Thresholds } from '@/lib/types'

type StreamStatus = 'idle' | 'connecting' | 'running' | 'paused' | 'error'
type VideoFrameVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (callback: () => void) => number
  cancelVideoFrameCallback?: (handle: number) => void
}

export interface FrameTiming {
  inference: number
  fps: number
}

interface CompletedFrame {
  result: Prediction
  frameUrl: string
  frames: number
  timings: FrameTiming[]
}

export function useFrameStream(videoRef: RefObject<HTMLVideoElement | null>, thresholds: Thresholds, client: InferenceClient) {
  const [status, setStatus] = useState<StreamStatus>('idle')
  const [frame, setFrame] = useState<CompletedFrame | null>(null)
  const [error, setError] = useState('')
  const socketRef = useRef<WebSocket | null>(null)
  const epoch = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const timeout = useRef<ReturnType<typeof setTimeout> | null>(null)
  const inferenceAbort = useRef<AbortController | null>(null)
  const videoFrameRequest = useRef<{ video: VideoFrameVideo; id: number } | null>(null)
  const localFrameUrl = useRef<string | null>(null)
  const thresholdsRef = useRef(thresholds)
  thresholdsRef.current = thresholds

  const revokeLocalFrame = useCallback(() => {
    if (localFrameUrl.current) {
      URL.revokeObjectURL(localFrameUrl.current)
      localFrameUrl.current = null
    }
  }, [])

  const release = useCallback(() => {
    epoch.current += 1
    if (timer.current) clearTimeout(timer.current)
    if (timeout.current) clearTimeout(timeout.current)
    const pendingFrameRequest = videoFrameRequest.current
    videoFrameRequest.current = null
    pendingFrameRequest?.video.cancelVideoFrameCallback?.(pendingFrameRequest.id)
    inferenceAbort.current?.abort()
    inferenceAbort.current = null
    timer.current = null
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
  }, [release])

  const reset = useCallback(() => {
    stop()
    revokeLocalFrame()
    setFrame(null)
    setError('')
  }, [revokeLocalFrame, stop])

  const start = useCallback(() => {
    release()
    revokeLocalFrame()
    const current = epoch.current
    setError('')
    setFrame(null)
    setStatus('connecting')
    let frameId = 0
    let pendingId = -1
    let completed = 0
    let started = 0
    let sentAt = 0
    let pendingImage = ''

    const scheduleNextFrame = (callback: () => void) => {
      const video = videoRef.current as VideoFrameVideo | null
      if (video?.requestVideoFrameCallback) {
        const id = video.requestVideoFrameCallback(() => {
          videoFrameRequest.current = null
          callback()
        })
        videoFrameRequest.current = { video, id }
        return
      }
      timer.current = setTimeout(callback, 16)
    }

    const fail = (message: string) => {
      if (current !== epoch.current) return
      release()
      videoRef.current?.pause()
      setStatus('error')
      setError(message)
    }

    if (client.kind === 'browser') {
      setStatus('running')
      started = performance.now()
      const sendLocalFrame = async () => {
        const video = videoRef.current
        if (current !== epoch.current || !video || video.paused || video.ended) {
          if (current === epoch.current) stop('paused')
          return
        }
        const controller = new AbortController()
        inferenceAbort.current = controller
        try {
          const frameStarted = performance.now()
          if (!client.predictVideoFrame) {
            throw new Error('浏览器实时推理接口尚未准备好。')
          }
          const detected = await client.predictVideoFrame(video, thresholdsRef.current, controller.signal, 'video')
          if (current !== epoch.current) return
          const now = performance.now()
          completed += 1
          const fps = completed * 1000 / Math.max(1, now - started)
          sentAt = frameStarted
          const result = { ...detected.prediction, client_elapsed_ms: now - sentAt }
          const frameUrl = URL.createObjectURL(detected.preview)
          if (localFrameUrl.current) URL.revokeObjectURL(localFrameUrl.current)
          localFrameUrl.current = frameUrl
          setFrame(previous => ({ result, frameUrl, frames: completed, timings: [...(previous?.timings.slice(-29) ?? []), { inference: detected.prediction.timing_ms.inference, fps }] }))
          scheduleNextFrame(() => { void sendLocalFrame() })
        } catch (error) {
          if (current === epoch.current && !(error instanceof DOMException && error.name === 'AbortError')) fail(errorMessage(error))
        } finally {
          if (inferenceAbort.current === controller) inferenceAbort.current = null
        }
      }
      void sendLocalFrame()
      return
    }

    const socket = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/api/v1/stream`)
    socketRef.current = socket

    const sendFrame = async () => {
      const video = videoRef.current
      if (current !== epoch.current || socket.readyState !== WebSocket.OPEN || !video || video.paused || video.ended) {
        if (current === epoch.current) stop('paused')
        return
      }
      try {
        const frameStarted = performance.now()
        const frame = await captureFrame(video, 640, 0.8)
        const data = await blobBase64(frame)
        if (current !== epoch.current || socket.readyState !== WebSocket.OPEN) return
        pendingId = frameId++
        pendingImage = 'data:image/jpeg;base64,' + data
        sentAt = frameStarted
        socket.send(JSON.stringify({ type: 'frame', frame_id: pendingId, image_base64: data, ...thresholdsRef.current }))
        timeout.current = setTimeout(() => fail('视频帧响应超时，请检查后端后重新开始检测。'), 45_000)
      } catch (error) {
        fail(errorMessage(error))
      }
    }

    timeout.current = setTimeout(() => fail('实时连接超时，请检查后端后重试。'), 15_000)
    socket.onmessage = event => {
      if (current !== epoch.current) return
      try {
        const message = JSON.parse(event.data)
        if (message.type === 'ready') {
          if (timeout.current) clearTimeout(timeout.current)
          started = performance.now()
          setStatus('running')
          sendFrame()
          return
        }
        if (message.type === 'error') {
          fail(message.error?.message ?? '视频帧检测失败，请重新开始。')
          return
        }
        if (message.type !== 'result' || message.frame_id !== pendingId) {
          fail('实时结果的帧编号不一致，请重新开始检测。')
          return
        }
        if (timeout.current) clearTimeout(timeout.current)
        const detected = validatePrediction(message.result)
        const now = performance.now()
        const frames = ++completed
        const fps = frames * 1000 / Math.max(1, now - started)
        const result = { ...detected, client_elapsed_ms: now - sentAt }
        setFrame(previous => ({ result, frameUrl: pendingImage, frames, timings: [...(previous?.timings.slice(-29) ?? []), { inference: detected.timing_ms.inference, fps }] }))
        scheduleNextFrame(sendFrame)
      } catch (error) {
        fail(errorMessage(error))
      }
    }
    socket.onerror = () => fail('实时服务连接失败，请检查后端运行状态后重试。')
    socket.onclose = () => fail('实时连接已断开，请重新开始检测。')
  }, [client, release, revokeLocalFrame, stop, videoRef])

  useEffect(() => () => {
    release()
    revokeLocalFrame()
  }, [release, revokeLocalFrame])
  return { status, frame, error, start, stop, reset }
}
