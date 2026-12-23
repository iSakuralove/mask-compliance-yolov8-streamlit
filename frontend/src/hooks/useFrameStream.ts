import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { captureFrame } from '@/lib/media'
import { errorMessage } from '@/lib/inference'
import type { InferenceClient, Prediction, Thresholds } from '@/lib/types'

type StreamStatus = 'idle' | 'running' | 'paused' | 'error'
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

export function useFrameStream(videoRef: RefObject<HTMLVideoElement | null>, thresholds: Thresholds, client: InferenceClient | null) {
  const [status, setStatus] = useState<StreamStatus>('idle')
  const [frame, setFrame] = useState<CompletedFrame | null>(null)
  const [error, setError] = useState('')
  const epoch = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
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
    const pendingFrameRequest = videoFrameRequest.current
    videoFrameRequest.current = null
    pendingFrameRequest?.video.cancelVideoFrameCallback?.(pendingFrameRequest.id)
    inferenceAbort.current?.abort()
    inferenceAbort.current = null
    timer.current = null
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
    if (!client) {
      setStatus('error')
      setError('模型尚未准备好，请等待加载完成后开始检测。')
      return
    }
    setStatus('running')
    let completed = 0
    let started = 0
    let sentAt = 0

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
        const frame = await captureFrame(video, 640, 0.8)
        if (current !== epoch.current) return
        sentAt = frameStarted
        const detected = await client.predictFile(frame, thresholdsRef.current, controller.signal, 'video')
        if (current !== epoch.current) return
        const now = performance.now()
        completed += 1
        const fps = completed * 1000 / Math.max(1, now - started)
        const result = { ...detected, client_elapsed_ms: now - sentAt }
        const frameUrl = URL.createObjectURL(frame)
        if (localFrameUrl.current) URL.revokeObjectURL(localFrameUrl.current)
        localFrameUrl.current = frameUrl
        setFrame(previous => ({ result, frameUrl, frames: completed, timings: [...(previous?.timings.slice(-29) ?? []), { inference: detected.timing_ms.inference, fps }] }))
        scheduleNextFrame(() => { void sendLocalFrame() })
      } catch (error) {
        if (current === epoch.current && !(error instanceof DOMException && error.name === 'AbortError')) fail(errorMessage(error))
      } finally {
        if (inferenceAbort.current === controller) inferenceAbort.current = null
      }
    }
    void sendLocalFrame()

  }, [client, release, revokeLocalFrame, stop, videoRef])

  useEffect(() => () => {
    release()
    revokeLocalFrame()
  }, [release, revokeLocalFrame])
  return { status, frame, error, start, stop, reset }
}
