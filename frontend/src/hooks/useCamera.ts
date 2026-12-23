import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { cameraError } from '@/lib/media'

export function useCamera(videoRef: RefObject<HTMLVideoElement | null>) {
  const streamRef = useRef<MediaStream | null>(null)
  const generation = useRef(0)
  const [status, setStatus] = useState<'idle' | 'requesting' | 'ready' | 'error'>('idle')
  const [error, setError] = useState('')
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [deviceId, setDeviceId] = useState('')

  const release = useCallback(() => {
    generation.current += 1
    streamRef.current?.getTracks().forEach(track => { track.onended = null; track.stop() })
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
  }, [videoRef])

  const stop = useCallback(() => {
    release()
    setStatus('idle')
    setError('')
  }, [release])

  const start = useCallback(async (selectedId = '') => {
    release()
    const current = generation.current
    setStatus('requesting')
    setError('')
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('摄像头需要 HTTPS 或 localhost，并使用支持 getUserMedia 的浏览器。')
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          width: { ideal: 1280 }, height: { ideal: 720 },
          ...(selectedId ? { deviceId: { exact: selectedId } } : { facingMode: 'user' }),
        },
      })
      if (current !== generation.current || !videoRef.current) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      streamRef.current = stream
      videoRef.current.srcObject = stream
      await videoRef.current.play()
      if (current !== generation.current) return
      const track = stream.getVideoTracks()[0]
      track.onended = () => { release(); setStatus('error'); setError('摄像头已断开，请重新连接后启用。') }
      setDeviceId(track.getSettings().deviceId ?? selectedId)
      setStatus('ready')
      const available = await navigator.mediaDevices.enumerateDevices()
      if (current === generation.current) setDevices(available.filter(device => device.kind === 'videoinput'))
    } catch (error) {
      if (current !== generation.current) return
      release()
      setError(cameraError(error))
      setStatus('error')
    }
  }, [release, videoRef])

  useEffect(() => release, [release])
  return { status, error, devices, deviceId, start, stop }
}
