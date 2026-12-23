import type { FramePrediction, Thresholds } from './types'

export async function captureFrame(video: HTMLVideoElement, maxDimension = 1280, canvas = document.createElement('canvas')): Promise<Blob> {
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
    throw new Error('画面尚未就绪，请等待摄像头或视频加载后重试。')
  }
  const scale = Math.min(1, maxDimension / Math.max(video.videoWidth, video.videoHeight))
  const width = Math.max(1, Math.round(video.videoWidth * scale))
  const height = Math.max(1, Math.round(video.videoHeight * scale))
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height
  const context = canvas.getContext('2d')
  if (!context) throw new Error('浏览器无法创建图像画布，请更换浏览器后重试。')
  context.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise((resolve, reject) => canvas.toBlob(blob => {
    if (blob) resolve(blob)
    else reject(new Error('当前画面无法编码，请重新载入输入。'))
  }, 'image/jpeg', 0.9))
}

export function encodeFrame(frame: Blob, frameId: number, thresholds: Thresholds): Blob {
  const header = new TextEncoder().encode(JSON.stringify({ type: 'frame', frame_id: frameId, ...thresholds }))
  const prefix = new ArrayBuffer(4)
  new DataView(prefix).setUint32(0, header.byteLength, false)
  return new Blob([prefix, header, frame], { type: 'application/octet-stream' })
}

export function drawFrame(target: HTMLCanvasElement, source: HTMLCanvasElement, result: FramePrediction, colors: string[]): void {
  if (source.width !== result.image_width || source.height !== result.image_height) {
    throw new Error('检测结果与提交帧的尺寸不一致，请重新开始检测。')
  }
  if (target.width !== source.width) target.width = source.width
  if (target.height !== source.height) target.height = source.height
  const context = target.getContext('2d')
  if (!context) throw new Error('浏览器无法绘制检测结果。')
  // 源画布在结果返回前保持不变，检测框始终绘制在对应的提交帧上。
  context.drawImage(source, 0, 0)
  const fontSize = Math.max(11, Math.min(26, Math.round(Math.min(target.width, target.height) * 0.032)))
  const padding = 5
  context.font = `600 ${fontSize}px "Noto Sans SC Variable", sans-serif`
  context.textBaseline = 'top'
  context.lineWidth = Math.max(2, Math.min(4, Math.min(target.width, target.height) * 0.005))
  for (const detection of result.detections) {
    const [x1, y1, x2, y2] = detection.bbox
    const color = colors[detection.class_id]
    context.strokeStyle = color
    context.strokeRect(x1, y1, x2 - x1, y2 - y1)
    const label = `${detection.label_zh} ${(detection.confidence * 100).toFixed(1)}%`
    const width = Math.min(target.width, Math.ceil(context.measureText(label).width) + padding * 2)
    const height = fontSize + padding * 2
    const left = Math.max(0, Math.min(x1, target.width - width))
    const top = Math.max(0, Math.min(y1 - height, target.height - height))
    context.fillStyle = color
    context.fillRect(left, top, width, height)
    context.fillStyle = '#ffffff'
    context.fillText(label, left + padding, top + padding, Math.max(1, width - padding * 2))
  }
}

export function downloadFrame(canvas: HTMLCanvasElement): Promise<void> {
  return new Promise((resolve, reject) => canvas.toBlob(blob => {
    if (!blob) { reject(new Error('检测图像导出失败，请重试。')); return }
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'mask_detection.png'
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
    resolve()
  }, 'image/png'))
}

export function cameraError(error: unknown): string {
  if (error instanceof DOMException) {
    const messages: Record<string, string> = {
      NotAllowedError: '摄像头访问被拒绝，请在浏览器地址栏允许摄像头权限后重试。',
      NotFoundError: '未找到可用摄像头，请连接摄像头后重试。',
      NotReadableError: '摄像头无法读取，请关闭其他占用摄像头的程序后重试。',
      OverconstrainedError: '所选摄像头不可用，请选择其他设备后重试。',
      SecurityError: '摄像头需要 HTTPS 或 localhost，请使用安全地址打开页面。',
    }
    if (messages[error.name]) return messages[error.name]
  }
  return error instanceof Error ? error.message : '摄像头启动失败，请重试。'
}

export function mediaTime(seconds: number): string {
  if (!Number.isFinite(seconds)) return '00:00'
  const rounded = Math.max(0, Math.floor(seconds))
  return `${Math.floor(rounded / 60).toString().padStart(2, '0')}:${(rounded % 60).toString().padStart(2, '0')}`
}
