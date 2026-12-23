export async function captureFrame(video: HTMLVideoElement, maxDimension = 1280, quality = 0.9): Promise<Blob> {
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
    throw new Error('画面尚未就绪，请等待摄像头或视频加载后重试。')
  }
  const scale = Math.min(1, maxDimension / Math.max(video.videoWidth, video.videoHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale))
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale))
  const context = canvas.getContext('2d')
  if (!context) throw new Error('浏览器无法创建图像画布，请更换浏览器后重试。')
  context.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise((resolve, reject) => canvas.toBlob(blob => {
    if (blob) resolve(blob)
    else reject(new Error('当前画面无法编码，请重新载入输入。'))
  }, 'image/jpeg', quality))
}

export function blobBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result).split(',')[1])
    reader.onerror = () => reject(new Error('视频帧读取失败，请重新启动检测。'))
    reader.readAsDataURL(blob)
  })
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
