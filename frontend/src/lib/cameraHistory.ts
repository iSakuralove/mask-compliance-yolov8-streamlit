import type { EncodedImage, Prediction, Summary, Thresholds } from './types'

const DB_NAME = 'aether-vision-camera-history'
const RECORDS = 'records'
const PHOTOS = 'photos'

export interface CameraRecord {
  id: string
  capturedAt: number
  modelId: string
  modelLabel: string
  parameters: Thresholds
  status: 'detecting' | 'completed' | 'failed' | 'interrupted'
  summary: Summary | null
  error: string
  thumbnail: Blob
}

interface StoredImage {
  blob: Blob
  filename: string
}

export interface CameraPhoto {
  id: string
  frame: Blob
  result: Omit<Prediction, 'original' | 'annotation'> | null
  original: StoredImage | null
  annotation: StoredImage | null
}

export interface CameraEntry {
  record: CameraRecord
  photo: CameraPhoto
}

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (!globalThis.indexedDB) {
      reject(new Error('浏览器未提供本地存储，请下载检测结果备份。'))
      return
    }
    const request = globalThis.indexedDB.open(DB_NAME, 1)
    let blocked = false
    request.onupgradeneeded = () => {
      for (const name of [RECORDS, PHOTOS]) {
        if (!request.result.objectStoreNames.contains(name)) request.result.createObjectStore(name, { keyPath: 'id' })
      }
    }
    request.onsuccess = () => {
      if (blocked) { request.result.close(); return }
      request.result.onversionchange = () => request.result.close()
      resolve(request.result)
    }
    request.onerror = () => reject(request.error)
    request.onblocked = () => {
      blocked = true
      reject(new Error('拍照记录被其他页面占用，请关闭其他页面后重试。'))
    }
  })
}

async function transaction<T>(mode: IDBTransactionMode, run: (tx: IDBTransaction) => () => T): Promise<T> {
  const db = await openDatabase()
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction([RECORDS, PHOTOS], mode)
      let result: () => T
      // SAFE: 记录和图片一起提交；请求成功不代表整个事务保存成功。
      tx.oncomplete = () => resolve(result())
      tx.onabort = () => reject(tx.error ?? new Error('本地存储事务已取消。'))
      tx.onerror = () => reject(tx.error ?? new Error('无法访问本地拍照记录。'))
      try { result = run(tx) } catch (error) { tx.abort(); reject(error) }
    })
  } finally {
    db.close()
  }
}

export async function listCameraRecords(): Promise<CameraRecord[]> {
  return transaction('readonly', tx => {
    const request = tx.objectStore(RECORDS).getAll()
    return () => (request.result as CameraRecord[]).sort((a, b) => b.capturedAt - a.capturedAt)
  })
}

export async function readCameraPhoto(id: string): Promise<CameraPhoto | null> {
  return transaction('readonly', tx => {
    const request = tx.objectStore(PHOTOS).get(id)
    return () => (request.result as CameraPhoto | undefined) ?? null
  })
}

export async function saveCameraEntry({ record, photo }: CameraEntry): Promise<void> {
  if (record.id !== photo.id) throw new Error('拍照记录与照片不匹配。')
  return transaction('readwrite', tx => {
    tx.objectStore(RECORDS).put(record)
    tx.objectStore(PHOTOS).put(photo)
    return () => undefined
  })
}

export async function deleteCameraRecord(id: string): Promise<void> {
  return transaction('readwrite', tx => {
    tx.objectStore(RECORDS).delete(id)
    tx.objectStore(PHOTOS).delete(id)
    return () => undefined
  })
}

export async function clearCameraRecords(): Promise<void> {
  return transaction('readwrite', tx => {
    tx.objectStore(RECORDS).clear()
    tx.objectStore(PHOTOS).clear()
    return () => undefined
  })
}

export async function cameraThumbnail(frame: Blob): Promise<Blob> {
  const bitmap = await createImageBitmap(frame)
  try {
    const canvas = document.createElement('canvas')
    const scale = Math.min(1, 192 / Math.max(bitmap.width, bitmap.height))
    canvas.width = Math.max(1, Math.round(bitmap.width * scale))
    canvas.height = Math.max(1, Math.round(bitmap.height * scale))
    const context = canvas.getContext('2d')
    if (!context) throw new Error('无法生成拍照缩略图。')
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    return await new Promise<Blob>((resolve, reject) => canvas.toBlob(blob => {
      if (blob) resolve(blob)
      else reject(new Error('无法保存拍照缩略图。'))
    }, 'image/jpeg', 0.75))
  } finally {
    bitmap.close()
  }
}

function storeImage(image: EncodedImage | null): StoredImage | null {
  if (!image) return null
  const bytes = Uint8Array.from(atob(image.data_url.split(',')[1]), character => character.charCodeAt(0))
  return { blob: new Blob([bytes], { type: image.mime_type }), filename: image.filename }
}

export function completedCameraPhoto(photo: CameraPhoto, prediction: Prediction): CameraPhoto {
  const { original, annotation, ...result } = prediction
  return { ...photo, result, original: storeImage(original), annotation: storeImage(annotation) }
}

export function cameraStorageMessage(error: unknown): string {
  if (error instanceof DOMException && error.name === 'QuotaExceededError') return '本地存储空间不足，请下载结果备份或删除不需要的拍照记录。'
  return error instanceof Error ? error.message : '无法访问本地拍照记录，请下载结果备份。'
}
