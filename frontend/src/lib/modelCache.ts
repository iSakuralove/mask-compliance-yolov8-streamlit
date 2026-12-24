import type { ModelOption } from './types'

const DB_NAME = 'aether-vision-model-cache'
const DB_VERSION = 1
const STORE_NAME = 'models'
const LAST_MODEL_KEY = 'aether-last-model-id'

interface CachedModelRecord {
  sha256: string
  modelId: string
  sizeBytes: number
  updatedAt: number
  blob?: Blob
  buffer?: ArrayBuffer
}

function getIndexedDb(): IDBFactory | null {
  try {
    return globalThis.indexedDB ?? null
  } catch {
    return null
  }
}

function openCacheDb(): Promise<IDBDatabase | null> {
  const idb = getIndexedDb()
  if (!idb) return Promise.resolve(null)
  return new Promise(resolve => {
    try {
      const request = idb.open(DB_NAME, DB_VERSION)
      request.onupgradeneeded = () => {
        const db = request.result
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'sha256' })
        }
      }
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => resolve(null)
      request.onblocked = () => resolve(null)
    } catch {
      resolve(null)
    }
  })
}

async function withStore<T>(
  mode: IDBTransactionMode,
  fallback: T,
  operation: (store: IDBObjectStore) => Promise<T>,
): Promise<T> {
  const db = await openCacheDb()
  if (!db) return fallback
  try {
    const transaction = db.transaction(STORE_NAME, mode)
    const store = transaction.objectStore(STORE_NAME)
    const completed = mode === 'readwrite'
      ? new Promise<void>((resolve, reject) => {
          transaction.oncomplete = () => resolve()
          transaction.onerror = () => reject(transaction.error)
          transaction.onabort = () => reject(transaction.error ?? new Error('Transaction aborted'))
        })
      : null
    const result = await operation(store)
    if (completed) await completed
    return result
  } catch {
    return fallback
  } finally {
    db.close()
  }
}

function requestPromise<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

export async function listCachedModelDigests(): Promise<Set<string>> {
  const keys = await withStore('readonly', [] as IDBValidKey[], store => requestPromise(store.getAllKeys()))
  const digests = new Set<string>()
  for (const key of keys) {
    if (typeof key === 'string' && /^[a-f0-9]{64}$/.test(key)) {
      digests.add(key)
    }
  }
  return digests
}

export async function deleteCachedModel(sha256: string): Promise<void> {
  await withStore('readwrite', undefined, async store => {
    await requestPromise(store.delete(sha256))
  })
}

export async function readCachedModel(
  profile: Pick<ModelOption, 'sha256' | 'size_bytes'>,
): Promise<ArrayBuffer | null> {
  const record = await withStore('readonly', null as CachedModelRecord | null, async store => {
    const result = await requestPromise(store.get(profile.sha256))
    return (result as CachedModelRecord | undefined) ?? null
  })
  if (!record) return null
  try {
    let buffer: ArrayBuffer | null = null
    if (record.blob && typeof record.blob.arrayBuffer === 'function') {
      buffer = await record.blob.arrayBuffer()
    } else if (record.buffer instanceof ArrayBuffer) {
      buffer = record.buffer.slice(0)
    }
    if (!buffer || buffer.byteLength !== profile.size_bytes) {
      await deleteCachedModel(profile.sha256)
      return null
    }
    return buffer
  } catch {
    await deleteCachedModel(profile.sha256)
    return null
  }
}

export async function writeCachedModel(
  profile: Pick<ModelOption, 'model_id' | 'sha256' | 'size_bytes'>,
  buffer: ArrayBuffer,
): Promise<boolean> {
  if (buffer.byteLength !== profile.size_bytes) return false
  const record: CachedModelRecord = {
    sha256: profile.sha256,
    modelId: profile.model_id,
    sizeBytes: profile.size_bytes,
    updatedAt: Date.now(),
    blob: typeof Blob !== 'undefined'
      ? new Blob([buffer], { type: 'application/octet-stream' })
      : undefined,
    buffer: typeof Blob === 'undefined' ? buffer.slice(0) : undefined,
  }
  return withStore('readwrite', false, async store => {
    await requestPromise(store.put(record))
    return true
  })
}

export function readLastModelId(): string | null {
  try {
    return globalThis.localStorage?.getItem(LAST_MODEL_KEY) ?? null
  } catch {
    return null
  }
}

export function writeLastModelId(modelId: string): void {
  try {
    globalThis.localStorage?.setItem(LAST_MODEL_KEY, modelId)
  } catch {}
}
