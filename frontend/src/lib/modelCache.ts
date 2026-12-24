import type { ModelOption } from './types'

const DB_NAME = 'aether-vision-model-cache'
const DB_VERSION = 1
const STORE_NAME = 'models'
const RUNTIME_DB_NAME = 'aether-vision-runtime-cache'
const RUNTIME_DB_VERSION = 1
const RUNTIME_STORE_NAME = 'runtimes'
const LAST_MODEL_KEY = 'aether-last-model-id'

interface CachedModelRecord {
  sha256: string
  modelId: string
  sizeBytes: number
  updatedAt: number
  blob?: Blob
  buffer?: ArrayBuffer
}

export interface RuntimeCacheDescriptor {
  filename: string
  sha256: string
  size_bytes: number
  content_type?: string
}

interface CachedRuntimeRecord {
  cacheKey: string
  filename: string
  sha256: string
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

function openDb(
  dbName: string,
  version: number,
  storeName: string,
  keyPath: string,
): Promise<IDBDatabase | null> {
  const idb = getIndexedDb()
  if (!idb) return Promise.resolve(null)
  return new Promise(resolve => {
    try {
      const request = idb.open(dbName, version)
      request.onupgradeneeded = () => {
        const db = request.result
        if (!db.objectStoreNames.contains(storeName)) {
          db.createObjectStore(storeName, { keyPath })
        }
      }
      request.onsuccess = () => {
        const db = request.result
        db.onversionchange = () => db.close()
        resolve(db)
      }
      request.onerror = () => resolve(null)
      request.onblocked = () => resolve(null)
    } catch {
      resolve(null)
    }
  })
}

async function withNamedStore<T>(
  dbName: string,
  version: number,
  storeName: string,
  keyPath: string,
  mode: IDBTransactionMode,
  fallback: T,
  operation: (store: IDBObjectStore) => Promise<T>,
): Promise<T> {
  const db = await openDb(dbName, version, storeName, keyPath)
  if (!db) return fallback
  try {
    const transaction = db.transaction(storeName, mode)
    const store = transaction.objectStore(storeName)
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

function withStore<T>(
  mode: IDBTransactionMode,
  fallback: T,
  operation: (store: IDBObjectStore) => Promise<T>,
): Promise<T> {
  return withNamedStore(DB_NAME, DB_VERSION, STORE_NAME, 'sha256', mode, fallback, operation)
}

function withRuntimeStore<T>(
  mode: IDBTransactionMode,
  fallback: T,
  operation: (store: IDBObjectStore) => Promise<T>,
): Promise<T> {
  return withNamedStore(RUNTIME_DB_NAME, RUNTIME_DB_VERSION, RUNTIME_STORE_NAME, 'cacheKey', mode, fallback, operation)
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

function runtimeCacheKey(descriptor: Pick<RuntimeCacheDescriptor, 'filename' | 'sha256'>): string {
  return `${descriptor.filename}:${descriptor.sha256}`
}

export async function deleteCachedRuntime(
  descriptor: Pick<RuntimeCacheDescriptor, 'filename' | 'sha256'>,
): Promise<void> {
  const key = runtimeCacheKey(descriptor)
  await withRuntimeStore('readwrite', undefined, async store => {
    await requestPromise(store.delete(key))
  })
}

export async function readCachedRuntime(
  descriptor: Pick<RuntimeCacheDescriptor, 'filename' | 'sha256' | 'size_bytes'>,
): Promise<ArrayBuffer | null> {
  const key = runtimeCacheKey(descriptor)
  const record = await withRuntimeStore('readonly', null as CachedRuntimeRecord | null, async store => {
    const result = await requestPromise(store.get(key))
    return (result as CachedRuntimeRecord | undefined) ?? null
  })
  if (!record) return null
  try {
    let buffer: ArrayBuffer | null = null
    if (record.blob && typeof record.blob.arrayBuffer === 'function') {
      buffer = await record.blob.arrayBuffer()
    } else if (record.buffer instanceof ArrayBuffer) {
      buffer = record.buffer.slice(0)
    }
    if (!buffer || buffer.byteLength !== descriptor.size_bytes) {
      await deleteCachedRuntime(descriptor)
      return null
    }
    return buffer
  } catch {
    await deleteCachedRuntime(descriptor)
    return null
  }
}

export async function writeCachedRuntime(
  descriptor: RuntimeCacheDescriptor,
  buffer: ArrayBuffer,
): Promise<boolean> {
  if (buffer.byteLength !== descriptor.size_bytes) return false
  const key = runtimeCacheKey(descriptor)
  const prefix = `${descriptor.filename}:`
  const record: CachedRuntimeRecord = {
    cacheKey: key,
    filename: descriptor.filename,
    sha256: descriptor.sha256,
    sizeBytes: descriptor.size_bytes,
    updatedAt: Date.now(),
    blob: typeof Blob !== 'undefined'
      ? new Blob([buffer], { type: descriptor.content_type ?? 'application/octet-stream' })
      : undefined,
    buffer: typeof Blob === 'undefined' ? buffer.slice(0) : undefined,
  }
  return withRuntimeStore('readwrite', false, async store => {
    const existingKeys = await requestPromise(store.getAllKeys())
    for (const existingKey of existingKeys) {
      if (typeof existingKey === 'string' && existingKey.startsWith(prefix) && existingKey !== key) {
        await requestPromise(store.delete(existingKey))
      }
    }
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
