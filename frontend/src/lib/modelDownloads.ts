import type { BrowserLoadProgress, BrowserLoadProgressHandler } from './browserInference'
import type { ModelOption } from './types'

export type SiteModelDownloadStatus = 'downloading' | 'ready' | 'error'

export interface SiteModelDownloadSnapshot {
  sha256: string
  modelId: string
  status: SiteModelDownloadStatus
  progress: BrowserLoadProgress | null
  cached: boolean
  fromCache: boolean
  error: string
}

export interface SiteModelDownloadResult {
  buffer: ArrayBuffer
  fromCache: boolean
  cached: boolean
}

export interface SiteModelDownloadDeps {
  readCachedModel: (profile: Pick<ModelOption, 'sha256' | 'size_bytes'>) => Promise<ArrayBuffer | null>
  writeCachedModel: (profile: Pick<ModelOption, 'model_id' | 'sha256' | 'size_bytes'>, buffer: ArrayBuffer) => Promise<boolean>
  deleteCachedModel: (sha256: string) => Promise<void>
  fetchModelBuffer: (
    url: string,
    expectedBytes: number | undefined,
    onChunk?: (loadedBytes: number, totalBytes: number | undefined) => void,
  ) => Promise<ArrayBuffer>
  sha256: (buffer: ArrayBuffer) => Promise<string>
  formatError: (error: unknown) => string
  createUnverifiedError: (message: string) => Error
}

type DownloadOutcome =
  | { ok: true; result: SiteModelDownloadResult }
  | { ok: false; error: unknown }

interface ActiveDownloadTask {
  sha256: string
  progress: BrowserLoadProgress | null
  progressListeners: Set<BrowserLoadProgressHandler>
  promise: Promise<DownloadOutcome>
}

function createAbortError(): DOMException {
  return new DOMException('The operation was aborted.', 'AbortError')
}

function raceWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) return Promise.reject(createAbortError())
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(createAbortError())
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      value => {
        signal.removeEventListener('abort', onAbort)
        resolve(value)
      },
      error => {
        signal.removeEventListener('abort', onAbort)
        reject(error)
      },
    )
  })
}

// 管理网站模型的独立后台下载任务，避免切换模型时中止已有下载或丢失状态。
export class SiteModelDownloadManager {
  private readonly deps: SiteModelDownloadDeps
  private readonly activeTasks = new Map<string, ActiveDownloadTask>()
  private readonly memoryFallbackBuffers = new Map<string, ArrayBuffer>()
  private snapshots = new Map<string, SiteModelDownloadSnapshot>()
  private readonly listeners = new Set<() => void>()

  constructor(deps: SiteModelDownloadDeps) {
    this.deps = deps
  }

  getSnapshots = (): ReadonlyMap<string, SiteModelDownloadSnapshot> => {
    return this.snapshots
  }

  getSnapshot(sha256: string): SiteModelDownloadSnapshot | undefined {
    return this.snapshots.get(sha256)
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  isDownloading(sha256: string): boolean {
    return this.activeTasks.has(sha256)
  }

  getMemoryBuffer(profile: Pick<ModelOption, 'sha256' | 'size_bytes'>): ArrayBuffer | null {
    const buffer = this.memoryFallbackBuffers.get(profile.sha256)
    if (!buffer) return null
    if (buffer.byteLength !== profile.size_bytes) {
      this.memoryFallbackBuffers.delete(profile.sha256)
      return null
    }
    return buffer
  }

  invalidate(sha256: string): void {
    const hadMemory = this.memoryFallbackBuffers.delete(sha256)
    const canDeleteSnapshot = !this.activeTasks.has(sha256) && this.snapshots.has(sha256)
    if (!hadMemory && !canDeleteSnapshot) return
    if (canDeleteSnapshot) {
      const next = new Map(this.snapshots)
      next.delete(sha256)
      this.snapshots = next
    }
    this.notify()
  }

  startDownload(profile: ModelOption): void {
    if (this.activeTasks.has(profile.sha256)) return

    const fallback = this.getMemoryBuffer(profile)
    if (fallback) {
      this.setSnapshot(profile.sha256, {
        sha256: profile.sha256,
        modelId: profile.model_id,
        status: 'ready',
        progress: null,
        cached: false,
        fromCache: true,
        error: '',
      })
      return
    }

    const initialProgress: BrowserLoadProgress = {
      stage: 'downloading_model',
      fromCache: false,
      loadedBytes: 0,
      totalBytes: profile.size_bytes,
    }
    const task: ActiveDownloadTask = {
      sha256: profile.sha256,
      progress: initialProgress,
      progressListeners: new Set(),
      promise: Promise.resolve({ ok: false, error: new Error('uninitialized') }),
    }
    this.activeTasks.set(profile.sha256, task)
    this.setSnapshot(profile.sha256, {
      sha256: profile.sha256,
      modelId: profile.model_id,
      status: 'downloading',
      progress: initialProgress,
      cached: false,
      fromCache: false,
      error: '',
    })

    task.promise = this.runDownload(profile, task)
  }

  async awaitActiveDownload(
    sha256: string,
    signal?: AbortSignal,
    onProgress?: BrowserLoadProgressHandler,
  ): Promise<SiteModelDownloadResult | null> {
    const task = this.activeTasks.get(sha256)
    if (!task) return null
    if (signal?.aborted) throw createAbortError()

    if (onProgress) {
      task.progressListeners.add(onProgress)
      if (task.progress) {
        onProgress(task.progress)
      }
    }
    try {
      const outcome = await raceWithAbort(task.promise, signal)
      if (!outcome.ok) throw outcome.error
      return outcome.result
    } finally {
      if (onProgress) {
        task.progressListeners.delete(onProgress)
      }
    }
  }

  private async runDownload(profile: ModelOption, task: ActiveDownloadTask): Promise<DownloadOutcome> {
    const emitProgress = (progress: BrowserLoadProgress) => {
      if (this.activeTasks.get(profile.sha256) !== task) return
      task.progress = progress
      this.setSnapshot(profile.sha256, {
        sha256: profile.sha256,
        modelId: profile.model_id,
        status: 'downloading',
        progress,
        cached: false,
        fromCache: progress.fromCache,
        error: '',
      })
      for (const listener of task.progressListeners) {
        listener(progress)
      }
    }

    try {
      let buffer: ArrayBuffer | null = null
      let fromCache = false
      let cached = false

      const cachedBuffer = await this.deps.readCachedModel(profile)
      if (cachedBuffer) {
        emitProgress({ stage: 'verifying_cache', fromCache: true, totalBytes: profile.size_bytes })
        const cachedDigest = await this.deps.sha256(cachedBuffer)
        if (cachedDigest === profile.sha256 && cachedBuffer.byteLength === profile.size_bytes) {
          buffer = cachedBuffer
          fromCache = true
          cached = true
        } else {
          await this.deps.deleteCachedModel(profile.sha256)
        }
      }

      if (!buffer) {
        buffer = await this.deps.fetchModelBuffer(
          profile.weights_url,
          profile.size_bytes,
          (loadedBytes, totalBytes) => {
            emitProgress({ stage: 'downloading_model', fromCache: false, loadedBytes, totalBytes })
          },
        )
        emitProgress({ stage: 'verifying_model', fromCache: false, totalBytes: profile.size_bytes })
        const digest = await this.deps.sha256(buffer)
        if (digest !== profile.sha256) {
          throw this.deps.createUnverifiedError('模型文件 SHA-256 与登记信息不一致，已停止浏览器加载。')
        }
        if (buffer.byteLength !== profile.size_bytes) {
          throw this.deps.createUnverifiedError('模型文件大小与登记信息不一致，已停止浏览器加载。')
        }
        emitProgress({ stage: 'saving_cache', fromCache: false, totalBytes: profile.size_bytes })
        cached = await this.deps.writeCachedModel(profile, buffer)
        // IndexedDB 不可用时保留当前标签页内存副本，避免切换模型后丢失已下载权重。
        if (!cached) {
          this.memoryFallbackBuffers.set(profile.sha256, buffer)
        }
      }

      if (this.activeTasks.get(profile.sha256) === task) {
        this.activeTasks.delete(profile.sha256)
      }
      this.setSnapshot(profile.sha256, {
        sha256: profile.sha256,
        modelId: profile.model_id,
        status: 'ready',
        progress: null,
        cached,
        fromCache,
        error: '',
      })
      return { ok: true, result: { buffer, fromCache, cached } }
    } catch (error) {
      if (this.activeTasks.get(profile.sha256) === task) {
        this.activeTasks.delete(profile.sha256)
      }
      this.setSnapshot(profile.sha256, {
        sha256: profile.sha256,
        modelId: profile.model_id,
        status: 'error',
        progress: null,
        cached: false,
        fromCache: false,
        error: this.deps.formatError(error),
      })
      return { ok: false, error }
    }
  }

  private setSnapshot(sha256: string, snapshot: SiteModelDownloadSnapshot): void {
    const next = new Map(this.snapshots)
    next.set(sha256, snapshot)
    this.snapshots = next
    this.notify()
  }

  private notify(): void {
    for (const listener of this.listeners) {
      listener()
    }
  }
}
