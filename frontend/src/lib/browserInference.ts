import { InferenceError, validatePrediction } from './inference'
import { staticUrl } from './catalog'
import { CLASSES } from './classes'
import {
  deleteCachedModel,
  deleteCachedRuntime,
  readCachedModel,
  readCachedRuntime,
  writeCachedModel,
  writeCachedRuntime,
  type RuntimeCacheDescriptor,
} from './modelCache'
import {
  SiteModelDownloadManager,
  type SiteModelDownloadSnapshot,
} from './modelDownloads'
import type {
  BrowserExecutionProvider,
  Detection,
  EncodedImage,
  InferenceSource,
  ModelInfo,
  ModelOption,
  Prediction,
  Sample,
  Thresholds,
} from './types'

const MAX_IMAGE_PIXELS = 25_000_000
const MAX_DETECTIONS = 300
const DOWNLOAD_IDLE_TIMEOUT_MS = 45_000
const ORT_INIT_TIMEOUT_MS = 60_000
const PROGRESS_INTERVAL_MS = 80

type ModelSource =
  | { kind: 'url'; url: string; allowNetwork?: boolean }
  | { kind: 'local'; file: File }

type OrtModule = typeof import('onnxruntime-web')
type OrtRuntimeFlavor = 'webgpu' | 'wasm'

export type BrowserLoadStage =
  | 'reading_cache'
  | 'verifying_cache'
  | 'downloading_model'
  | 'verifying_model'
  | 'saving_cache'
  | 'loading_runtime'
  | 'downloading_runtime'
  | 'initializing_session'
  | 'warming_up'

export interface BrowserLoadProgress {
  stage: BrowserLoadStage
  fromCache: boolean
  loadedBytes?: number
  totalBytes?: number
  provider?: BrowserExecutionProvider
}

export type BrowserLoadProgressHandler = (progress: BrowserLoadProgress) => void

interface Candidate {
  rawClassId: number
  confidence: number
  bbox: [number, number, number, number]
}

interface BrowserRuntime {
  provider: BrowserExecutionProvider
  model: ModelInfo
  fromCache: boolean
  cached: boolean
}

interface ReadyRuntime {
  session: import('onnxruntime-web').InferenceSession
  ort: OrtModule
  provider: BrowserExecutionProvider
}

interface PreparedInput {
  input: Float32Array
  scale: number
  padX: number
  padY: number
}

interface PreparedOrtRuntime {
  ort: OrtModule
  flavor: OrtRuntimeFlavor
  fromCache: boolean
  wasmDescriptor: RuntimeCacheDescriptor | null
  mjsDescriptor: RuntimeCacheDescriptor | null
}

interface RuntimeProgressSnapshot {
  stage: 'loading_runtime' | 'downloading_runtime'
  fromCache?: boolean
  loadedBytes?: number
  totalBytes?: number
}

let ortOperationQueue: Promise<void> = Promise.resolve()
let ortInitialized = false
let cachedOrtModule: OrtModule | null = null
let cachedOrtFlavor: OrtRuntimeFlavor | null = null
let cachedWebGpuAvailable: boolean | null = null
let preparedOrtRuntime: PreparedOrtRuntime | null = null
let activeRuntimePrep: Promise<PreparedOrtRuntime> | null = null
let activeMjsBlobUrl: string | null = null
let lastRuntimeProgress: RuntimeProgressSnapshot | null = null
const runtimeProgressListeners = new Set<(snapshot: RuntimeProgressSnapshot) => void>()

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

function abortError(): DOMException {
  return new DOMException('The operation was aborted.', 'AbortError')
}

function yieldToUi(): Promise<void> {
  return new Promise(resolve => {
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => setTimeout(resolve, 0))
    } else {
      setTimeout(resolve, 0)
    }
  })
}

/** 串行化所有 ORT 会话创建、预热、推理与释放，避免并发进入 Asyncify 导致主线程死锁。 */
async function runExclusiveOrt<T>(task: () => Promise<T>): Promise<T> {
  const previous = ortOperationQueue
  let release!: () => void
  ortOperationQueue = new Promise<void>(resolve => {
    release = resolve
  })
  await previous
  try {
    return await task()
  } finally {
    release()
  }
}

function raceWithAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(abortError())
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(abortError())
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

function requestId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `browser-${Date.now()}-${Math.random().toString(16).slice(2)}`
}

function errorText(error: unknown): string {
  if (error instanceof InferenceError) return error.message
  if (error instanceof Error) return error.message
  return '浏览器本地推理失败，请重试。'
}

async function sha256(buffer: ArrayBuffer): Promise<string> {
  if (!globalThis.crypto?.subtle) {
    throw new InferenceError('浏览器本地模型校验需要 HTTPS 或 localhost。', 'browser_secure_context_required')
  }
  const digest = await globalThis.crypto.subtle.digest('SHA-256', buffer)
  return Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, '0')).join('')
}

async function fetchBufferWithProgress(
  url: string,
  expectedBytes: number | undefined,
  signal: AbortSignal | undefined,
  unavailableMessage: string,
  unavailableCode: string,
  onChunk?: (loadedBytes: number, totalBytes: number | undefined) => void,
  timeoutMessage = '资源下载超时，请检查网络连接后重试。',
): Promise<ArrayBuffer> {
  const controller = new AbortController()
  let timedOut = false
  let idleTimer: ReturnType<typeof setTimeout> | null = null
  const resetTimer = () => {
    if (idleTimer !== null) clearTimeout(idleTimer)
    idleTimer = setTimeout(() => {
      timedOut = true
      controller.abort()
    }, DOWNLOAD_IDLE_TIMEOUT_MS)
  }
  const forwardAbort = () => controller.abort()
  if (signal) {
    if (signal.aborted) throw abortError()
    signal.addEventListener('abort', forwardAbort, { once: true })
  }
  resetTimer()
  try {
    const response = await fetch(url, { signal: controller.signal })
    if (!response.ok) {
      throw new InferenceError(unavailableMessage, unavailableCode)
    }
    const headerLength = Number(response.headers.get('content-length') ?? '')
    const totalBytes = Number.isFinite(headerLength) && headerLength > 0 ? headerLength : expectedBytes
    if (!response.body || typeof response.body.getReader !== 'function') {
      const buffer = await response.arrayBuffer()
      onChunk?.(buffer.byteLength, totalBytes ?? buffer.byteLength)
      return buffer
    }
    const reader = response.body.getReader()
    const chunks: Uint8Array[] = []
    let loadedBytes = 0
    let lastEmit = 0
    onChunk?.(0, totalBytes)
    try {
      while (true) {
        resetTimer()
        const { done, value } = await reader.read()
        if (done) break
        if (!value || value.byteLength === 0) continue
        chunks.push(value)
        loadedBytes += value.byteLength
        const now = performance.now()
        if (now - lastEmit >= PROGRESS_INTERVAL_MS) {
          lastEmit = now
          onChunk?.(loadedBytes, totalBytes)
        }
      }
    } finally {
      reader.releaseLock()
    }
    onChunk?.(loadedBytes, totalBytes ?? loadedBytes)
    const merged = new Uint8Array(loadedBytes)
    let offset = 0
    for (const chunk of chunks) {
      merged.set(chunk, offset)
      offset += chunk.byteLength
    }
    return merged.buffer
  } catch (error) {
    if (timedOut) {
      throw new InferenceError(timeoutMessage, 'browser_download_timeout')
    }
    if (signal?.aborted || isAbortError(error)) {
      throw abortError()
    }
    if (error instanceof InferenceError) throw error
    throw new InferenceError(unavailableMessage, unavailableCode)
  } finally {
    if (idleTimer !== null) clearTimeout(idleTimer)
    signal?.removeEventListener('abort', forwardAbort)
  }
}

const siteModelDownloads = new SiteModelDownloadManager({
  readCachedModel,
  writeCachedModel,
  deleteCachedModel,
  fetchModelBuffer: (url, expectedBytes, onChunk) => fetchBufferWithProgress(
    url,
    expectedBytes,
    undefined,
    '网站模型文件读取失败，请检查资源地址后重试。',
    'browser_model_unavailable',
    onChunk,
    '模型文件下载超时，请检查网络连接后重试。',
  ),
  sha256,
  formatError: errorText,
  createUnverifiedError: message => new InferenceError(message, 'browser_model_unverified'),
})

export type { SiteModelDownloadSnapshot }

export function startSiteModelDownload(profile: ModelOption): void {
  siteModelDownloads.startDownload(profile)
}

export function subscribeSiteModelDownloads(listener: () => void): () => void {
  return siteModelDownloads.subscribe(listener)
}

export function getSiteModelDownloadSnapshots(): ReadonlyMap<string, SiteModelDownloadSnapshot> {
  return siteModelDownloads.getSnapshots()
}

export function invalidateSiteModelDownload(sha256Digest: string): void {
  siteModelDownloads.invalidate(sha256Digest)
}

export async function identifyLocalModel(file: File, models: ModelOption[]): Promise<ModelOption> {
  if (!file.name.toLowerCase().endsWith('.onnx') || file.size === 0) {
    throw new InferenceError('请选择有效的 ONNX 模型文件。', 'invalid_browser_model')
  }
  const buffer = await file.arrayBuffer()
  const digest = await sha256(buffer)
  const profile = models.find(model => model.model_format === 'onnx' && model.sha256 === digest)
  if (profile) return profile

  // 新导出的本地模型可能尚未登记到静态目录。它仍必须沿用项目的三分类语义，
  // 具体的输入输出形状会在 BrowserInferenceClient.load() 中通过 ONNX Runtime 再校验。
  const contractProfile = models.find(model => model.model_format === 'onnx'
    && model.input_size === 640
    && model.class_count === CLASSES.length
    && model.classes.every((item, index) => item.id === index
      && item.name === CLASSES[index].name
      && item.semantic_id === CLASSES[index].id))
  if (!contractProfile) {
    throw new InferenceError('本地模型未匹配已登记的三分类契约，请先把模型加入模型目录。', 'browser_model_unverified')
  }
  return {
    ...contractProfile,
    model_id: `local_${digest.slice(0, 16)}`,
    label: `本地兼容模型 · ${file.name}`,
    short_label: file.name,
    description: '未登记到网站目录的本地 ONNX 模型，按项目三分类和 640 输入契约校验。',
    weights_filename: file.name,
    weights_url: '',
    size_bytes: buffer.byteLength,
    sha256: digest,
    recommended: false,
  }
}

function browserModelInfo(profile: ModelOption, provider: BrowserExecutionProvider): ModelInfo {
  const rawClassNames = Object.fromEntries(profile.classes.map(item => [String(item.id), item.name]))
  const semanticNames = Object.fromEntries(CLASSES.map(item => [String(item.id), item.name]))
  return {
    model_id: profile.model_id,
    display_name: profile.label,
    engine: 'ONNX Runtime Web',
    class_count: profile.class_count,
    contract_id: profile.model_id,
    weights_path: profile.weights_filename,
    sha256: profile.sha256,
    task: 'detect',
    model_format: 'onnx',
    input_shape: [1, 3, profile.input_size, profile.input_size],
    device: provider,
    device_name: provider === 'webgpu' ? '浏览器 WebGPU' : '浏览器 WASM CPU',
    class_names: semanticNames,
    raw_class_names: rawClassNames,
  }
}

function supportsWebGpu(): boolean {
  if (!globalThis.isSecureContext) return false
  const navigatorWithGpu = globalThis.navigator as Navigator & { gpu?: unknown }
  return Boolean(navigatorWithGpu.gpu)
}

async function detectWebGpuAvailable(): Promise<boolean> {
  if (cachedWebGpuAvailable !== null) return cachedWebGpuAvailable
  if (!supportsWebGpu()) {
    cachedWebGpuAvailable = false
    return false
  }
  try {
    const navigatorWithGpu = globalThis.navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown> }
    }
    cachedWebGpuAvailable = Boolean(await navigatorWithGpu.gpu?.requestAdapter())
  } catch {
    cachedWebGpuAvailable = false
  }
  return cachedWebGpuAvailable
}

function emitRuntimeProgress(snapshot: RuntimeProgressSnapshot): void {
  lastRuntimeProgress = snapshot
  for (const listener of runtimeProgressListeners) {
    listener(snapshot)
  }
}

function runtimeAssetDescriptor(filename: string, contentType: string): RuntimeCacheDescriptor | null {
  const assets = import.meta.env.VITE_ORT_RUNTIME_ASSETS
  const meta = assets?.[filename]
  if (!meta || !/^[a-f0-9]{64}$/.test(meta.sha256) || !Number.isSafeInteger(meta.size_bytes) || meta.size_bytes <= 0) {
    return null
  }
  return {
    filename,
    sha256: meta.sha256,
    size_bytes: meta.size_bytes,
    content_type: contentType,
  }
}

function releaseTemporaryRuntimeAssets(ort: OrtModule): void {
  ort.env.wasm.wasmBinary = undefined
  if (activeMjsBlobUrl) {
    URL.revokeObjectURL(activeMjsBlobUrl)
    activeMjsBlobUrl = null
  }
}

async function fetchAndCacheRuntimeAsset(
  runtimeBaseUrl: string,
  descriptor: RuntimeCacheDescriptor,
  reportProgress: boolean,
): Promise<{ buffer: ArrayBuffer; fromCache: boolean }> {
  const cached = await readCachedRuntime(descriptor)
  if (cached) {
    return { buffer: cached, fromCache: true }
  }
  const loadAsset = async (): Promise<{ buffer: ArrayBuffer; fromCache: boolean }> => {
    // 多个标签页可能同时启动。拿到锁后再次读取，前一个标签页已写入时直接复用。
    const lockedCache = await readCachedRuntime(descriptor)
    if (lockedCache) {
      return { buffer: lockedCache, fromCache: true }
    }

    const assetUrl = new URL(descriptor.filename, runtimeBaseUrl).href
    let buffer: ArrayBuffer | null = null
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        buffer = await fetchBufferWithProgress(
          assetUrl,
          descriptor.size_bytes,
          undefined,
          '浏览器推理引擎文件读取失败，请检查网络连接后重试。',
          'browser_runtime_unavailable',
          reportProgress
            ? (loadedBytes, totalBytes) => {
                emitRuntimeProgress({ stage: 'downloading_runtime', loadedBytes, totalBytes })
              }
            : undefined,
          '浏览器推理引擎下载超时，请检查网络连接后重试。',
        )
        break
      } catch (error) {
        const retryable = error instanceof InferenceError
          && (error.code === 'browser_download_timeout' || error.code === 'browser_runtime_unavailable')
        if (attempt === 0 && retryable) continue
        throw error
      }
    }
    if (!buffer) {
      throw new InferenceError('浏览器推理引擎文件读取失败，请检查网络连接后重试。', 'browser_runtime_unavailable')
    }
    if (buffer.byteLength !== descriptor.size_bytes) {
      throw new InferenceError('浏览器推理引擎文件大小校验失败，请重试。', 'browser_runtime_unverified')
    }
    if (globalThis.crypto?.subtle) {
      const digest = await sha256(buffer)
      if (digest !== descriptor.sha256) {
        throw new InferenceError('浏览器推理引擎文件完整性校验失败，请重试。', 'browser_runtime_unverified')
      }
    }
    await writeCachedRuntime(descriptor, buffer)
    return { buffer, fromCache: false }
  }

  const navigatorWithLocks = globalThis.navigator as Navigator & {
    locks?: {
      request<T>(name: string, callback: () => Promise<T>): Promise<T>
    }
  }
  const locks = navigatorWithLocks.locks
  if (!locks) return loadAsset()
  return locks.request(
    `aether-vision-runtime:${descriptor.filename}:${descriptor.sha256}`,
    loadAsset,
  )
}

async function prepareOrtRuntimeOnce(): Promise<PreparedOrtRuntime> {
  const webGpuAvailable = await detectWebGpuAvailable()
  const flavor: OrtRuntimeFlavor = webGpuAvailable ? 'webgpu' : 'wasm'
  const ort: OrtModule = flavor === 'webgpu'
    ? await import('onnxruntime-web/webgpu')
    : await import('onnxruntime-web/wasm')
  const runtimeBaseUrl = staticUrl(import.meta.env.VITE_ORT_RUNTIME_BASE_URL)
  const numThreads = globalThis.crossOriginIsolated
    ? Math.min(4, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2)))
    : 1
  const wasmFilename = flavor === 'webgpu'
    ? 'ort-wasm-simd-threaded.asyncify.wasm'
    : 'ort-wasm-simd-threaded.wasm'
  const mjsFilename = flavor === 'webgpu'
    ? 'ort-wasm-simd-threaded.asyncify.mjs'
    : 'ort-wasm-simd-threaded.mjs'
  const wasmDescriptor = runtimeAssetDescriptor(wasmFilename, 'application/wasm')
  const mjsDescriptor = numThreads === 1
    ? runtimeAssetDescriptor(mjsFilename, 'text/javascript')
    : null

  ort.env.wasm.numThreads = numThreads
  ort.env.wasm.initTimeout = ORT_INIT_TIMEOUT_MS

  let fromCache = false
  if (wasmDescriptor) {
    emitRuntimeProgress({ stage: 'loading_runtime', fromCache: false, totalBytes: wasmDescriptor.size_bytes })
    const wasmAsset = await fetchAndCacheRuntimeAsset(runtimeBaseUrl, wasmDescriptor, true)
    fromCache = wasmAsset.fromCache
    if (fromCache) {
      emitRuntimeProgress({
        stage: 'loading_runtime',
        fromCache: true,
        loadedBytes: wasmDescriptor.size_bytes,
        totalBytes: wasmDescriptor.size_bytes,
      })
    }
    let mjsBlobUrl: string | null = null
    if (mjsDescriptor) {
      try {
        const mjsAsset = await fetchAndCacheRuntimeAsset(runtimeBaseUrl, mjsDescriptor, false)
        fromCache = fromCache && mjsAsset.fromCache
        mjsBlobUrl = URL.createObjectURL(new Blob([mjsAsset.buffer], { type: 'text/javascript' }))
      } catch {
        mjsBlobUrl = null
      }
    }
    if (activeMjsBlobUrl) {
      URL.revokeObjectURL(activeMjsBlobUrl)
    }
    activeMjsBlobUrl = mjsBlobUrl
    ort.env.wasm.wasmBinary = wasmAsset.buffer
    ort.env.wasm.wasmPaths = mjsBlobUrl ? { mjs: mjsBlobUrl } : runtimeBaseUrl
  } else {
    ort.env.wasm.wasmBinary = undefined
    ort.env.wasm.wasmPaths = runtimeBaseUrl
  }

  cachedOrtModule = ort
  cachedOrtFlavor = flavor
  return { ort, flavor, fromCache, wasmDescriptor, mjsDescriptor }
}

async function prepareOrtRuntime(
  signal: AbortSignal,
  modelFromCache: boolean,
  onProgress?: BrowserLoadProgressHandler,
): Promise<PreparedOrtRuntime> {
  if (ortInitialized && cachedOrtModule && cachedOrtFlavor) {
    return {
      ort: cachedOrtModule,
      flavor: cachedOrtFlavor,
      fromCache: true,
      wasmDescriptor: null,
      mjsDescriptor: null,
    }
  }
  if (preparedOrtRuntime) {
    return preparedOrtRuntime
  }
  const listener = (snapshot: RuntimeProgressSnapshot) => {
    if (signal.aborted) return
    onProgress?.({
      stage: snapshot.stage,
      fromCache: snapshot.fromCache ?? (snapshot.stage === 'loading_runtime' ? modelFromCache : false),
      loadedBytes: snapshot.loadedBytes,
      totalBytes: snapshot.totalBytes,
    })
  }
  runtimeProgressListeners.add(listener)
  if (lastRuntimeProgress) {
    listener(lastRuntimeProgress)
  }
  if (!activeRuntimePrep) {
    activeRuntimePrep = prepareOrtRuntimeOnce()
      .then(result => {
        preparedOrtRuntime = result
        return result
      })
      .finally(() => {
        activeRuntimePrep = null
        lastRuntimeProgress = null
      })
  }
  try {
    return await raceWithAbort(activeRuntimePrep, signal)
  } finally {
    runtimeProgressListeners.delete(listener)
  }
}

async function createAndWarmupProviderSession(
  ort: OrtModule,
  provider: BrowserExecutionProvider,
  modelBuffer: ArrayBuffer,
  profile: ModelOption,
  signal: AbortSignal,
  fromCache: boolean,
  onProgress?: BrowserLoadProgressHandler,
): Promise<{ session: import('onnxruntime-web').InferenceSession; provider: BrowserExecutionProvider }> {
  if (signal.aborted) throw abortError()
  onProgress?.({ stage: 'initializing_session', fromCache, provider })
  await yieldToUi()
  if (signal.aborted) throw abortError()
  let session: import('onnxruntime-web').InferenceSession | null = null
  try {
    session = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: [provider],
      graphOptimizationLevel: 'all',
    })
    if (!ortInitialized) {
      ortInitialized = true
      preparedOrtRuntime = null
      releaseTemporaryRuntimeAssets(ort)
    }
    if (signal.aborted) throw abortError()
    validateSession(session, profile)
    onProgress?.({ stage: 'warming_up', fromCache, provider })
    await yieldToUi()
    if (signal.aborted) throw abortError()
    await warmupSession(session, ort, profile.input_size)
    if (signal.aborted) throw abortError()
    return { session, provider }
  } catch (error) {
    if (session) {
      await session.release().catch(() => {})
    }
    throw error
  }
}

async function deleteCorruptedCachedRuntime(descriptor: RuntimeCacheDescriptor | null): Promise<void> {
  if (!descriptor) return
  const cached = await readCachedRuntime(descriptor)
  if (!cached) return
  if (!globalThis.crypto?.subtle) return
  const digest = await sha256(cached).catch(() => '')
  if (digest !== descriptor.sha256) {
    await deleteCachedRuntime(descriptor)
  }
}

async function createAndWarmupSession(
  prepared: PreparedOrtRuntime,
  modelBuffer: ArrayBuffer,
  profile: ModelOption,
  signal: AbortSignal,
  fromCache: boolean,
  onProgress?: BrowserLoadProgressHandler,
): Promise<{ session: import('onnxruntime-web').InferenceSession; provider: BrowserExecutionProvider }> {
  if (prepared.flavor === 'webgpu') {
    try {
      return await createAndWarmupProviderSession(
        prepared.ort, 'webgpu', modelBuffer, profile, signal, fromCache, onProgress,
      )
    } catch (error) {
      if (isAbortError(error) || (error instanceof InferenceError && error.code === 'browser_model_contract_error')) {
        throw error
      }
      // A browser can expose WebGPU while the adapter or one of the model
      // operators is unavailable. The WASM CPU path remains the valid fallback.
    }
  }
  try {
    return await createAndWarmupProviderSession(
      prepared.ort, 'wasm', modelBuffer, profile, signal, fromCache, onProgress,
    )
  } catch (error) {
    const nonRuntimeError = isAbortError(error)
      || (error instanceof InferenceError && error.code === 'browser_model_contract_error')
    if (nonRuntimeError) {
      throw error
    }
    if (!ortInitialized) {
      preparedOrtRuntime = null
      releaseTemporaryRuntimeAssets(prepared.ort)
      if (prepared.fromCache) {
        await deleteCorruptedCachedRuntime(prepared.wasmDescriptor)
        await deleteCorruptedCachedRuntime(prepared.mjsDescriptor)
      }
    }
    throw error
  }
}

async function warmupSession(session: import('onnxruntime-web').InferenceSession, ort: OrtModule, inputSize: number): Promise<void> {
  const input = new ort.Tensor('float32', new Float32Array(3 * inputSize * inputSize), [1, 3, inputSize, inputSize])
  await session.run({ [session.inputNames[0]]: input })
}

function validateSession(
  session: import('onnxruntime-web').InferenceSession,
  profile: ModelOption,
): void {
  const input = session.inputMetadata[0]
  const output = session.outputMetadata[0]
  if (!input?.isTensor || !output?.isTensor) {
    throw new InferenceError('浏览器模型输入输出必须是张量。', 'browser_model_contract_error')
  }
  const inputShape = input.shape
  if (session.inputNames.length !== 1 || !inputShape || inputShape.length !== 4 ||
      inputShape.some((value, index) => index === 0 ? value !== 1 : index === 1 ? value !== 3 : value !== profile.input_size)) {
    throw new InferenceError('浏览器模型输入不符合固定的 1×3×640×640 契约。', 'browser_model_contract_error')
  }
  const outputShape = output.shape
  if (outputShape.length !== 3 || outputShape[0] !== 1 ||
      outputShape[1] !== 4 + profile.classes.length || outputShape[2] !== 8400) {
    throw new InferenceError('浏览器模型输出不符合 YOLOv8 检测契约。', 'browser_model_contract_error')
  }
}

function decodeOutput(
  data: ArrayLike<number>,
  dims: readonly (number | string)[],
  profile: ModelOption,
  imageWidth: number,
  imageHeight: number,
  scale: number,
  padX: number,
  padY: number,
  confThreshold: number,
  iouThreshold: number,
): Detection[] {
  const channels = Number(dims[1])
  const candidates = Number(dims[2])
  const expectedChannels = 4 + profile.classes.length
  if (dims.length !== 3 || Number(dims[0]) !== 1 || channels !== expectedChannels || candidates !== 8400) {
    throw new InferenceError('浏览器模型输出张量与模型目录不一致。', 'browser_model_contract_error')
  }
  const rawCandidates: Candidate[] = []
  const read = (channel: number, index: number) => Number(data[channel * candidates + index])
  for (let index = 0; index < candidates; index += 1) {
    let rawClassId = 0
    let confidence = read(4, index)
    for (let classId = 1; classId < profile.classes.length; classId += 1) {
      const score = read(4 + classId, index)
      if (score > confidence) {
        confidence = score
        rawClassId = classId
      }
    }
    if (!Number.isFinite(confidence) || confidence < confThreshold) continue
    const centerX = read(0, index)
    const centerY = read(1, index)
    const boxWidth = read(2, index)
    const boxHeight = read(3, index)
    const x1 = Math.max(0, Math.min(imageWidth, (centerX - boxWidth / 2 - padX) / scale))
    const y1 = Math.max(0, Math.min(imageHeight, (centerY - boxHeight / 2 - padY) / scale))
    const x2 = Math.max(0, Math.min(imageWidth, (centerX + boxWidth / 2 - padX) / scale))
    const y2 = Math.max(0, Math.min(imageHeight, (centerY + boxHeight / 2 - padY) / scale))
    if (x1 >= x2 || y1 >= y2) continue
    rawCandidates.push({ rawClassId, confidence, bbox: [x1, y1, x2, y2] })
  }
  rawCandidates.sort((left, right) => right.confidence - left.confidence)

  const selected: Candidate[] = []
  for (const candidate of rawCandidates) {
    const [x1, y1, x2, y2] = candidate.bbox
    const area = (x2 - x1) * (y2 - y1)
    const overlaps = selected.some(existing => {
      if (existing.rawClassId !== candidate.rawClassId) return false
      const [ex1, ey1, ex2, ey2] = existing.bbox
      const intersection = Math.max(0, Math.min(x2, ex2) - Math.max(x1, ex1)) * Math.max(0, Math.min(y2, ey2) - Math.max(y1, ey1))
      const union = area + (ex2 - ex1) * (ey2 - ey1) - intersection
      return union > 0 && intersection / union > iouThreshold
    })
    if (!overlaps) selected.push(candidate)
    if (selected.length >= MAX_DETECTIONS) break
  }

  return selected.map(candidate => {
    const profileClass = profile.classes[candidate.rawClassId]
    const semantic = CLASSES[profileClass.semantic_id]
    return {
      class_id: semantic.id,
      class_name: semantic.name,
      label_zh: semantic.label,
      confidence: candidate.confidence,
      bbox: candidate.bbox,
      raw_class_id: candidate.rawClassId,
      raw_class_name: profileClass.name,
    }
  })
}

function drawImages(
  bitmap: ImageBitmap,
  detections: Detection[],
  width: number,
  height: number,
): { annotation: EncodedImage; original: EncodedImage } {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')
  if (!context) throw new InferenceError('浏览器无法创建标注画布。', 'browser_canvas_unavailable')
  context.drawImage(bitmap, 0, 0, width, height)
  context.lineWidth = Math.max(2, Math.min(6, Math.round(Math.max(width, height) / 400)))
  context.font = `${Math.max(12, Math.round(Math.max(width, height) / 55))}px sans-serif`
  context.textBaseline = 'top'
  for (const detection of detections) {
    const [x1, y1, x2, y2] = detection.bbox
    const color = CLASSES[detection.class_id].color
    const resolvedColor = color.startsWith('var(') ? ({
      'var(--green)': '#1aa36e', 'var(--red)': '#e53045', 'var(--amber)': '#f09114',
    } as Record<string, string>)[color] ?? '#1c6bdb' : color
    const label = `${detection.label_zh} ${(detection.confidence * 100).toFixed(1)}%`
    context.strokeStyle = resolvedColor
    context.fillStyle = resolvedColor
    context.strokeRect(x1, y1, x2 - x1, y2 - y1)
    const textWidth = context.measureText(label).width
    const textHeight = Math.max(18, Math.round(Math.max(width, height) / 45))
    context.fillRect(x1, Math.max(0, y1 - textHeight), textWidth + 10, textHeight)
    context.fillStyle = '#ffffff'
    context.fillText(label, x1 + 5, Math.max(0, y1 - textHeight + 2))
  }
  return {
    annotation: { mime_type: 'image/png', data_url: canvas.toDataURL('image/png'), filename: 'mask_detection_browser.png' },
    original: { mime_type: 'image/png', data_url: (() => {
      context.clearRect(0, 0, width, height)
      context.drawImage(bitmap, 0, 0, width, height)
      return canvas.toDataURL('image/png')
    })(), filename: 'original_browser.png' },
  }
}

function summary(detections: Detection[]) {
  const counts = { with_mask: 0, without_mask: 0, mask_weared_incorrect: 0 }
  for (const detection of detections) counts[detection.class_name] += 1
  return { total: detections.length, ...counts }
}

export class BrowserInferenceClient {
  readonly kind = 'browser' as const
  private session: import('onnxruntime-web').InferenceSession | null = null
  private ort: OrtModule | null = null
  private provider: BrowserExecutionProvider | null = null
  private readonly profile: ModelOption
  private readonly source: ModelSource
  private readonly samples: readonly Sample[]
  private readonly loadAbort = new AbortController()
  private runtime: BrowserRuntime | null = null
  private preprocessCanvas: HTMLCanvasElement | null = null
  private preprocessContext: CanvasRenderingContext2D | null = null
  private inputBuffer: Float32Array | null = null
  private previewCanvas: HTMLCanvasElement | null = null
  private previewContext: CanvasRenderingContext2D | null = null

  constructor(profile: ModelOption, source: ModelSource, samples: readonly Sample[]) {
    this.profile = profile
    this.source = source
    this.samples = samples
  }

  async load(onProgress?: BrowserLoadProgressHandler): Promise<BrowserRuntime> {
    if (this.runtime && this.session) return this.runtime
    let buffer: ArrayBuffer | null = null
    let fromCache = false
    let cached = false
    let verifiedByDownloadManager = false
    if (this.source.kind === 'local') {
      onProgress?.({ stage: 'reading_cache', fromCache: true, totalBytes: this.profile.size_bytes })
      buffer = await this.source.file.arrayBuffer()
    } else {
      const activeDownload = await siteModelDownloads.awaitActiveDownload(
        this.profile.sha256,
        this.loadAbort.signal,
        onProgress,
      )
      if (this.loadAbort.signal.aborted) throw abortError()
      if (activeDownload) {
        buffer = activeDownload.buffer
        fromCache = activeDownload.fromCache
        cached = activeDownload.cached
        verifiedByDownloadManager = true
      } else {
        const memoryBuffer = siteModelDownloads.getMemoryBuffer(this.profile)
        if (memoryBuffer) {
          buffer = memoryBuffer
          fromCache = true
          cached = false
          verifiedByDownloadManager = true
        }
      }
      if (!buffer) {
        if (this.source.allowNetwork === false) {
          onProgress?.({ stage: 'reading_cache', fromCache: true, totalBytes: this.profile.size_bytes })
        }
        const cachedBuffer = await readCachedModel(this.profile)
        if (this.loadAbort.signal.aborted) throw abortError()
        if (cachedBuffer) {
          onProgress?.({ stage: 'verifying_cache', fromCache: true, totalBytes: this.profile.size_bytes })
          const cachedDigest = await sha256(cachedBuffer)
          if (this.loadAbort.signal.aborted) throw abortError()
          if (cachedDigest === this.profile.sha256) {
            buffer = cachedBuffer
            fromCache = true
            cached = true
          } else {
            await deleteCachedModel(this.profile.sha256)
          }
        }
      }
      if (!buffer) {
        if (this.source.allowNetwork === false) {
          throw new InferenceError('本地缓存中没有可用的模型文件，请点击模型右侧下载图标重新下载。', 'browser_model_cache_miss')
        }
        siteModelDownloads.startDownload({ ...this.profile, weights_url: this.source.url })
        const downloaded = await siteModelDownloads.awaitActiveDownload(
          this.profile.sha256,
          this.loadAbort.signal,
          onProgress,
        )
        if (this.loadAbort.signal.aborted) throw abortError()
        if (!downloaded) {
          throw new InferenceError('网站模型文件读取失败，请检查资源地址后重试。', 'browser_model_unavailable')
        }
        buffer = downloaded.buffer
        fromCache = downloaded.fromCache
        cached = downloaded.cached
        verifiedByDownloadManager = true
      }
    }
    if (this.loadAbort.signal.aborted) throw abortError()
    if (!verifiedByDownloadManager) {
      if (!fromCache) {
        onProgress?.({ stage: 'verifying_model', fromCache: false, totalBytes: this.profile.size_bytes })
        const digest = await sha256(buffer)
        if (this.loadAbort.signal.aborted) throw abortError()
        if (digest !== this.profile.sha256) {
          throw new InferenceError('模型文件 SHA-256 与登记信息不一致，已停止浏览器加载。', 'browser_model_unverified')
        }
        if (buffer.byteLength !== this.profile.size_bytes) {
          throw new InferenceError('模型文件大小与登记信息不一致，已停止浏览器加载。', 'browser_model_unverified')
        }
      } else if (buffer.byteLength !== this.profile.size_bytes) {
        throw new InferenceError('模型文件大小与登记信息不一致，已停止浏览器加载。', 'browser_model_unverified')
      }
    }
    if (this.loadAbort.signal.aborted) throw abortError()
    const prepared = await prepareOrtRuntime(this.loadAbort.signal, fromCache, onProgress)
    if (this.loadAbort.signal.aborted) throw abortError()
    const loaded = await runExclusiveOrt(async () => {
      if (this.loadAbort.signal.aborted) throw abortError()
      return createAndWarmupSession(
        prepared, buffer, this.profile, this.loadAbort.signal, fromCache, onProgress,
      )
    })
    if (this.loadAbort.signal.aborted) {
      await runExclusiveOrt(() => loaded.session.release().catch(() => {}))
      throw abortError()
    }
    this.ort = prepared.ort
    this.session = loaded.session
    this.provider = loaded.provider
    this.runtime = {
      provider: loaded.provider,
      model: browserModelInfo(this.profile, loaded.provider),
      fromCache,
      cached,
    }
    return this.runtime
  }

  get runtimeInfo(): BrowserRuntime | null {
    return this.runtime
  }

  private async ensureRuntime(): Promise<ReadyRuntime> {
    if (!this.runtime || !this.session || !this.ort || !this.provider) await this.load()
    if (!this.session || !this.ort || !this.provider || !this.runtime) {
      throw new InferenceError('浏览器模型尚未准备好。', 'browser_model_not_ready')
    }
    return { session: this.session, ort: this.ort, provider: this.provider }
  }

  private getPreprocessSurface(inputSize: number): { context: CanvasRenderingContext2D; input: Float32Array } {
    if (!this.preprocessCanvas || this.preprocessCanvas.width !== inputSize || this.preprocessCanvas.height !== inputSize) {
      const canvas = document.createElement('canvas')
      canvas.width = inputSize
      canvas.height = inputSize
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (!context) throw new InferenceError('浏览器无法创建预处理画布。', 'browser_canvas_unavailable')
      this.preprocessCanvas = canvas
      this.preprocessContext = context
      this.inputBuffer = new Float32Array(3 * inputSize * inputSize)
    }
    if (!this.preprocessContext || !this.inputBuffer) {
      throw new InferenceError('浏览器预处理缓冲区尚未准备好。', 'browser_canvas_unavailable')
    }
    return { context: this.preprocessContext, input: this.inputBuffer }
  }

  private getPreviewSurface(width: number, height: number): { canvas: HTMLCanvasElement; context: CanvasRenderingContext2D } {
    if (!this.previewCanvas || this.previewCanvas.width !== width || this.previewCanvas.height !== height) {
      const canvas = document.createElement('canvas')
      canvas.width = width
      canvas.height = height
      const context = canvas.getContext('2d')
      if (!context) throw new InferenceError('浏览器无法创建视频预览画布。', 'browser_canvas_unavailable')
      this.previewCanvas = canvas
      this.previewContext = context
    }
    if (!this.previewCanvas || !this.previewContext) {
      throw new InferenceError('浏览器视频预览缓冲区尚未准备好。', 'browser_canvas_unavailable')
    }
    return { canvas: this.previewCanvas, context: this.previewContext }
  }

  private prepareInput(source: CanvasImageSource, width: number, height: number): PreparedInput {
    const inputSize = this.profile.input_size
    const scale = Math.min(inputSize / width, inputSize / height)
    const resizedWidth = Math.max(1, Math.round(width * scale))
    const resizedHeight = Math.max(1, Math.round(height * scale))
    const padX = Math.floor((inputSize - resizedWidth) / 2)
    const padY = Math.floor((inputSize - resizedHeight) / 2)
    const { context, input } = this.getPreprocessSurface(inputSize)
    context.fillStyle = 'rgb(114, 114, 114)'
    context.fillRect(0, 0, inputSize, inputSize)
    context.drawImage(source, padX, padY, resizedWidth, resizedHeight)
    const pixels = context.getImageData(0, 0, inputSize, inputSize).data
    const plane = inputSize * inputSize
    for (let index = 0; index < plane; index += 1) {
      const pixel = index * 4
      input[index] = pixels[pixel] / 255
      input[plane + index] = pixels[pixel + 1] / 255
      input[plane * 2 + index] = pixels[pixel + 2] / 255
    }
    return { input, scale, padX, padY }
  }

  private async predictSource(
    sourceImage: CanvasImageSource,
    bitmap: ImageBitmap | null,
    width: number,
    height: number,
    thresholds: Thresholds,
    signal: AbortSignal | undefined,
    includeImages: boolean,
    started: number,
    runtime: ReadyRuntime,
  ): Promise<Prediction> {
    if (signal?.aborted) throw new DOMException('The operation was aborted.', 'AbortError')
    const prepared = this.prepareInput(sourceImage, width, height)
    const preprocessed = performance.now()
    if (signal?.aborted) throw new DOMException('The operation was aborted.', 'AbortError')
    const inputName = runtime.session.inputNames[0]
    const outputName = runtime.session.outputNames[0]
    const tensor = new runtime.ort.Tensor('float32', prepared.input, [1, 3, this.profile.input_size, this.profile.input_size])
    const outputs = await runExclusiveOrt(async () => {
      if (signal?.aborted || this.loadAbort.signal.aborted || this.session !== runtime.session) {
        throw abortError()
      }
      return runtime.session.run({ [inputName]: tensor })
    })
    if (signal?.aborted || this.loadAbort.signal.aborted) throw abortError()
    const output = outputs[outputName]
    const outputData = output && 'getData' in output && output.location !== 'cpu'
      ? await output.getData()
      : output?.data
    if (!output || !outputData) throw new InferenceError('浏览器模型未返回检测结果。', 'browser_invalid_output')
    const inferred = performance.now()
    const detections = decodeOutput(
      outputData as ArrayLike<number>, output.dims, this.profile, width, height,
      prepared.scale, prepared.padX, prepared.padY, thresholds.conf, thresholds.iou,
    )
    const postprocessed = performance.now()
    const images = includeImages && bitmap
      ? drawImages(bitmap, detections, width, height)
      : { annotation: null, original: null }
    const total = performance.now() - started
    const inference = inferred - preprocessed
    const result: Prediction = {
      request_id: requestId(),
      model_id: this.profile.model_id,
      model_label: this.profile.label,
      engine: 'ONNX Runtime Web',
      image_width: width,
      image_height: height,
      bbox_format: 'xyxy',
      bbox_coordinate_space: 'original_image_pixels',
      detections,
      summary: summary(detections),
      timing_ms: { preprocess: preprocessed - started, inference, postprocess: postprocessed - inferred, total },
      device: runtime.provider,
      counting_unit: 'detection_boxes',
      contract_id: this.profile.model_id,
      parameters: { conf: thresholds.conf, iou: thresholds.iou, input_size: this.profile.input_size },
      processing_ms: {
        preprocess: preprocessed - started,
        predict: inference,
        postprocess: postprocessed - inferred,
        total,
        request_total: total,
      },
      annotation: images.annotation,
      original: images.original,
      client_elapsed_ms: total,
    }
    return validatePrediction(result)
  }

  async dispose(): Promise<void> {
    this.loadAbort.abort()
    const session = this.session
    this.session = null
    this.runtime = null
    this.provider = null
    this.ort = null
    this.preprocessCanvas = null
    this.preprocessContext = null
    this.inputBuffer = null
    this.previewCanvas = null
    this.previewContext = null
    if (session) {
      await runExclusiveOrt(() => session.release().catch(() => {}))
    }
  }

  private async predictBlob(
    file: Blob,
    thresholds: Thresholds,
    signal: AbortSignal | undefined,
    includeImages = true,
  ): Promise<Prediction> {
    let bitmap: ImageBitmap | null = null
    let width = 0
    let height = 0
    try {
      const runtime = await this.ensureRuntime()
      const inferenceStarted = performance.now()
      if (signal?.aborted) throw new DOMException('The operation was aborted.', 'AbortError')
      bitmap = await createImageBitmap(file)
      width = bitmap.width
      height = bitmap.height
      if (!width || !height || width * height > MAX_IMAGE_PIXELS) {
        throw new InferenceError('图片像素数超过 2500 万限制。', 'image_too_large')
      }
      return await this.predictSource(bitmap, bitmap, width, height, thresholds, signal, includeImages, inferenceStarted, runtime)
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') throw error
      throw new InferenceError(errorText(error), error instanceof InferenceError ? error.code : 'browser_inference_failed')
    } finally {
      bitmap?.close()
    }
  }

  async predictVideoFrame(
    video: HTMLVideoElement,
    thresholds: Thresholds,
    signal?: AbortSignal,
    _source: InferenceSource = 'video',
  ): Promise<{ prediction: Prediction; preview: Blob }> {
    const width = video.videoWidth
    const height = video.videoHeight
    try {
      const runtime = await this.ensureRuntime()
      const inferenceStarted = performance.now()
      if (signal?.aborted) throw new DOMException('The operation was aborted.', 'AbortError')
      if (video.readyState < 2 || !width || !height) {
        throw new InferenceError('画面尚未就绪，请等待摄像头或视频加载后重试。', 'video_frame_not_ready')
      }
      const scale = Math.min(1, 640 / Math.max(width, height))
      const previewWidth = Math.max(1, Math.round(width * scale))
      const previewHeight = Math.max(1, Math.round(height * scale))
      const preview = this.getPreviewSurface(previewWidth, previewHeight)
      preview.context.drawImage(video, 0, 0, previewWidth, previewHeight)
      const prediction = await this.predictSource(
        preview.canvas, null, width, height, thresholds, signal, false, inferenceStarted, runtime,
      )
      const previewBlob = await new Promise<Blob>((resolve, reject) => {
        preview.canvas.toBlob(blob => {
          if (blob) resolve(blob)
          else reject(new InferenceError('当前画面无法编码，请重新载入输入。', 'video_frame_encode_failed'))
        }, 'image/jpeg', 0.8)
      })
      return { prediction, preview: previewBlob }
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') throw error
      throw new InferenceError(errorText(error), error instanceof InferenceError ? error.code : 'browser_inference_failed')
    }
  }

  async predictFile(file: Blob, thresholds: Thresholds, signal?: AbortSignal, source: InferenceSource = 'image'): Promise<Prediction> {
    return this.predictBlob(file, thresholds, signal, source !== 'video')
  }

  async predictSample(id: string, thresholds: Thresholds, signal?: AbortSignal): Promise<Prediction> {
    const sample = this.samples.find(item => item.id === id)
    if (!sample) throw new InferenceError('静态目录中没有此内置示例。', 'sample_not_found')
    const response = await fetch(sample.image_url, { signal })
    if (!response.ok) throw new InferenceError('内置示例图片读取失败，请重试。', 'sample_unavailable')
    return this.predictBlob(await response.blob(), thresholds, signal)
  }
}
