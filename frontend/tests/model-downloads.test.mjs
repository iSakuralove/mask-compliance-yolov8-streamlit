import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import test from 'node:test'
import { SiteModelDownloadManager } from '../src/lib/modelDownloads.ts'

function sha256Hex(buffer) {
  return createHash('sha256').update(Buffer.from(buffer)).digest('hex')
}

function createProfile(id, bytes) {
  const data = Uint8Array.from(bytes)
  return {
    data,
    profile: {
      model_id: id,
      label: id,
      short_label: id,
      description: id,
      weights_filename: `${id}.onnx`,
      weights_url: `models/${id}.onnx`,
      size_bytes: data.byteLength,
      sha256: sha256Hex(data.buffer),
      model_format: 'onnx',
      engine: 'ONNX Runtime Web',
      input_size: 640,
      class_count: 3,
      recommended: false,
      classes: [],
    },
  }
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

test('切换模型中止等待方时后台下载继续执行，切回后可续接当前进度并避免重复请求', async () => {
  const modelA = createProfile('model_a', [1, 2, 3, 4, 5, 6, 7, 8])
  const cachedStore = new Map()
  const gate = deferred()
  let fetchCount = 0
  let emitChunk = null

  const manager = new SiteModelDownloadManager({
    readCachedModel: async profile => cachedStore.get(profile.sha256) ?? null,
    writeCachedModel: async (profile, buffer) => {
      cachedStore.set(profile.sha256, buffer)
      return true
    },
    deleteCachedModel: async sha => { cachedStore.delete(sha) },
    fetchModelBuffer: async (_url, _expectedBytes, onChunk) => {
      fetchCount += 1
      emitChunk = onChunk
      onChunk?.(2, modelA.profile.size_bytes)
      await gate.promise
      onChunk?.(modelA.profile.size_bytes, modelA.profile.size_bytes)
      return modelA.data.buffer.slice(0)
    },
    sha256: async buffer => sha256Hex(buffer),
    formatError: error => (error instanceof Error ? error.message : String(error)),
    createUnverifiedError: message => new Error(message),
  })

  manager.startDownload(modelA.profile)
  manager.startDownload(modelA.profile)

  // 模拟当前模型 A 正在等待下载，随后切换到其他模型导致等待方 Abort。
  const firstWaiterAbort = new AbortController()
  const firstProgress = []
  const firstWait = manager.awaitActiveDownload(
    modelA.profile.sha256,
    firstWaiterAbort.signal,
    progress => firstProgress.push(progress),
  )

  await Promise.resolve()
  assert.equal(fetchCount, 1)
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.status, 'downloading')

  firstWaiterAbort.abort()
  await assert.rejects(firstWait, error => error instanceof DOMException && error.name === 'AbortError')

  // 切换走之后后台下载仍保持 downloading，并继续更新进度。
  assert.equal(manager.isDownloading(modelA.profile.sha256), true)
  emitChunk?.(5, modelA.profile.size_bytes)
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.progress?.loadedBytes, 5)

  // 切回模型 A 后立即收到 5/8 的进度，不重新发起网络请求。
  const secondProgress = []
  const secondWait = manager.awaitActiveDownload(
    modelA.profile.sha256,
    new AbortController().signal,
    progress => secondProgress.push(progress),
  )
  assert.equal(secondProgress[0]?.loadedBytes, 5)
  assert.equal(fetchCount, 1)

  gate.resolve()
  const result = await secondWait
  assert.ok(result)
  assert.equal(result.cached, true)
  assert.equal(result.fromCache, false)
  assert.deepEqual(new Uint8Array(result.buffer), modelA.data)
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.status, 'ready')
  assert.equal(cachedStore.has(modelA.profile.sha256), true)
  assert.equal(manager.getMemoryBuffer(modelA.profile), null)
})

test('切换走后原模型在后台完成下载，自动写入缓存并更新状态为 ready', async () => {
  const modelA = createProfile('model_bg', [11, 22, 33, 44])
  const modelB = createProfile('model_other', [55, 66, 77, 88])
  const cachedStore = new Map()
  const gateA = deferred()
  const gateB = deferred()
  const notifications = []

  const manager = new SiteModelDownloadManager({
    readCachedModel: async profile => cachedStore.get(profile.sha256) ?? null,
    writeCachedModel: async (profile, buffer) => {
      cachedStore.set(profile.sha256, buffer)
      return true
    },
    deleteCachedModel: async sha => { cachedStore.delete(sha) },
    fetchModelBuffer: async (url, expectedBytes, onChunk) => {
      if (url === modelA.profile.weights_url) {
        onChunk?.(2, expectedBytes)
        await gateA.promise
        onChunk?.(expectedBytes, expectedBytes)
        return modelA.data.buffer.slice(0)
      }
      onChunk?.(1, expectedBytes)
      await gateB.promise
      onChunk?.(expectedBytes, expectedBytes)
      return modelB.data.buffer.slice(0)
    },
    sha256: async buffer => sha256Hex(buffer),
    formatError: error => (error instanceof Error ? error.message : String(error)),
    createUnverifiedError: message => new Error(message),
  })

  const unsubscribe = manager.subscribe(() => {
    notifications.push({
      a: manager.getSnapshot(modelA.profile.sha256)?.status,
      b: manager.getSnapshot(modelB.profile.sha256)?.status,
    })
  })

  manager.startDownload(modelA.profile)
  manager.startDownload(modelB.profile)
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.status, 'downloading')
  assert.equal(manager.getSnapshot(modelB.profile.sha256)?.status, 'downloading')

  gateA.resolve()
  await new Promise(resolve => setTimeout(resolve, 10))
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.status, 'ready')
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.cached, true)
  assert.equal(manager.getSnapshot(modelB.profile.sha256)?.status, 'downloading')
  assert.equal(cachedStore.has(modelA.profile.sha256), true)

  gateB.resolve()
  await new Promise(resolve => setTimeout(resolve, 10))
  assert.equal(manager.getSnapshot(modelB.profile.sha256)?.status, 'ready')
  assert.equal(cachedStore.has(modelB.profile.sha256), true)
  assert.ok(notifications.length >= 2)
  unsubscribe()
})

test('后台下载失败只影响对应模型，不会触发未处理拒绝且支持重新下载恢复', async () => {
  const modelA = createProfile('model_fail', [10, 20, 30, 40])
  let shouldFail = true

  const manager = new SiteModelDownloadManager({
    readCachedModel: async () => null,
    writeCachedModel: async () => true,
    deleteCachedModel: async () => {},
    fetchModelBuffer: async () => {
      if (shouldFail) throw new Error('网络中断')
      return modelA.data.buffer.slice(0)
    },
    sha256: async buffer => sha256Hex(buffer),
    formatError: error => (error instanceof Error ? error.message : String(error)),
    createUnverifiedError: message => new Error(message),
  })

  // 无等待方时失败也不应产生 unhandledRejection。
  manager.startDownload(modelA.profile)
  await new Promise(resolve => setTimeout(resolve, 10))

  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.status, 'error')
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.error, '网络中断')
  assert.equal(manager.isDownloading(modelA.profile.sha256), false)

  shouldFail = false
  manager.startDownload(modelA.profile)
  const result = await manager.awaitActiveDownload(modelA.profile.sha256)
  assert.ok(result)
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.status, 'ready')
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.error, '')
})

test('IndexedDB 不可用时通过会话内存副本保留已下载模型，并支持失效清理', async () => {
  const modelA = createProfile('model_mem', [7, 8, 9, 10, 11])
  let fetchCount = 0

  const manager = new SiteModelDownloadManager({
    readCachedModel: async () => null,
    writeCachedModel: async () => false,
    deleteCachedModel: async () => {},
    fetchModelBuffer: async () => {
      fetchCount += 1
      return modelA.data.buffer.slice(0)
    },
    sha256: async buffer => sha256Hex(buffer),
    formatError: error => (error instanceof Error ? error.message : String(error)),
    createUnverifiedError: message => new Error(message),
  })

  manager.startDownload(modelA.profile)
  const result = await manager.awaitActiveDownload(modelA.profile.sha256)
  assert.ok(result)
  assert.equal(result.cached, false)
  assert.equal(manager.getSnapshot(modelA.profile.sha256)?.status, 'ready')

  const memoryBuffer = manager.getMemoryBuffer(modelA.profile)
  assert.ok(memoryBuffer instanceof ArrayBuffer)
  assert.deepEqual(new Uint8Array(memoryBuffer), modelA.data)

  // 再次调用 startDownload 直接复用内存副本，不重新拉取。
  manager.startDownload(modelA.profile)
  assert.equal(fetchCount, 1)

  manager.invalidate(modelA.profile.sha256)
  assert.equal(manager.getMemoryBuffer(modelA.profile), null)
  assert.equal(manager.getSnapshot(modelA.profile.sha256), undefined)
})
