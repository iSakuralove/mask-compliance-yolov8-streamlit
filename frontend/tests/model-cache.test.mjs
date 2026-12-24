import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import test from 'node:test'
import {
  deleteCachedModel,
  deleteCachedRuntime,
  listCachedModelDigests,
  readCachedModel,
  readCachedRuntime,
  writeCachedModel,
  writeCachedRuntime,
} from '../src/lib/modelCache.ts'

function createFakeIndexedDb() {
  const databases = new Map()
  const makeRequest = run => {
    const request = { result: undefined, error: null, onsuccess: null, onerror: null }
    queueMicrotask(() => {
      try {
        request.result = run()
        request.onsuccess?.()
      } catch (error) {
        request.error = error
        request.onerror?.()
      }
    })
    return request
  }
  return {
    open(name = 'default') {
      if (!databases.has(name)) databases.set(name, new Map())
      const records = databases.get(name)
      const request = { result: null, error: null, onupgradeneeded: null, onsuccess: null, onerror: null }
      const db = {
        objectStoreNames: { contains: () => true },
        createObjectStore() {},
        transaction(_name, mode) {
          const tx = { oncomplete: null, onerror: null, onabort: null }
          const completeLater = () => {
            if (mode === 'readwrite') queueMicrotask(() => tx.oncomplete?.())
          }
          tx.objectStore = () => ({
            getAllKeys: () => makeRequest(() => Array.from(records.keys())),
            get: key => makeRequest(() => records.get(key)),
            put: value => {
              const req = makeRequest(() => {
                const key = value.cacheKey ?? value.sha256
                records.set(key, value)
                completeLater()
                return key
              })
              return req
            },
            delete: key => makeRequest(() => {
              records.delete(key)
              completeLater()
            }),
          })
          return tx
        },
        close() {},
      }
      queueMicrotask(() => {
        request.result = db
        request.onupgradeneeded?.()
        request.onsuccess?.()
      })
      return request
    },
  }
}

test('模型缓存支持按 SHA-256 写入、列举、读取并在尺寸不符时自动清理', async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB')
  Object.defineProperty(globalThis, 'indexedDB', {
    value: createFakeIndexedDb(),
    configurable: true,
    writable: true,
  })
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'indexedDB', previous)
    else delete globalThis.indexedDB
  })

  const payload = Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8])
  const digest = createHash('sha256').update(payload).digest('hex')
  const profile = { model_id: 'unified_onnx', sha256: digest, size_bytes: payload.byteLength }

  assert.equal((await listCachedModelDigests()).size, 0)
  assert.equal(await readCachedModel(profile), null)

  const saved = await writeCachedModel(profile, payload.buffer)
  assert.equal(saved, true)

  const digests = await listCachedModelDigests()
  assert.equal(digests.has(digest), true)

  const loaded = await readCachedModel(profile)
  assert.ok(loaded instanceof ArrayBuffer)
  assert.deepEqual(new Uint8Array(loaded), payload)

  const mismatched = await readCachedModel({ sha256: digest, size_bytes: payload.byteLength + 1 })
  assert.equal(mismatched, null)
  assert.equal((await listCachedModelDigests()).has(digest), false)

  await writeCachedModel(profile, payload.buffer)
  await deleteCachedModel(digest)
  assert.equal((await listCachedModelDigests()).size, 0)
})

test('浏览器禁用 IndexedDB 时缓存读取与写入安全降级不抛错', async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB')
  Object.defineProperty(globalThis, 'indexedDB', {
    value: undefined,
    configurable: true,
    writable: true,
  })
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'indexedDB', previous)
    else delete globalThis.indexedDB
  })

  const payload = Uint8Array.from([9, 8, 7])
  const digest = createHash('sha256').update(payload).digest('hex')
  const profile = { model_id: 'baseline_onnx', sha256: digest, size_bytes: payload.byteLength }

  assert.equal((await listCachedModelDigests()).size, 0)
  assert.equal(await writeCachedModel(profile, payload.buffer), false)
  assert.equal(await readCachedModel(profile), null)
})

test('运行时 WASM/MJS 缓存支持按文件名与指纹复用，并在版本升级时自动清理旧版本', async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB')
  Object.defineProperty(globalThis, 'indexedDB', {
    value: createFakeIndexedDb(),
    configurable: true,
    writable: true,
  })
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'indexedDB', previous)
    else delete globalThis.indexedDB
  })

  const wasmV1 = Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0])
  const digestV1 = createHash('sha256').update(wasmV1).digest('hex')
  const descV1 = {
    filename: 'ort-wasm-simd-threaded.asyncify.wasm',
    sha256: digestV1,
    size_bytes: wasmV1.byteLength,
    content_type: 'application/wasm',
  }

  assert.equal(await readCachedRuntime(descV1), null)
  assert.equal(await writeCachedRuntime(descV1, wasmV1.buffer), true)

  const loadedV1 = await readCachedRuntime(descV1)
  assert.ok(loadedV1 instanceof ArrayBuffer)
  assert.deepEqual(new Uint8Array(loadedV1), wasmV1)

  const wasmV2 = Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 2, 0, 0, 0, 9])
  const digestV2 = createHash('sha256').update(wasmV2).digest('hex')
  const descV2 = {
    filename: 'ort-wasm-simd-threaded.asyncify.wasm',
    sha256: digestV2,
    size_bytes: wasmV2.byteLength,
    content_type: 'application/wasm',
  }

  assert.equal(await writeCachedRuntime(descV2, wasmV2.buffer), true)
  assert.equal(await readCachedRuntime(descV1), null)
  const loadedV2 = await readCachedRuntime(descV2)
  assert.ok(loadedV2 instanceof ArrayBuffer)
  assert.deepEqual(new Uint8Array(loadedV2), wasmV2)

  assert.equal(await readCachedRuntime({ ...descV2, size_bytes: descV2.size_bytes + 1 }), null)
  assert.equal(await readCachedRuntime(descV2), null)

  await writeCachedRuntime(descV2, wasmV2.buffer)
  await deleteCachedRuntime(descV2)
  assert.equal(await readCachedRuntime(descV2), null)
})
