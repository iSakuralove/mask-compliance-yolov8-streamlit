import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { spawnSync } from 'node:child_process'
import test from 'node:test'
import qiniu from 'qiniu'
import { checkDeploymentEnvironment, createQiniuClient, DeploymentError, loadUploadManifest,
  qiniuEtag, uploadAndVerify, verifyPublicAssets } from '../scripts/upload-qiniu.mjs'

const BASE = 'https://assets.example.com/mask-assets/'

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'mask-qiniu-upload-test-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const entries = [['models/model-0123456789ab.onnx', 'model', 'application/octet-stream'],
    ['ort-runtime/0123456789ab/runtime.mjs', 'module', 'text/javascript'],
    ['ort-runtime/0123456789ab/runtime.wasm', 'wasm', 'application/wasm']]
  const files = entries.map(([file_name, bytes, content_type]) => {
    const path = join(root, file_name)
    mkdirSync(dirname(path), { recursive: true })
    const source = Buffer.from(bytes)
    writeFileSync(path, source)
    return { file_name, key: 'mask-assets/' + file_name, url: BASE + file_name, size_bytes: source.length,
      sha256: createHash('sha256').update(source).digest('hex'), content_type,
      cache_control: 'public, max-age=31536000, immutable' }
  })
  const manifest = { schema_version: 1, asset_base_url: BASE,
    total_size_bytes: files.reduce((sum, file) => sum + file.size_bytes, 0), files }
  const save = () => writeFileSync(join(root, 'upload-manifest.json'), JSON.stringify(manifest))
  save()
  return { root, manifest, save, files: () => loadUploadManifest(root, BASE) }
}

function publicResponse(file, headers = {}, status = 200) {
  return new Response(null, { status, headers: { 'Content-Type': file.content_type,
    'Content-Length': String(file.size_bytes), 'Cache-Control': file.cache_control,
    'Access-Control-Allow-Origin': '*', ...headers } })
}

test('七牛 ETag 区分空文件、单块、4 MiB 边界和多块文件', () => {
  const block = Buffer.alloc(4 * 1024 * 1024, 'a')
  assert.equal(qiniuEtag(Buffer.alloc(0)), 'Fto5o-5ea0sNMlW_75VgGJCv2AcJ')
  assert.equal(qiniuEtag(Buffer.from('hello')), 'Fqr0xh3cxeii2r7eDztILNmuqUNN')
  assert.equal(qiniuEtag(block), 'FuwQ-vpd56Izwiom1JHzCIdrQa4_')
  assert.equal(qiniuEtag(Buffer.concat([block, Buffer.from('b')])), 'lpVXp3RLT7YisM98iQR-0BSJTzXF')
})

test('六项配置统一作为 Secrets 读取，HTTP 和空值在上传前拒绝', () => {
  const env = { CLOUDFLARE_ACCOUNT_ID: 'account', CLOUDFLARE_API_TOKEN: 'token',
    QINIU_ACCESS_KEY: 'access-key', QINIU_SECRET_KEY: 'secret-key', QINIU_BUCKET: 'bucket',
    VITE_ASSET_BASE_URL: BASE }
  assert.doesNotThrow(() => checkDeploymentEnvironment(env))
  assert.throws(() => checkDeploymentEnvironment({ ...env, QINIU_BUCKET: '' }), /QINIU_BUCKET/)
  assert.throws(() => checkDeploymentEnvironment({ ...env, VITE_ASSET_BASE_URL: 'http://assets.example.com/' }), /HTTPS/)
})

test('上传前验证本地文件、对象前缀、地址及所有校验字段', t => {
  const { root, manifest, save, files } = fixture(t)
  assert.equal(files().length, 3)
  const original = structuredClone(manifest)
  const mutations = [
    value => { value.files[0].url = 'https://other.example.com/model.onnx' },
    value => { value.files[0].key = 'other-prefix/model.onnx' },
    value => { value.files[0].sha256 = '0'.repeat(64) },
    value => { value.files[0].size_bytes++ },
    value => { value.files[0].file_name = 'models/../outside.onnx' },
    value => { value.files[0].content_type = 'text/html' },
    value => { value.files[0].cache_control = 'no-cache' },
    value => { value.files.push(value.files[0]) },
    value => { value.total_size_bytes++ },
  ]
  for (const mutate of mutations) {
    Object.assign(manifest, structuredClone(original))
    mutate(manifest)
    save()
    assert.throws(files)
  }
  Object.assign(manifest, original)
  save()
  writeFileSync(join(root, manifest.files[1].file_name), 'corrupted runtime')
  assert.throws(files, /SHA-256/)
  assert.throws(() => loadUploadManifest(root, 'https://assets.example.com/another-prefix/'), /不匹配/)
})

test('符号链接指向上传目录外的文件时拒绝发布', t => {
  const { root, manifest, files } = fixture(t)
  const outside = join(root, '..', `${root.split('/').at(-1)}-outside.onnx`)
  writeFileSync(outside, 'model')
  t.after(() => rmSync(outside, { force: true }))
  const path = join(root, manifest.files[0].file_name)
  rmSync(path)
  symlinkSync(outside, path)
  assert.throws(files, /字段无效/)
})

test('官方 SDK 上传凭证限定单个对象且禁止覆盖，正确识别 612', async t => {
  const { files } = fixture(t)
  let policy
  let extra
  t.mock.method(qiniu.rs.BucketManager.prototype, 'stat', async () => ({ resp: { statusCode: 612 }, data: {} }))
  t.mock.method(qiniu.form_up.FormUploader.prototype, 'putFile', async (token, _key, _path, options) => {
    policy = JSON.parse(Buffer.from(token.split(':').at(-1), 'base64url'))
    extra = options
    return { resp: { statusCode: 200 }, data: {} }
  })
  const client = await createQiniuClient({ QINIU_ACCESS_KEY: 'test-access-key',
    QINIU_SECRET_KEY: 'test-secret-key', QINIU_BUCKET: 'test-bucket' })
  assert.equal(await client.stat(files()[0].key), null)
  await client.upload(files()[0])
  assert.equal(policy.scope, 'test-bucket:' + files()[0].key)
  assert.equal(policy.insertOnly, 1)
  assert.equal(policy.fsizeLimit, files()[0].size_bytes)
  assert.equal(extra.mimeType, 'application/octet-stream')
})

test('SDK 原始网络错误不会泄露凭据或请求头', async t => {
  t.mock.method(qiniu.rs.BucketManager.prototype, 'stat', async () => { throw new Error('Authorization: private-signature') })
  const client = await createQiniuClient({ QINIU_ACCESS_KEY: 'test-access-key',
    QINIU_SECRET_KEY: 'test-secret-key', QINIU_BUCKET: 'test-bucket' })
  await assert.rejects(() => client.stat('model.onnx'), error =>
    error instanceof DeploymentError && !error.message.includes('private-signature'))
})

test('增量上传只传缺失对象，全部通过远端和公开 URL 校验后完成', async t => {
  const { files } = fixture(t)
  const assets = files()
  const objects = new Map(assets.slice(1).map(file => [file.key,
    { fsize: file.size_bytes, hash: file.etag, mimeType: file.content_type }]))
  const uploaded = []
  const metadata = []
  const result = await uploadAndVerify(assets, {
    stat: async key => objects.get(key) ?? null,
    upload: async file => { uploaded.push(file.key); objects.set(file.key,
      { fsize: file.size_bytes, hash: file.etag, mimeType: file.content_type }) },
    metadata: async file => { metadata.push(file.key) },
  }, { fetchImpl: async (url, options) => {
    assert.equal(options.method, 'HEAD')
    assert.equal(options.redirect, 'manual')
    return publicResponse(assets.find(file => file.url === url))
  } })
  assert.deepEqual(result, { uploaded: 1, skipped: 2, verified: 3 })
  assert.deepEqual(uploaded, [assets[0].key])
  assert.equal(metadata.length, 3)
})

test('远端 ETag 不符时不覆盖、不修改元数据、不开始公开核验', async t => {
  const { files } = fixture(t)
  let mutations = 0
  await assert.rejects(() => uploadAndVerify(files(), {
    stat: async () => ({ fsize: 5, hash: 'incorrect-etag' }),
    upload: async () => { mutations++ }, metadata: async () => { mutations++ },
  }, { fetchImpl: async () => { mutations++; return new Response() } }), /不覆盖/)
  assert.equal(mutations, 0)
})

test('公开资源必须允许实际来源或公共跨域，并使用正确 MIME、大小与缓存', async t => {
  const { files } = fixture(t)
  const file = files()[0]
  const invalid = [
    { 'Access-Control-Allow-Origin': 'https://unrelated.example.com' },
    { 'Content-Type': 'text/html' }, { 'Content-Length': '999' }, { 'Cache-Control': 'no-cache' },
  ]
  for (const headers of invalid) {
    await assert.rejects(() => verifyPublicAssets([file], { fetchImpl: async () => publicResponse(file, headers) }))
  }
  await verifyPublicAssets([file], { origin: 'https://console.example.com', fetchImpl: async (_url, options) => {
    assert.equal(options.headers.Origin, 'https://console.example.com')
    return publicResponse(file, { 'Access-Control-Allow-Origin': 'https://console.example.com' })
  } })
  await assert.rejects(() => verifyPublicAssets([file], { origin: 'http://console.example.com' }), /HTTPS/)
})

test('CDN 尚未就绪时有限重试，403 不反复请求，压缩响应不误判文件大小', async t => {
  const file = fixture(t).files()[0]
  let attempts = 0
  const delays = []
  await verifyPublicAssets([file], { fetchImpl: async () => ++attempts < 3 ? publicResponse(file, {}, 404) : publicResponse(file),
    delay: async milliseconds => { delays.push(milliseconds) } })
  assert.deepEqual(delays, [2000, 4000])
  attempts = 0
  await assert.rejects(() => verifyPublicAssets([file], { fetchImpl: async () => { attempts++; return publicResponse(file, {}, 403) } }), /403/)
  assert.equal(attempts, 1)
  await verifyPublicAssets([file], { fetchImpl: async () => publicResponse(file, { 'Content-Encoding': 'gzip', 'Content-Length': '2' }) })
})

test('公网诊断区分 DNS、TLS 和超时，未知错误与重定向不会泄露地址', async t => {
  const file = fixture(t).files()[0]
  for (const code of ['ENOTFOUND', 'ERR_TLS_CERT_ALTNAME_INVALID', 'UND_ERR_CONNECT_TIMEOUT']) {
    await assert.rejects(() => verifyPublicAssets([file], { delay: async () => {}, fetchImpl: async () => {
      throw new TypeError('private-network-value', { cause: Object.assign(new Error('private-url-value'), { code }) })
    } }), error => error.message.includes(code) && !error.message.includes('private-'))
  }
  await assert.rejects(() => verifyPublicAssets([file], { delay: async () => {}, fetchImpl: async () => {
    throw Object.assign(new Error('private-network-value'), { code: 'private-secret-value' })
  } }), error => error.message.includes('网络错误') && !error.message.includes('private-'))
  await assert.rejects(() => verifyPublicAssets([file], { fetchImpl: async (_url, options) => {
    assert.equal(options.redirect, 'manual')
    return new Response(null, { status: 302, headers: { Location: 'https://private-redirect.example/' } })
  } }), error => error.message.includes('HTTP 302') && !error.message.includes('private-'))
})

test('命令行环境错误只报告配置名，不输出 Secret 值', () => {
  const result = spawnSync(process.execPath, ['scripts/upload-qiniu.mjs', '--check-env'], {
    cwd: new URL('../', import.meta.url), env: { ...process.env,
      CLOUDFLARE_ACCOUNT_ID: 'private-account-value', CLOUDFLARE_API_TOKEN: 'private-token-value',
      QINIU_ACCESS_KEY: 'private-access-value', QINIU_SECRET_KEY: 'private-secret-value',
      QINIU_BUCKET: 'private-bucket-value', VITE_ASSET_BASE_URL: 'http://private-domain-value.example/' }, encoding: 'utf8',
  })
  assert.equal(result.status, 1)
  assert.match(result.stderr, /HTTPS/)
  assert.ok(!result.stderr.includes('private-'))
})
