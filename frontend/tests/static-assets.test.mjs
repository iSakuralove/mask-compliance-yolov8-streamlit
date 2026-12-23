import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import test from 'node:test'
import { createStaticAssets, createStaticDeployment } from '../static-assets.ts'

const LEGACY = 'Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit'
const SAMPLE_FILES = [
  'demo_crowd_mixed.png', 'demo_incorrect_wear.png', 'demo_mask_man.jpg',
  'demo_mask_woman.jpg', 'demo_nomask_man.jpg', 'demo_nomask_woman.jpg',
]
const RUNTIME_FILES = [
  'ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm', 'ort-wasm-simd-threaded.asyncify.mjs',
]

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'mask-static-assets-test-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const write = (name, content) => {
    const path = join(root, name)
    mkdirSync(dirname(path), { recursive: true })
    writeFileSync(path, content)
    return path
  }
  const bytes = Buffer.from('test model contents')
  const weightsPath = write(`${LEGACY}/model/model.onnx`, bytes)
  const profile = {
    id: 'unified_onnx', label: '三分类', short_label: '自训', description: '测试目录',
    weights_path: `../${LEGACY}/model/model.onnx`,
    sha256: createHash('sha256').update(bytes).digest('hex'),
    task: 'detect', format: 'onnx', input_size: 640, recommended: true,
    classes: [
      { id: 0, name: 'with_mask', label_zh: '已佩戴', semantic_id: 0 },
      { id: 1, name: 'without_mask', label_zh: '未佩戴', semantic_id: 1 },
      { id: 2, name: 'mask_weared_incorrect', label_zh: '不规范', semantic_id: 2 },
    ],
  }
  const save = (profiles = [profile, { ...profile, id: 'unified_pt', format: 'pt' }]) =>
    write('config/model_catalog.json', JSON.stringify({ schema_version: 1, models: profiles }))
  save()
  for (const name of SAMPLE_FILES) write(`${LEGACY}/test_images/${name}`, `image ${name}`)
  for (const name of RUNTIME_FILES) write(`frontend/node_modules/onnxruntime-web/dist/${name}`, `runtime ${name}`)
  return { root, profile, weightsPath, save, write }
}

function catalog(assets) {
  return JSON.parse(assets.find(asset => asset.fileName === 'catalog.json').source.toString())
}

test('交付包能仅用相对静态文件地址解析目录，不包含 PT 或 API 路径', t => {
  const { root, profile } = fixture(t)
  const assets = createStaticAssets(root)
  const data = catalog(assets)
  assert.equal(data.default_model_id, 'unified_onnx')
  assert.deepEqual(data.models.map(model => model.model_id), ['unified_onnx'])
  assert.equal(data.samples.length, 6)
  for (const url of [...data.models.map(model => model.weights_url), ...data.samples.map(sample => sample.image_url)]) {
    assert.ok(!url.startsWith('/') && !url.includes('/api/'))
    assert.ok(assets.some(asset => asset.fileName === url))
    assert.equal(new URL(url, 'https://example.com/project/').pathname.startsWith('/project/'), true)
  }
  const model = assets.find(asset => asset.fileName === data.models[0].weights_url)
  assert.equal(createHash('sha256').update(model.source).digest('hex'), profile.sha256)
  assert.deepEqual(assets.filter(asset => asset.fileName.startsWith('ort-runtime/')).map(asset => asset.contentType),
    ['application/wasm', 'text/javascript', 'application/wasm', 'text/javascript'])
})

test('权重被替换后拒绝构建，不把错误模型发布给浏览器', t => {
  const { root, weightsPath } = fixture(t)
  writeFileSync(weightsPath, 'replaced model contents')
  assert.throws(() => createStaticAssets(root), /SHA-256 与目录不一致/)
})

test('模型更新后静态 URL 同步变化，避免沿用旧缓存', t => {
  const { root, profile, weightsPath, save } = fixture(t)
  const previous = catalog(createStaticAssets(root)).models[0].weights_url
  writeFileSync(weightsPath, 'updated verified model')
  profile.sha256 = createHash('sha256').update(readFileSync(weightsPath)).digest('hex')
  save()
  assert.notEqual(catalog(createStaticAssets(root)).models[0].weights_url, previous)
})

test('拒绝把模型目录外的文件加入发布包', t => {
  const { root, profile, save, write } = fixture(t)
  write('outside.onnx', 'test model contents')
  profile.weights_path = '../outside.onnx'
  save()
  assert.throws(() => createStaticAssets(root), /路径越出/)
})

test('类别映射非法时停止构建', t => {
  const { root, profile, save } = fixture(t)
  profile.classes[2].semantic_id = 3
  save()
  assert.throws(() => createStaticAssets(root), /推理契约/)
})

test('缺少必需运行文件时停止构建', t => {
  const { root } = fixture(t)
  rmSync(join(root, 'frontend/node_modules/onnxruntime-web/dist', RUNTIME_FILES[0]))
  assert.throws(() => createStaticAssets(root), /ENOENT/)
})

test('外链交付保留示例同源地址，模型和运行时全部进入上传清单', t => {
  const { root, profile } = fixture(t)
  const deployment = createStaticDeployment(root, 'https://assets.example.com/mask-assets')
  const data = catalog(deployment.siteAssets)
  const manifest = JSON.parse(deployment.uploadManifest.source)
  assert.equal(manifest.asset_base_url, 'https://assets.example.com/mask-assets/')
  assert.equal(data.models[0].sha256, profile.sha256)
  assert.ok(data.models[0].weights_url.startsWith(manifest.asset_base_url + 'models/'))
  assert.ok(!deployment.siteAssets.some(asset => /\.(onnx|wasm|mjs)$/.test(asset.fileName)))
  assert.ok(data.samples.every(sample => deployment.siteAssets.some(asset => asset.fileName === sample.image_url)))
  assert.equal(manifest.files.length, RUNTIME_FILES.length + 1)
  for (const file of manifest.files) {
    const asset = deployment.externalAssets.find(item => item.fileName === file.file_name)
    assert.ok(asset)
    assert.equal(file.url, new URL(file.file_name, manifest.asset_base_url).href)
    assert.equal(file.key, 'mask-assets/' + file.file_name)
    assert.equal(file.size_bytes, asset.source.length)
    assert.equal(file.sha256, createHash('sha256').update(asset.source).digest('hex'))
    assert.equal(file.content_type, asset.contentType)
    assert.equal(file.cache_control, 'public, max-age=31536000, immutable')
  }
  assert.equal(manifest.total_size_bytes, deployment.externalAssets.reduce((sum, asset) => sum + asset.source.length, 0))
  const runtimeUrls = manifest.files.filter(file => /\.mjs$|\.wasm$/.test(file.key)).map(file => file.url)
  assert.ok(runtimeUrls.every(url => url.startsWith(deployment.runtimeBaseUrl)))
})

test('运行时任意文件升级后整组换目录，模型和示例 URL 保持稳定', t => {
  const { root, write } = fixture(t)
  const base = 'https://assets.example.com/prefix/'
  const previous = createStaticDeployment(root, base)
  assert.equal(createStaticDeployment(root, base).runtimeBaseUrl, previous.runtimeBaseUrl)
  write(`frontend/node_modules/onnxruntime-web/dist/${RUNTIME_FILES[1]}`, 'upgraded runtime')
  const updated = createStaticDeployment(root, base)
  assert.notEqual(updated.runtimeBaseUrl, previous.runtimeBaseUrl)
  assert.deepEqual(catalog(updated.siteAssets), catalog(previous.siteAssets))
  assert.ok(updated.externalAssets.filter(asset => asset.fileName.startsWith('ort-runtime/'))
    .every(asset => new URL(asset.fileName, base).href.startsWith(updated.runtimeBaseUrl)))
})

test('未设置外链时保持完整同源交付，HTTP 测试域名可生成测试产物', t => {
  const { root } = fixture(t)
  const local = createStaticDeployment(root)
  assert.deepEqual(local.siteAssets, createStaticAssets(root))
  assert.equal(local.runtimeBaseUrl, 'ort-runtime/')
  assert.equal(local.uploadManifest, null)
  assert.equal(local.externalAssets.length, 0)
  const http = createStaticDeployment(root, ' http://127.0.0.1:4181/test-assets/ ')
  assert.ok(catalog(http.siteAssets).models[0].weights_url.startsWith('http://127.0.0.1:4181/test-assets/models/'))
})

test('拒绝相对、非 HTTP、含凭据、查询或片段的外链配置', t => {
  const { root } = fixture(t)
  for (const base of ['assets/', '//example.com/', 'ftp://example.com/', 'https://user@example.com/',
    'https://example.com/?token=secret', 'https://example.com/#prefix']) {
    assert.throws(() => createStaticDeployment(root, base), /VITE_ASSET_BASE_URL/)
  }
})

test('外链构建也拒绝指纹不符的本地模型和缺失的运行文件', t => {
  const { root, weightsPath } = fixture(t)
  const original = readFileSync(weightsPath)
  writeFileSync(weightsPath, 'corrupted external model')
  assert.throws(() => createStaticDeployment(root, 'https://assets.example.com/'), /SHA-256 与目录不一致/)
  writeFileSync(weightsPath, original)
  rmSync(join(root, 'frontend/node_modules/onnxruntime-web/dist', RUNTIME_FILES[0]))
  assert.throws(() => createStaticDeployment(root, 'https://assets.example.com/'), /ENOENT/)
})
