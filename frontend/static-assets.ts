import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { basename, extname, isAbsolute, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { ModelOption, StaticCatalog } from './src/lib/types'

interface CatalogProfile {
  id: string
  label: string
  short_label: string
  description: string
  weights_path: string
  sha256: string
  task: string
  format: string
  input_size: number
  recommended: boolean
  classes: ModelOption['classes']
}

export interface StaticAsset {
  fileName: string
  source: Buffer
  contentType: string
}

export interface StaticDeployment {
  siteAssets: StaticAsset[]
  externalAssets: StaticAsset[]
  runtimeBaseUrl: string
  uploadManifest: StaticAsset | null
}

const LEGACY_DIRECTORY = 'Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit'
const SAMPLES = [
  ['demo_crowd_mixed', 'demo_crowd_mixed.png', '多人街拍混合场景'],
  ['demo_incorrect_wear', 'demo_incorrect_wear.png', '佩戴不规范场景'],
  ['demo_mask_man', 'demo_mask_man.jpg', '已佩戴 · 男生'],
  ['demo_mask_woman', 'demo_mask_woman.jpg', '已佩戴 · 女生'],
  ['demo_nomask_man', 'demo_nomask_man.jpg', '未佩戴 · 男生'],
  ['demo_nomask_woman', 'demo_nomask_woman.jpg', '未佩戴 · 女生'],
] as const

const RUNTIME_FILES = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
] as const

function fingerprint(source: Buffer): string {
  return createHash('sha256').update(source).digest('hex')
}

/** 构建和开发共用同一批资源；模型缺失或指纹不符时立即停止。 */
export function createStaticAssets(root = fileURLToPath(new URL('../', import.meta.url))): StaticAsset[] {
  const configDirectory = join(root, 'config')
  const modelDirectory = join(root, LEGACY_DIRECTORY, 'model')
  const raw = JSON.parse(readFileSync(join(configDirectory, 'model_catalog.json'), 'utf8')) as {
    schema_version: number
    models: CatalogProfile[]
  }
  if (raw.schema_version !== 1 || !Array.isArray(raw.models)) {
    throw new Error('模型目录格式不受支持。')
  }
  const assets: StaticAsset[] = []
  const preferred = raw.models.find(profile => profile.recommended)
  const preferredId = preferred?.format === 'pt' ? preferred.id.replace(/_pt$/, '_onnx') : preferred?.id
  const models = raw.models.filter(profile => profile.format === 'onnx').map(profile => {
    if (!/^[a-z0-9_]+$/.test(profile.id) || !/^[a-f0-9]{64}$/.test(profile.sha256)
      || profile.task !== 'detect' || profile.input_size !== 640
      || !Array.isArray(profile.classes) || !profile.classes.length
      || profile.classes.some((item, index) => item.id !== index || !item.name || !item.label_zh
        || ![0, 1, 2].includes(item.semantic_id))) {
      throw new Error(`模型目录中的 ${profile.id} 不符合浏览器推理契约。`)
    }
    const path = resolve(configDirectory, profile.weights_path)
    const modelRelativePath = relative(modelDirectory, path)
    if (modelRelativePath.startsWith('..') || isAbsolute(modelRelativePath) || extname(path) !== '.onnx') {
      throw new Error(`模型路径越出本地 ONNX 目录：${profile.id}。`)
    }
    const source = readFileSync(path)
    if (fingerprint(source) !== profile.sha256) {
      throw new Error(`模型文件 SHA-256 与目录不一致：${profile.id}。`)
    }
    const fileName = `models/${profile.id}-${profile.sha256.slice(0, 12)}.onnx`
    assets.push({ fileName, source, contentType: 'application/octet-stream' })
    return {
      model_id: profile.id,
      label: profile.label,
      short_label: profile.short_label,
      description: profile.description,
      weights_filename: basename(path),
      weights_url: fileName,
      size_bytes: source.length,
      sha256: profile.sha256,
      model_format: 'onnx' as const,
      engine: 'ONNX Runtime Web',
      input_size: profile.input_size,
      class_count: profile.classes.length,
      recommended: profile.id === preferredId,
      classes: profile.classes,
    }
  })
  if (!models.length || new Set(models.map(model => model.model_id)).size !== models.length) {
    throw new Error('静态模型目录不能为空，模型 ID 必须唯一。')
  }

  const samples = SAMPLES.map(([id, filename, label]) => {
    const source = readFileSync(join(root, LEGACY_DIRECTORY, 'test_images', filename))
    const fileName = `samples/${id}-${fingerprint(source).slice(0, 12)}${extname(filename)}`
    assets.push({ fileName, source, contentType: filename.endsWith('.png') ? 'image/png' : 'image/jpeg' })
    return { id, filename, label, image_url: fileName }
  })
  for (const filename of RUNTIME_FILES) {
    assets.push({
      fileName: `ort-runtime/${filename}`,
      source: readFileSync(join(root, 'frontend', 'node_modules', 'onnxruntime-web', 'dist', filename)),
      contentType: filename.endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
    })
  }
  const catalog: StaticCatalog = {
    schema_version: 1,
    default_model_id: (models.find(model => model.recommended) ?? models[0]).model_id,
    models,
    samples,
  }
  assets.push({ fileName: 'catalog.json', source: Buffer.from(JSON.stringify(catalog)), contentType: 'application/json' })
  return assets
}

/** 外链仅改变交付位置；仍核对本地模型，运行时整组使用同一个缓存版本。 */
export function createStaticDeployment(
  root = fileURLToPath(new URL('../', import.meta.url)),
  assetBaseUrl = '',
): StaticDeployment {
  let base: URL | undefined
  if (assetBaseUrl.trim()) {
    try {
      base = new URL(assetBaseUrl.trim())
    } catch {
      throw new Error('VITE_ASSET_BASE_URL 必须是完整的 HTTP 或 HTTPS 资源目录地址。')
    }
    if (!['http:', 'https:'].includes(base.protocol) || base.username || base.password || base.search || base.hash) {
      throw new Error('VITE_ASSET_BASE_URL 仅允许无凭据、查询参数或片段的 HTTP/HTTPS 地址。')
    }
    if (!base.pathname.endsWith('/')) base.pathname += '/'
  }
  const assets = createStaticAssets(root)
  if (!base) {
    return { siteAssets: assets, externalAssets: [], runtimeBaseUrl: 'ort-runtime/', uploadManifest: null }
  }
  const runtimeAssets = assets.filter(asset => asset.fileName.startsWith('ort-runtime/'))
  const runtimeHash = fingerprint(Buffer.from(runtimeAssets.map(asset =>
    `${asset.fileName}:${fingerprint(asset.source)}`).join('\n'))).slice(0, 12)
  const runtimeDirectory = `ort-runtime/${runtimeHash}/`
  const externalAssets = assets.filter(asset => /^(models|ort-runtime)\//.test(asset.fileName)).map(asset => ({
    ...asset,
    fileName: asset.fileName.replace(/^ort-runtime\//, runtimeDirectory),
  }))
  const siteAssets = assets.filter(asset => !/^(models|ort-runtime)\//.test(asset.fileName)).map(asset => {
    if (asset.fileName !== 'catalog.json') return asset
    const catalog = JSON.parse(asset.source.toString()) as StaticCatalog
    catalog.models = catalog.models.map(model => ({ ...model, weights_url: new URL(model.weights_url, base).href }))
    return { ...asset, source: Buffer.from(JSON.stringify(catalog)) }
  })
  const files = externalAssets.map(asset => ({
    file_name: asset.fileName,
    key: decodeURIComponent(new URL(asset.fileName, base).pathname.slice(1)),
    url: new URL(asset.fileName, base).href,
    size_bytes: asset.source.length,
    sha256: fingerprint(asset.source),
    content_type: asset.contentType,
    cache_control: 'public, max-age=31536000, immutable',
  }))
  const manifest = {
    schema_version: 1,
    asset_base_url: base.href,
    total_size_bytes: files.reduce((sum, file) => sum + file.size_bytes, 0),
    files,
  }
  return {
    siteAssets,
    externalAssets,
    runtimeBaseUrl: new URL(runtimeDirectory, base).href,
    uploadManifest: {
      fileName: 'upload-manifest.json',
      source: Buffer.from(JSON.stringify(manifest, null, 2) + '\n'),
      contentType: 'application/json',
    },
  }
}
