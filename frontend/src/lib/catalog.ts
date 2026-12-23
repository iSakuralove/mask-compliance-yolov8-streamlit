import { InferenceError } from './inference'
import type { ModelOption, Sample, StaticCatalog } from './types'

/** 使用构建基路径，兼容域名根目录、项目子目录和相对路径部署。 */
export function staticUrl(path: string): string {
  const url = new URL(path, new URL(import.meta.env.BASE_URL, window.location.href))
  if (!['https:', 'http:'].includes(url.protocol)) {
    throw new InferenceError('静态资源地址必须使用 HTTP 或 HTTPS。', 'invalid_asset_url')
  }
  if (window.location.protocol === 'https:' && url.protocol === 'http:') {
    throw new InferenceError('HTTPS 页面需要 HTTPS 资源地址，请更换模型和运行时的资源域名。', 'insecure_asset_url')
  }
  return url.href
}

function isModel(value: unknown): value is ModelOption {
  if (!value || typeof value !== 'object') return false
  const model = value as Partial<ModelOption>
  return typeof model.model_id === 'string' && typeof model.label === 'string'
    && /^[a-z0-9_]+$/.test(model.model_id) && typeof model.description === 'string'
    && typeof model.engine === 'string' && typeof model.recommended === 'boolean'
    && typeof model.short_label === 'string' && typeof model.weights_filename === 'string'
    && typeof model.weights_url === 'string' && typeof model.sha256 === 'string'
    && typeof model.size_bytes === 'number' && Number.isSafeInteger(model.size_bytes) && model.size_bytes > 0
    && /^[a-f0-9]{64}$/.test(model.sha256) && model.model_format === 'onnx'
    && model.input_size === 640 && Array.isArray(model.classes) && model.classes.length > 0
    && model.class_count === model.classes.length
    && model.classes.every((item, index) => item && item.id === index
      && typeof item.name === 'string' && typeof item.label_zh === 'string'
      && [0, 1, 2].includes(item.semantic_id))
}

function isSample(value: unknown): value is Sample {
  if (!value || typeof value !== 'object') return false
  const sample = value as Partial<Sample>
  return typeof sample.id === 'string' && typeof sample.filename === 'string'
    && typeof sample.label === 'string' && typeof sample.image_url === 'string'
}

export async function loadStaticCatalog(signal?: AbortSignal): Promise<StaticCatalog> {
  const response = await fetch(staticUrl('catalog.json'), {
    signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(30_000)]) : AbortSignal.timeout(30_000),
    cache: 'no-cache',
  })
  if (!response.ok) throw new InferenceError('模型与示例目录读取失败，请重新加载页面。', 'catalog_unavailable')
  const value: unknown = await response.json()
  if (!value || typeof value !== 'object') throw new InferenceError('静态目录格式无效。', 'invalid_catalog')
  const catalog = value as Partial<StaticCatalog>
  if (catalog.schema_version !== 1 || !Array.isArray(catalog.models) || !catalog.models.length
    || !catalog.models.every(isModel) || !Array.isArray(catalog.samples) || !catalog.samples.every(isSample)
    || !catalog.models.some(model => model.model_id === catalog.default_model_id)
    || new Set(catalog.models.map(model => model.model_id)).size !== catalog.models.length
    || new Set(catalog.samples.map(sample => sample.id)).size !== catalog.samples.length) {
    throw new InferenceError('静态模型目录不符合 ONNX 推理契约。', 'invalid_catalog')
  }
  return {
    schema_version: 1,
    default_model_id: catalog.default_model_id!,
    models: catalog.models.map(model => ({ ...model, weights_url: staticUrl(model.weights_url) })),
    samples: catalog.samples.map(sample => ({ ...sample, image_url: staticUrl(sample.image_url) })),
  }
}
