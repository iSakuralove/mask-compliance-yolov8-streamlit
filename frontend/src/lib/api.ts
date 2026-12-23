import { CLASSES } from './classes'
import type { EvaluationData, InferenceSource, ModelInfo, ModelOption, Prediction, Sample, Thresholds } from './types'

export class ApiError extends Error {
  constructor(message: string, public code: string, public requestId?: string) {
    super(message)
  }
}

export function validatePrediction(result: Prediction): Prediction {
  const counts = { with_mask: 0, without_mask: 0, mask_weared_incorrect: 0 }
  if (result.bbox_format !== 'xyxy' || result.bbox_coordinate_space !== 'original_image_pixels' ||
      !Number.isInteger(result.image_width) || result.image_width < 1 ||
      !Number.isInteger(result.image_height) || result.image_height < 1 || !Array.isArray(result.detections)) {
    throw new ApiError('检测结果的原图尺寸或坐标格式无效。', 'invalid_result', result.request_id)
  }
  for (const detection of result.detections) {
    const definition = CLASSES.find(item => item.id === detection.class_id)
    if (!definition || definition.name !== detection.class_name || definition.label !== detection.label_zh) {
      throw new ApiError('检测结果包含未知或不一致的类别，请检查模型契约。', 'unknown_class', result.request_id)
    }
    const box = detection.bbox
    if (!Number.isFinite(detection.confidence) || detection.confidence < 0 || detection.confidence > 1 ||
        !Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite) ||
        box[0] < 0 || box[1] < 0 || box[0] >= box[2] || box[1] >= box[3] ||
        box[2] > result.image_width || box[3] > result.image_height) {
      throw new ApiError('检测结果的置信度或原图坐标无效。', 'invalid_result', result.request_id)
    }
    counts[definition.name] += 1
  }
  if (result.summary.total !== result.detections.length || CLASSES.some(item => counts[item.name] !== result.summary[item.name])) {
    throw new ApiError('三分类统计与检测明细不一致。', 'invalid_summary', result.request_id)
  }
  return result
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const signal = options?.signal ? AbortSignal.any([options.signal, AbortSignal.timeout(120_000)]) : AbortSignal.timeout(120_000)
  let response: Response
  try {
    response = await fetch(`/api/v1${path}`, { ...options, signal })
  } catch (error) {
    if (options?.signal?.aborted) throw error
    throw new ApiError('无法连接推理服务，请检查后端运行状态后重试。', 'connection_failed')
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(body?.error?.message ?? `请求失败（HTTP ${response.status}），请重试。`, body?.error?.code ?? 'request_failed', body?.request_id)
  }
  return response.json() as Promise<T>
}

async function prediction(path: string, options: RequestInit): Promise<Prediction> {
  const started = performance.now()
  const result = validatePrediction(await request<Prediction>(path, options))
  return { ...result, client_elapsed_ms: performance.now() - started }
}

export const api = {
  kind: 'server' as const,
  health: (signal?: AbortSignal) => request<{ status: 'ready'; model: ModelInfo }>('/health', { signal }),
  models: (signal?: AbortSignal) => request<{ active_model_id: string; models: ModelOption[] }>('/models', { signal }),
  selectModel: (modelId: string, signal?: AbortSignal) => request<{ active_model_id: string; model: ModelInfo; models: ModelOption[] }>('/model/select', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model_id: modelId }), signal,
  }),
  samples: (signal?: AbortSignal) => request<{ samples: Sample[] }>('/samples', { signal }),
  evaluation: (signal?: AbortSignal) => request<EvaluationData>('/evaluation', { signal }),
  predictSample: (id: string, thresholds: Thresholds, signal?: AbortSignal) => prediction(`/samples/${encodeURIComponent(id)}/predict`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(thresholds), signal,
  }),
  predictFile: (file: Blob, thresholds: Thresholds, signal?: AbortSignal, _source?: InferenceSource) => {
    const form = new FormData()
    form.append('file', file, file instanceof File ? file.name : 'capture.jpg')
    form.append('conf', String(thresholds.conf))
    form.append('iou', String(thresholds.iou))
    form.append('include_original', 'true')
    return prediction('/predict/file', { method: 'POST', body: form, signal })
  },
  browserTelemetry: (payload: {
    model_id: string
    source: InferenceSource
    execution_provider: 'webgpu' | 'wasm'
    success: boolean
    inference_ms: number
    total_ms: number
    image_width: number
    image_height: number
    error_code?: string
  }) => request<{ accepted: boolean; request_id: string }>('/telemetry/browser-inference', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  }),
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : '检测失败，请重新选择输入后重试。'
}

export function downloadImage(result: Prediction): void {
  if (!result.annotation) return
  const link = document.createElement('a')
  link.href = result.annotation.data_url
  link.download = result.annotation.filename
  link.click()
}

export function downloadJson(result: Prediction): void {
  const { annotation: _annotation, original: _original, ...record } = result
  const url = URL.createObjectURL(new Blob([JSON.stringify(record, null, 2)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = 'mask_detection.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
