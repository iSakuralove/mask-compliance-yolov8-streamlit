import { CLASSES } from './classes'
import type { Prediction } from './types'

export class InferenceError extends Error {
  constructor(message: string, public code: string, public requestId?: string) {
    super(message)
  }
}

export function validatePrediction(result: Prediction): Prediction {
  const counts = { with_mask: 0, without_mask: 0, mask_weared_incorrect: 0 }
  if (result.bbox_format !== 'xyxy' || result.bbox_coordinate_space !== 'original_image_pixels' ||
      !Number.isInteger(result.image_width) || result.image_width < 1 ||
      !Number.isInteger(result.image_height) || result.image_height < 1 || !Array.isArray(result.detections)) {
    throw new InferenceError('检测结果的原图尺寸或坐标格式无效。', 'invalid_result', result.request_id)
  }
  for (const detection of result.detections) {
    const definition = CLASSES.find(item => item.id === detection.class_id)
    if (!definition || definition.name !== detection.class_name || definition.label !== detection.label_zh) {
      throw new InferenceError('检测结果包含未知或不一致的类别，请检查模型契约。', 'unknown_class', result.request_id)
    }
    const box = detection.bbox
    if (!Number.isFinite(detection.confidence) || detection.confidence < 0 || detection.confidence > 1 ||
        !Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite) ||
        box[0] < 0 || box[1] < 0 || box[0] >= box[2] || box[1] >= box[3] ||
        box[2] > result.image_width || box[3] > result.image_height) {
      throw new InferenceError('检测结果的置信度或原图坐标无效。', 'invalid_result', result.request_id)
    }
    counts[definition.name] += 1
  }
  if (result.summary.total !== result.detections.length || CLASSES.some(item => counts[item.name] !== result.summary[item.name])) {
    throw new InferenceError('三分类统计与检测明细不一致。', 'invalid_summary', result.request_id)
  }
  return result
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
