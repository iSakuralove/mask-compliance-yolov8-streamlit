export type ClassName = 'with_mask' | 'without_mask' | 'mask_weared_incorrect'
export type PageId = 'image' | 'camera' | 'live' | 'evaluation'

export interface Thresholds {
  conf: number
  iou: number
}

export interface ModelInfo {
  model_id: string
  display_name: string
  engine: string
  class_count: number
  contract_id: string
  weights_path: string
  sha256: string
  task: string
  model_format: string
  input_shape: number[]
  device: string
  device_name: string
  checkpoint_ultralytics_version: string | null
  runtime_ultralytics_version: string
  runtime_torch_version: string
  runtime_python_version: string
  class_names: Record<string, string>
  raw_class_names: Record<string, string>
}

export interface ModelOption {
  model_id: string
  label: string
  short_label: string
  description: string
  weights_filename: string
  model_format: 'pt' | 'onnx'
  engine: string
  input_size: number
  class_count: number
  recommended: boolean
  classes: { id: number; name: string; label_zh: string; semantic_id: number }[]
  available: boolean
  availability_error?: string
  active?: boolean
}

export interface Detection {
  class_id: 0 | 1 | 2
  class_name: ClassName
  label_zh: string
  confidence: number
  bbox: [number, number, number, number]
}

export interface Summary extends Record<ClassName, number> {
  total: number
}

export interface EncodedImage {
  mime_type: 'image/png'
  data_url: string
  filename: string
}

export interface FramePrediction {
  request_id: string
  model_id: string
  model_label: string
  engine: string
  image_width: number
  image_height: number
  bbox_format: 'xyxy'
  bbox_coordinate_space: 'original_image_pixels'
  detections: Detection[]
  summary: Summary
  timing_ms: { preprocess: number; inference: number; postprocess: number; total: number }
  device: string
  counting_unit: 'detection_boxes'
  contract_id: string
  parameters: Thresholds & { input_size: number }
  processing_ms: Record<string, number>
  client_elapsed_ms?: number
  frame_id?: number
  client_timing_ms?: { capture: number; queue: number; round_trip: number; render: number; total: number }
}

export interface Prediction extends FramePrediction {
  annotation: EncodedImage
  original: EncodedImage | null
}

export interface Sample {
  id: string
  filename: string
  label: string
  image_url: string
}

export interface Metrics {
  precision: number
  recall: number
  mAP50: number
  mAP50_95: number
  infer_ms?: number
}

export interface EvaluationSplit {
  dataset: 'val_kaggle' | 'test_naj'
  engine: 'pt' | 'onnx'
  model: string
  images: number
  boxes: number
  metrics: Metrics
  classes: { class_id: number; class_name: ClassName; label_zh: string; boxes: number; metrics: Metrics | null }[]
}

export interface ComparisonRow {
  id: string
  label: string
  engine: string
  class_count: number
  recommended: boolean
  metric_name: string
  street: { value: number; dataset: string; images: number }
  portrait: { value: number; dataset: string; images: number }
  infer_ms: number | null
  source: string
}

export interface TrainingPoint {
  epoch: number
  elapsed_s: number
  precision: number
  recall: number
  map50: number
  map50_95: number
  train_box_loss: number
  train_cls_loss: number
  train_dfl_loss: number
  val_box_loss: number
  val_cls_loss: number
  val_dfl_loss: number
}

export interface EvaluationData {
  execution_type: 'historical_report'
  hardware: { gpu: string; cuda: string }
  comparison: ComparisonRow[]
  evaluations: EvaluationSplit[]
  training: { epochs: number; elapsed_s: number; series: TrainingPoint[] }
  provenance: {
    copied_at_utc: string
    sources: Record<string, { original_path: string; sha256: string; size_bytes: number; original_file_modified_at_utc: string }>
  }
  assets: { name: string; url: string; available: boolean }[]
  notes: string[]
}
