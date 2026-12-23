export interface DetectionOptions {
  model_id: string;
  confidence: number;
  iou: number;
}

export interface Detection {
  class_id: number;
  raw_label: string;
  label: string;
  group: "compliant" | "non_compliant" | "incorrect" | "unknown";
  confidence: number;
  bbox_xyxy: [number, number, number, number];
}

export interface Summary {
  total: number;
  compliant: number;
  non_compliant: number;
  incorrect: number;
  unknown: number;
}

export interface DetectionResult {
  request_id: string;
  model_id: string;
  device: string;
  width: number;
  height: number;
  detections: Detection[];
  summary: Summary;
  inference_ms: number;
  service_ms: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  format: string;
  description: string;
  available: boolean;
  active: boolean;
  device: string;
}

export interface ExampleInfo {
  id: string;
  name: string;
  image_url: string;
}

export interface VideoJob {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  frames_processed: number;
  total_frames: number;
  fps: number;
  model_id: string;
  latest: DetectionResult | null;
  error: { code: string; message: string } | null;
  preview_url: string | null;
  preview_base64: string | null;
}

export interface EvaluationAsset {
  id: string;
  name: string;
  url: string;
}

export interface EvaluationRow {
  model: string;
  engine: string;
  kaggle_map50: string;
  naj_map50: string;
  inference_ms: string;
}

export interface EvaluationResponse {
  source: string;
  rows: EvaluationRow[];
  per_class: EvaluationClass[];
  assets: EvaluationAsset[];
}

export interface EvaluationClass {
  category: string;
  boxes: number;
  precision: string;
  recall: string;
  map50: string;
  map50_95: string;
}
