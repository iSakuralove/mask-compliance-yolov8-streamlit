import type {
  DetectionOptions,
  DetectionResult,
  EvaluationResponse,
  ExampleInfo,
  ModelInfo,
  VideoJob,
} from "../types";

const API_PREFIX = import.meta.env.VITE_API_BASE ?? "";

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId?: string;

  constructor(status: number, code: string, message: string, requestId?: string) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

async function parseResponseError(response: Response): Promise<ApiClientError> {
  let payload: { error?: { code?: string; message?: string }; request_id?: string } = {};
  try {
    payload = (await response.json()) as typeof payload;
  } catch {
    // 返回体损坏时使用稳定的通用错误，不把 HTML 或后端路径展示给用户。
  }
  return new ApiClientError(
    response.status,
    payload.error?.code ?? "REQUEST_FAILED",
    payload.error?.message ?? "请求失败，请稍后重试。",
    payload.request_id,
  );
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API_PREFIX + path, init);
  if (!response.ok) {
    throw await parseResponseError(response);
  }
  return (await response.json()) as T;
}

export async function fetchModels(): Promise<ModelInfo[]> {
  return requestJson<ModelInfo[]>("/api/v1/models");
}

export async function fetchExamples(): Promise<ExampleInfo[]> {
  return requestJson<ExampleInfo[]>("/api/v1/examples");
}

export async function fetchEvaluation(): Promise<EvaluationResponse> {
  return requestJson<EvaluationResponse>("/api/v1/evaluation");
}

export async function fetchExampleFile(example: ExampleInfo, signal?: AbortSignal): Promise<File> {
  const response = await fetch(API_PREFIX + example.image_url, { signal });
  if (!response.ok) {
    throw await parseResponseError(response);
  }
  const blob = await response.blob();
  return new File([blob], example.name, { type: blob.type || "image/png" });
}

export async function detectImage(
  file: File,
  options: DetectionOptions,
  signal?: AbortSignal,
): Promise<DetectionResult> {
  const body = new FormData();
  body.append("file", file);
  body.append("model_id", options.model_id);
  body.append("confidence", String(options.confidence));
  body.append("iou", String(options.iou));
  return requestJson<DetectionResult>("/api/v1/detections/image", { method: "POST", body, signal });
}

export async function createVideo(file: File, options: DetectionOptions): Promise<VideoJob> {
  const body = new FormData();
  body.append("file", file);
  body.append("model_id", options.model_id);
  body.append("confidence", String(options.confidence));
  body.append("iou", String(options.iou));
  return requestJson<VideoJob>("/api/v1/videos", { method: "POST", body });
}

export async function fetchVideo(jobId: string, signal?: AbortSignal): Promise<VideoJob> {
  return requestJson<VideoJob>("/api/v1/videos/" + encodeURIComponent(jobId), { signal });
}

export async function cancelVideo(jobId: string): Promise<VideoJob> {
  return requestJson<VideoJob>("/api/v1/videos/" + encodeURIComponent(jobId), { method: "DELETE" });
}

export function assetUrl(path: string): string {
  return API_PREFIX + path;
}

export function streamUrl(): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = window.location.host || "127.0.0.1:5173";
  const base = import.meta.env.VITE_API_BASE as string | undefined;
  if (base) {
    const url = new URL(base, window.location.origin);
    return (url.protocol === "https:" ? "wss:" : "ws:") + "//" + url.host + "/api/v1/streams/detect";
  }
  return protocol + "//" + host + "/api/v1/streams/detect";
}
