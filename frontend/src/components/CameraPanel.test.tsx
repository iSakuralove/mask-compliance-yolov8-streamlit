// @vitest-environment happy-dom
import { act } from "react";
import { createRoot } from "react-dom/client";
import type { Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CameraPanel } from "./CameraPanel";

const canvas = vi.hoisted(() => ({ onRendered: undefined as ((ready: boolean) => void) | undefined }));
vi.mock("./DetectionCanvas", () => ({
  DetectionCanvas: ({ onRendered }: { onRendered?: (ready: boolean) => void }) => {
    canvas.onRendered = onRendered;
    return <canvas />;
  },
}));

class Socket {
  static OPEN = 1;
  readyState = 1;
  onopen: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  send = vi.fn();
  close = vi.fn(() => { this.readyState = 3; });
  constructor(_url: string) { sockets.push(this); }
}
let sockets: Socket[];
let now: number;
let nextFrame: FrameRequestCallback | undefined;
let host: HTMLDivElement;
let root: Root;
let onError = vi.fn<(message: string) => void>();

beforeEach(async () => {
  sockets = [];
  now = 100;
  nextFrame = undefined;
  canvas.onRendered = undefined;
  onError = vi.fn<(message: string) => void>();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("WebSocket", Socket);
  vi.stubGlobal("requestAnimationFrame", vi.fn((callback: FrameRequestCallback) => {
    nextFrame = callback;
    return 1;
  }));
  vi.stubGlobal("cancelAnimationFrame", vi.fn());
  const media = new window.MediaStream();
  // 测试 DOM 保留真实 MediaStream 身份，轨道接口使用空的模拟设备。
  Object.assign(media, { getTracks: () => [], getVideoTracks: () => [] });
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(media) } });
  let urlId = 0;
  const OriginalURL = URL;
  vi.stubGlobal("URL", class extends OriginalURL {
    static createObjectURL() { return "blob:test-" + ++urlId; }
    static revokeObjectURL() { /* 模拟释放测试快照。 */ }
  });
  vi.spyOn(performance, "now").mockImplementation(() => now);
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    drawImage: vi.fn(),
  } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((callback) => {
    now += 5;
    callback(new Blob(["frame"], { type: "image/jpeg" }));
  });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => root.render(<CameraPanel
    options={{ model_id: "unified-pt", confidence: 0.4, iou: 0.45 }} onError={onError}
  />));
  Object.defineProperties(host.querySelector("video"), {
    videoWidth: { value: 640, configurable: true },
    videoHeight: { value: 480, configurable: true },
  });
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function startStream(): Promise<Socket> {
  const button = Array.from(host.querySelectorAll("button")).find((item) => item.textContent === "开始实时检测");
  if (!button) throw new Error("找不到实时检测按钮");
  await act(async () => button.click());
  const socket = sockets[0];
  if (!socket) throw new Error("摄像头模拟启动失败：" + JSON.stringify(onError.mock.calls));
  await act(async () => socket.onmessage?.(new MessageEvent("message", {
    data: JSON.stringify({ type: "configured" }),
  })));
  return socket;
}

async function receiveFrame(socket: Socket, id: number, received: number, rendered: number): Promise<void> {
  now = received;
  await act(async () => socket.onmessage?.(new MessageEvent("message", {
    data: JSON.stringify({ type: "result", frame_id: id, request_id: "test", model_id: "unified-pt",
      device: "cpu", width: 640, height: 480, detections: [], inference_ms: 1, service_ms: 2,
      summary: { total: 0, compliant: 0, non_compliant: 0, incorrect: 0, unknown: 0 } }),
  })));
  now = rendered;
  await act(async () => canvas.onRendered?.(true));
}

describe("摄像头显示指标", () => {
  it("端到端耗时包含采集编码和结果绘制", async () => {
    const socket = await startStream();
    await receiveFrame(socket, 0, 125, 135);
    expect(host.querySelector(".result-note")?.textContent).toContain("端到端 35 ms");
  });

  it("FPS 按实际绘制帧间隔计算而非单帧往返时间", async () => {
    const socket = await startStream();
    await receiveFrame(socket, 0, 125, 135);
    now = 150;
    await act(async () => nextFrame?.(now));
    await receiveFrame(socket, 1, 175, 185);
    expect(host.querySelector(".result-note")?.textContent).toContain("20.0 FPS");
  });
});
