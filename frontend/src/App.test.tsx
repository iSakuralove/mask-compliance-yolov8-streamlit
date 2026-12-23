// @vitest-environment happy-dom
import { act, StrictMode } from "react";
import { createRoot } from "react-dom/client";
import type { Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { ApiClientError, cancelVideo, createVideo, fetchEvaluation, fetchExamples, fetchModels, fetchVideo } from "./api/client";
import type { VideoJob } from "./types";

vi.mock("./api/client", async () => {
  const actual = await vi.importActual<typeof import("./api/client")>("./api/client");
  return { ...actual, cancelVideo: vi.fn(), createVideo: vi.fn(), fetchEvaluation: vi.fn(),
    fetchExamples: vi.fn(), fetchModels: vi.fn(), fetchVideo: vi.fn() };
});
vi.mock("./components/DetectionCanvas", () => ({ DetectionCanvas: () => <div /> }));

const job: VideoJob = {
  id: "video-test", status: "queued", frames_processed: 0, total_frames: 5, fps: 5,
  model_id: "unified-pt", latest: null, error: null, preview_url: null, preview_base64: null,
};
let host: HTMLDivElement;
let root: Root;

function button(label: string): HTMLButtonElement {
  const found = Array.from(host.querySelectorAll("button")).find((item) => item.textContent === label);
  if (!found) throw new Error("找不到按钮：" + label);
  return found;
}

async function click(label: string): Promise<void> {
  await act(async () => button(label).click());
}

async function selectFile(name = "first.mp4"): Promise<void> {
  const input = host.querySelector<HTMLInputElement>('input[type="file"]');
  if (!input) throw new Error("找不到视频上传控件");
  const transfer = new DataTransfer();
  transfer.items.add(new File(["video"], name, { type: "video/mp4" }));
  await act(async () => {
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

beforeEach(async () => {
  vi.resetAllMocks();
  vi.useFakeTimers();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.mocked(fetchModels).mockResolvedValue([{ id: "unified-pt", name: "测试模型", format: "pt",
    description: "测试", available: true, active: true, device: "cpu" }]);
  vi.mocked(fetchExamples).mockResolvedValue([]);
  vi.mocked(fetchEvaluation).mockResolvedValue({ source: "测试", rows: [], per_class: [], assets: [] });
  vi.mocked(createVideo).mockResolvedValue({ ...job });
  vi.mocked(fetchVideo).mockResolvedValue({ ...job });
  vi.mocked(cancelVideo).mockResolvedValue({ ...job, status: "cancelled" });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await act(async () => root.render(<StrictMode><App /></StrictMode>));
  await click("视频检测");
  await selectFile();
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  vi.clearAllTimers();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("视频任务生命周期", () => {
  it("上传响应在离页后返回时自动取消任务", async () => {
    let resolve!: (value: VideoJob) => void;
    const pending = new Promise<VideoJob>((accept) => { resolve = accept; });
    vi.mocked(createVideo).mockReturnValueOnce(pending);
    await click("开始处理");
    await click("模型评测");
    await act(async () => { resolve(job); await pending; });
    expect(cancelVideo).toHaveBeenCalledWith(job.id);
  });

  it("一次状态查询失败后继续轮询并显示完成", async () => {
    vi.mocked(fetchVideo)
      .mockRejectedValueOnce(new ApiClientError(503, "TEMPORARY_FAILURE", "暂时失败"))
      .mockResolvedValueOnce({ ...job, status: "succeeded", frames_processed: 5 });
    await click("开始处理");
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
    expect(host.querySelector('[role="alert"]')?.textContent).toContain("暂时失败");
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
    expect(fetchVideo).toHaveBeenCalledTimes(2);
    expect(host.querySelector(".status-pill")?.textContent).toBe("已完成");
    expect(button("开始处理").disabled).toBe(false);
    expect(host.querySelector('[role="alert"]')).toBeNull();
  });

  it("查询发现任务已丢失后允许重新上传", async () => {
    vi.mocked(fetchVideo).mockRejectedValueOnce(new ApiClientError(404, "VIDEO_NOT_FOUND", "任务已丢失"));
    await click("开始处理");
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
    expect(button("开始处理").disabled).toBe(false);
    await selectFile("second.mp4");
    expect(host.querySelector(".source-panel .panel-heading span")?.textContent).toBe("second.mp4");
  });

  it("取消时发现任务已丢失也清除旧任务", async () => {
    vi.mocked(cancelVideo).mockRejectedValueOnce(new ApiClientError(404, "VIDEO_NOT_FOUND", "任务已丢失"));
    await click("开始处理");
    await click("取消任务");
    expect(button("开始处理").disabled).toBe(false);
  });

  it("换文件时发现旧任务已丢失仍接受新文件", async () => {
    vi.mocked(cancelVideo).mockRejectedValueOnce(new ApiClientError(404, "VIDEO_NOT_FOUND", "任务已丢失"));
    await click("开始处理");
    await selectFile("second.mp4");
    expect(host.querySelector(".source-panel .panel-heading span")?.textContent).toBe("second.mp4");
    expect(button("开始处理").disabled).toBe(false);
  });
});
