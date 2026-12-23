import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClientError, detectImage, fetchExampleFile, fetchModels } from "./client";
import type { DetectionOptions } from "../types";

const options: DetectionOptions = { model_id: "unified-pt", confidence: 0.55, iou: 0.35 };

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("HTTP API 客户端", () => {
  it("更换示例时可中止仍在加载的图片请求", async () => {
    const controller = new AbortController();
    const example = { id: "crowd", name: "多人示例", image_url: "/api/v1/examples/crowd/image" };
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new DOMException("请求已取消", "AbortError")), { once: true });
    }));
    vi.stubGlobal("fetch", fetchMock);

    const pending = fetchExampleFile(example, controller.signal);
    expect(fetchMock).toHaveBeenCalledWith(example.image_url, { signal: controller.signal });
    controller.abort();

    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
  });

  it("发送检测文件和独立参数，不覆盖浏览器生成的 multipart boundary", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ request_id: "req-1", detections: [] }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const image = new File([new Uint8Array([1, 2, 3])], "sample.png", { type: "image/png" });

    await detectImage(image, options);

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const body = init.body as FormData;
    expect(url).toBe("/api/v1/detections/image");
    expect((body.get("file") as File).name).toBe("sample.png");
    expect(body.get("model_id")).toBe("unified-pt");
    expect(body.get("confidence")).toBe("0.55");
    expect(body.get("iou")).toBe("0.35");
    expect(new Headers(init.headers).has("content-type")).toBe(false);
  });

  it("把服务端结构化错误转换为可识别异常", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: { code: "INVALID_IMAGE", message: "图片损坏。" },
            request_id: "trace-4",
          }),
          { status: 422 },
        ),
      ),
    );

    await expect(fetchModels()).rejects.toMatchObject({
      name: "ApiClientError",
      status: 422,
      code: "INVALID_IMAGE",
      requestId: "trace-4",
      message: "图片损坏。",
    });
  });

  it("非 JSON 错误响应使用安全的通用提示", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html>internal path</html>", { status: 502 })));

    await expect(fetchModels()).rejects.toBeInstanceOf(ApiClientError);
    await expect(fetchModels()).rejects.toMatchObject({
      status: 502,
      code: "REQUEST_FAILED",
      message: "请求失败，请稍后重试。",
    });
  });
});
