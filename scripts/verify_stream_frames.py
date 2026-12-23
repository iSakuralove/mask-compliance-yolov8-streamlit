"""用变化画面和延迟响应验证帧对应、发送背压与取消；不评估模型精度。"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from playwright.async_api import WebSocketRoute, async_playwright, expect


async def verify(base_url: str, directory: Path) -> dict:
    for index in range(80):
        color = (index * 43 % 256, index * 97 % 256, index * 31 % 256)
        Image.new("RGB", (320, 180), color).save(directory / f"frame-{index:03d}.png")
    video = directory / "changing-frames.webm"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-framerate", "10",
        "-i", str(directory / "frame-%03d.png"), "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", str(video),
    ], check=True, timeout=30)
    expected_pixels: dict[int, tuple] = {}
    wrong_id = False
    max_in_flight = 0
    errors: list[str] = []
    tasks: set[asyncio.Task] = set()
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        await page.add_init_script("""
            window.__paintedFrames = [];
            new MutationObserver(records => {
                for (const {target} of records) {
                    if (!(target instanceof HTMLCanvasElement) || !target.dataset.frameId) continue;
                    const pixel = target.getContext('2d').getImageData(target.width - 20, target.height - 20, 1, 1).data;
                    window.__paintedFrames.push({frame_id: Number(target.dataset.frameId), pixel: [...pixel].slice(0, 3)});
                }
            }).observe(document, {subtree: true, attributes: true, attributeFilter: ['data-frame-id']});
        """)

        def route_stream(socket: WebSocketRoute) -> None:
            in_flight = 0

            async def frame(payload: str | bytes) -> None:
                nonlocal in_flight, max_in_flight
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                assert isinstance(payload, bytes), "实时帧必须为二进制消息。"
                header_size = int.from_bytes(payload[:4], "big")
                metadata = json.loads(payload[4:4 + header_size].decode("utf-8"))
                frame_id = metadata["frame_id"]
                with Image.open(io.BytesIO(payload[4 + header_size:])) as image:
                    rgb = image.convert("RGB")
                    width, height = rgb.size
                    expected_pixels[frame_id] = rgb.getpixel((width - 20, height - 20))
                # 浏览器在等待期间继续采集变化画面，能够暴露提交画布被覆盖的问题。
                await asyncio.sleep(0.12)
                result = {
                    "request_id": f"test-{frame_id}", "model_id": "unified_pt", "model_label": "协议测试",
                    "engine": "test", "image_width": width, "image_height": height,
                    "bbox_format": "xyxy", "bbox_coordinate_space": "original_image_pixels",
                    "detections": [{"class_id": 0, "class_name": "with_mask", "label_zh": "已佩戴口罩",
                                    "confidence": 0.9, "bbox": [10, 60, 50, 100]}],
                    "summary": {"total": 1, "with_mask": 1, "without_mask": 0, "mask_weared_incorrect": 0},
                    "timing_ms": {"preprocess": 1, "inference": 2, "postprocess": 1, "total": 4},
                    "device": "test", "counting_unit": "detection_boxes", "contract_id": "protocol-test",
                    "parameters": {"conf": metadata["conf"], "iou": metadata["iou"], "input_size": 640},
                    "processing_ms": {"decode": 1, "predict": 4, "render": 0, "encode": 0, "total": 5, "request_total": 5},
                }
                in_flight -= 1
                socket.send(json.dumps({"type": "result", "frame_id": frame_id + int(wrong_id), "result": result}))

            def schedule_frame(payload: str | bytes) -> None:
                # WebSocketRoute 调用同步回调；显式创建任务使延迟期间仍能处理暂停。
                task = asyncio.create_task(frame(payload))
                tasks.add(task)
                task.add_done_callback(tasks.discard)

            socket.on_message(schedule_frame)
            socket.send(json.dumps({"type": "ready", "frame_protocol": "binary-v1", "max_frame_bytes": 5 * 1024 * 1024}))

        await page.route_web_socket("**/api/v1/stream", route_stream)
        await page.goto(base_url + "/#/live")
        await page.get_by_label("上传检测视频").set_input_files(video)
        await page.get_by_role("button", name="开始检测", exact=True).click()
        await page.wait_for_function("window.__paintedFrames.length >= 6")
        await page.get_by_role("button", name="暂停检测", exact=True).click()
        painted = await page.evaluate("window.__paintedFrames")
        await page.wait_for_timeout(250)
        paused = await page.evaluate("window.__paintedFrames.length") == len(painted)
        differences = [max(abs(a - b) for a, b in zip(row["pixel"], expected_pixels[row["frame_id"]], strict=True)) for row in painted]
        wrong_id = True
        await page.get_by_role("button", name="继续检测", exact=True).click()
        await expect(page.get_by_text("实时结果的帧编号不一致，请重新开始检测。", exact=True)).to_be_visible()
        await expect(page.get_by_role("img", name="最近完成帧的三分类检测标注")).to_be_hidden()
        checks = {
            "submitted_frame_pixels_match_results": max(differences) <= 10,
            "one_frame_in_flight": max_in_flight == 1,
            "pause_stops_canvas_updates": paused,
            "mismatched_frame_is_rejected": True,
            "no_page_errors": not errors,
        }
        record = {"execution_type": "chromium_changing_frames_with_delayed_test_server", "browser": browser.version,
                  "base_url": base_url, "checks": checks, "completed_frames": len(painted),
                  "maximum_channel_difference": max(differences), "maximum_frames_in_flight": max_in_flight,
                  "page_errors": errors, "passed": all(checks.values())}
        if tasks:
            await asyncio.gather(*tasks)
        await browser.close()
        return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("reports/phase2/performance/stream-frames.json"))
    args = parser.parse_args()
    with TemporaryDirectory(prefix="mask-frame-test-") as directory:
        record = asyncio.run(verify(args.base_url.rstrip("/"), Path(directory)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))
    if not record["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
