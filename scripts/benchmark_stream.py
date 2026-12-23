"""用浏览器完成帧统计实时吞吐量，保留服务阶段耗时和响应大小。"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from playwright.sync_api import sync_playwright


def p95(values: list[float]) -> float:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.video.is_file() or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("需要有效的视频文件和大于零的采样时长。")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script("""
            window.__streamRecords = [];
            const NativeWebSocket = window.WebSocket;
            window.WebSocket = class extends NativeWebSocket {
                constructor(...args) {
                    super(...args);
                    this.addEventListener('message', event => {
                        const message = JSON.parse(event.data);
                        if (message.type === 'result') {
                            const result = message.result;
                            window.__streamRecords.push({at: performance.now(), frame_id: message.frame_id,
                                inference: result.timing_ms.inference, processing: result.processing_ms,
                                response_bytes: new Blob([event.data]).size,
                                images_returned: 'annotation' in result || 'original' in result,
                                summary: result.summary, model_id: result.model_id});
                        }
                    });
                }
            };
        """)
        page.goto(args.base_url.rstrip("/") + "/#/live")
        page.get_by_label("上传检测视频").set_input_files(args.video)
        page.locator(".live-preview").evaluate("video => { video.loop = true }")
        page.get_by_role("button", name="开始检测", exact=True).click(timeout=30_000)
        page.wait_for_function("window.__streamRecords.length >= 3", timeout=45_000)
        page.wait_for_timeout(args.seconds * 1000)
        page.get_by_role("button", name="暂停检测", exact=True).click()
        frames = page.evaluate("window.__streamRecords")
        measured = frames[2:]
        if len(measured) < 2:
            raise RuntimeError("完成帧不足，无法计算帧率。")
        span = measured[-1]["at"] - measured[0]["at"]
        intervals = [b["at"] - a["at"] for a, b in zip(measured, measured[1:])]
        record = {
            "base_url": args.base_url, "browser": browser.version,
            "scope": "Headless Chromium; uploaded local video looped; first two completed frames excluded; no physical camera.",
            "frames": len(measured), "observed_seconds": span / 1000,
            "completed_fps": (len(measured) - 1) * 1000 / span,
            "median_inference_ms": statistics.median(row["inference"] for row in measured),
            "median_processing_ms": {key: statistics.median(row["processing"][key] for row in measured) for key in measured[0]["processing"]},
            "p95_frame_interval_ms": p95(intervals),
            "p95_request_total_ms": p95([row["processing"]["request_total"] for row in measured]),
            "median_response_bytes": statistics.median(row["response_bytes"] for row in measured),
            "images_returned": any(row["images_returned"] for row in measured),
            "page_errors": errors, "samples": frames,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in record.items() if key != "samples"}, ensure_ascii=False))
        browser.close()
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
