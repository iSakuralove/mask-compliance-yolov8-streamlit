"""Check the running console in Chromium with the real backend."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import httpx
from PIL import Image
from playwright.sync_api import Browser, Page, Route, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CROWD = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit" / "test_images" / "demo_crowd_mixed.png"
PAGES = (("image", "图片检测"), ("evaluation", "模型评估"), ("camera", "拍照检测"), ("live", "实时媒体"))
VIEWPORTS = ((1920, 1080), (1440, 900), (760, 900))
TIMEOUT = 60_000
PANEL_SELECTORS = ".source-toolbar, .image-grid > .evidence-stage, .image-viewport, .detection-summary, .sample-strip, .evaluation-intro, .comparison-panel, .class-evaluation, .key-metrics, .media-stage, .media-controls"
MULTIPLE_FRAMES = re.compile(r"已完成 (?:[2-9]|\d{2,}) 帧")


class ScriptSources(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.sources: set[str] = set()
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "script" and (source := dict(attrs).get("src")):
            self.sources.add(source)


def open_page(page: Page, base_url: str, path: str, title: str) -> None:
    page.goto(f"{base_url}/#/{path}")
    expect(page.get_by_role("heading", level=1, name=title, exact=True)).to_be_visible()
    expect(page.get_by_role("link", name=title, exact=True)).to_have_attribute("aria-current", "page")


def capture_pages(page: Page, base_url: str, output: Path, viewports: list) -> None:
    for width, height in VIEWPORTS:
        page.set_viewport_size({"width": width, "height": height})
        for name, title in PAGES:
            open_page(page, base_url, name, title)
            if name == "image":
                expect(page.get_by_text("已完成", exact=True)).to_be_visible(timeout=TIMEOUT)
                expect(page.locator(".sample-button img")).to_have_count(6)
                page.wait_for_function("[...document.querySelectorAll('.detection-image img, .sample-button img')].every(img => img.complete && img.naturalWidth > 0)")
            elif name == "evaluation":
                expect(page.get_by_text("96.77%", exact=True)).to_be_visible(timeout=TIMEOUT)
                expect(page.locator(".comparison-table tbody tr")).to_have_count(4)
            page.evaluate("document.fonts.ready.then(() => true)")
            geometry = page.evaluate("""selector => ({
                viewport: [innerWidth, innerHeight], documentWidth: document.documentElement.scrollWidth,
                panels: [...document.querySelectorAll(selector)].filter(element => element.getClientRects().length)
                    .map(element => ({name: element.className, rect: element.getBoundingClientRect().toJSON()})),
            })""", PANEL_SELECTORS)
            viewports.append({"page": name, **geometry})
            assert geometry["documentWidth"] <= width, f"{name} overflows at {width}px"
            if name == "image":
                captions = page.locator(".display-detection-caption > span")
                expect(captions).to_have_count(10)
                assert captions.evaluate_all("""captions => captions.every((caption, index) => {
                    const bounds = caption.closest('.detection-overlay').getBoundingClientRect()
                    const rect = caption.getBoundingClientRect()
                    const clearOfNeighbors = captions.slice(index + 1).every(neighbor => {
                        const other = neighbor.getBoundingClientRect()
                        return rect.right <= other.left || rect.left >= other.right ||
                            rect.bottom <= other.top || rect.top >= other.bottom
                    })
                    return rect.left >= bounds.left - 0.5 && rect.right <= bounds.right + 0.5 &&
                        rect.top >= bounds.top - 0.5 && rect.bottom <= bounds.bottom + 0.5 &&
                        caption.scrollWidth <= caption.clientWidth + 1 && clearOfNeighbors
                })"""), f"Detection captions are clipped or overlap at {width}px"
            page.screenshot(path=output / f"{name}-{width}.png", animations="disabled")


def check_controls(page: Page, base_url: str, checks: dict) -> None:
    page.set_viewport_size({"width": 1920, "height": 1080})
    open_page(page, base_url, "image", "图片检测")
    page.get_by_role("button", name="收起侧栏").press("Enter")
    expect(page.get_by_role("button", name="展开侧栏")).to_have_attribute("aria-expanded", "false")
    page.get_by_role("link", name="模型评估", exact=True).press("Enter")
    expect(page.get_by_role("heading", level=1, name="模型评估")).to_be_visible()
    page.get_by_role("button", name="展开侧栏").press("Enter")
    checks["keyboard_navigation_with_collapsed_sidebar"] = True

    page.get_by_label("选择评估数据集").select_option("test_naj")
    expect(page.get_by_text("未评估", exact=True)).to_be_visible()
    page.get_by_label("选择评估数据集").select_option("val_kaggle")
    page.get_by_role("tab", name="ONNX", exact=True).click()
    expect(page.locator(".key-metrics").get_by_text("86.45%", exact=True)).to_be_visible()
    checks["historical_evaluation_filters"] = True

    open_page(page, base_url, "image", "图片检测")
    page.get_by_role("button", name="佩戴不规范场景", exact=True).click()
    expect(page.get_by_text("5 个检测框", exact=True)).to_be_visible(timeout=TIMEOUT)
    expect(page.locator(".class-count-row strong")).to_have_text(["2", "1", "2"])
    page.get_by_role("tab", name="原图", exact=True).click()
    expect(page.get_by_alt_text("佩戴不规范场景 · 原始图片")).to_be_visible()
    page.get_by_role("tab", name="检测图", exact=True).click()
    expect(page.get_by_alt_text("佩戴不规范场景 · 三分类中文检测标注")).to_be_visible()
    checks["sample_and_image_tabs"] = True

    page.get_by_label("上传检测图片").set_input_files(CROWD)
    expect(page.get_by_text("10 个检测框", exact=True)).to_be_visible(timeout=TIMEOUT)
    expect(page.locator(".class-count-row strong")).to_have_text(["7", "3", "0"])
    checks["real_file_upload"] = True
    with page.expect_download() as png:
        page.get_by_role("button", name="下载检测结果 PNG", exact=True).click()
    with Image.open(png.value.path()) as downloaded, Image.open(CROWD) as source:
        assert downloaded.format == "PNG" and downloaded.size == source.size
        downloaded.load()
    with page.expect_download() as metadata:
        page.get_by_role("button", name="JSON", exact=True).click()
    result = json.loads(metadata.value.path().read_text(encoding="utf-8"))
    assert result["summary"] == {"total": 10, "with_mask": 7, "without_mask": 3, "mask_weared_incorrect": 0}
    assert len(result["detections"]) == 10 and result["bbox_format"] == "xyxy"
    checks["downloaded_png_and_json_verified"] = True

    confidence = page.get_by_role("slider", name=re.compile("^Confidence"))
    with page.expect_response(lambda response: response.url.endswith("/api/v1/predict/file"), timeout=TIMEOUT) as changed:
        confidence.press("ArrowRight")
    expect(confidence).to_have_attribute("aria-valuenow", "0.41")
    assert changed.value.ok and changed.value.json()["parameters"]["conf"] == 0.41
    checks["keyboard_threshold_reaches_inference"] = True

    model_selector = page.get_by_label("选择推理模型")
    expect(model_selector.locator("option")).to_have_count(4)
    with page.expect_response(lambda response: response.url.endswith("/api/v1/model/select"), timeout=TIMEOUT) as selected:
        model_selector.select_option("unified_onnx")
    assert selected.value.ok
    expect(model_selector).to_have_value("unified_onnx")
    expect(page.locator(".stage-footer")).to_contain_text("自训三分类 ONNX", timeout=TIMEOUT)
    expect(page.get_by_text("10 个目标", exact=True)).to_be_visible(timeout=TIMEOUT)
    with page.expect_response(lambda response: response.url.endswith("/api/v1/model/select"), timeout=TIMEOUT) as restored:
        model_selector.select_option("unified_pt")
    assert restored.value.ok
    expect(model_selector).to_have_value("unified_pt")
    checks["model_selector_switches_onnx_and_restores_pt"] = True

    open_page(page, base_url, "camera", "拍照检测")
    page.get_by_role("button", name="开启摄像头", exact=True).click()
    expect(page.locator("[role=alert]")).to_contain_text(re.compile("摄像头访问被拒绝|未找到可用摄像头"))
    checks["camera_unavailable_is_explicit"] = True
    open_page(page, base_url, "live", "实时媒体")
    expect(page.get_by_text("选择视频或开启摄像头", exact=True)).to_be_visible()
    expect(page.locator(".live-metrics strong")).to_have_text(["—FPS", "—ms"])
    checks["live_empty_state"] = True


def make_media_fixtures(directory: Path) -> tuple[Path, Path]:
    camera = directory / "camera.y4m"
    video = directory / "upload.webm"
    for destination, args in ((camera, ["-t", "1"]), (video, ["-t", "5", "-c:v", "libvpx"])):
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-loop", "1", "-framerate", "12",
            "-i", str(CROWD), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            "-an", *args, str(destination),
        ], check=True, timeout=30)
    return camera, video


def check_media_controls(page: Page) -> None:
    for width, height in VIEWPORTS:
        page.set_viewport_size({"width": width, "height": height})
        assert page.locator(".media-controls").evaluate("""panel => {
            const downloads = panel.querySelector('.result-downloads').getBoundingClientRect()
            const bounds = panel.getBoundingClientRect()
            return downloads.bottom <= bounds.bottom && downloads.right <= bounds.right &&
                panel.scrollHeight <= panel.clientHeight + 1 && document.documentElement.scrollWidth <= innerWidth
        }"""), f"Media result controls overflow at {width}px"
    page.set_viewport_size({"width": 1920, "height": 1080})


def check_media(page: Page, base_url: str, video: Path, output: Path, record: dict) -> None:
    open_page(page, base_url, "camera", "拍照检测")
    page.get_by_role("button", name="开启摄像头", exact=True).click()
    expect(page.get_by_text("相机已就绪", exact=True)).to_be_visible()
    with page.expect_response(lambda response: response.url.endswith("/api/v1/predict/file"), timeout=TIMEOUT) as capture:
        page.get_by_role("button", name="拍照并检测", exact=True).click()
    response = capture.value
    assert response.ok
    prediction = response.json()
    assert prediction["summary"]["total"] > 0
    expect(page.get_by_alt_text("拍照三分类检测结果")).to_be_visible(timeout=TIMEOUT)
    check_media_controls(page)
    record["camera_capture"] = {key: prediction[key] for key in ("request_id", "summary", "device")}
    page.screenshot(path=output / "camera-fake-device-result.png", animations="disabled")
    page.get_by_role("button", name="关闭", exact=True).click()
    assert page.locator("video").evaluate("video => video.srcObject === null")
    record["checks"]["fake_camera_capture_and_release"] = True

    open_page(page, base_url, "live", "实时媒体")
    page.get_by_role("button", name="打开摄像头", exact=True).click()
    expect(page.get_by_text("相机已就绪", exact=True)).to_be_visible()
    page.get_by_role("button", name="开始检测", exact=True).click()
    frame_count = page.locator(".live-controls .counting-note")
    expect(frame_count).to_contain_text(MULTIPLE_FRAMES, timeout=TIMEOUT)
    expect(page.get_by_role("img", name="最近完成帧的三分类检测标注")).to_be_visible()
    check_media_controls(page)
    record["camera_stream"] = frame_count.inner_text()
    page.screenshot(path=output / "live-fake-device-result.png", animations="disabled")
    page.get_by_role("button", name="暂停检测", exact=True).click()
    expect(page.get_by_text("检测已暂停", exact=True)).to_be_visible()
    frame_id = page.locator(".live-annotation").get_attribute("data-frame-id")
    with page.expect_download() as png:
        page.get_by_role("button", name="下载检测结果 PNG", exact=True).click()
    with Image.open(png.value.path()) as downloaded:
        assert downloaded.format == "PNG"
        assert downloaded.size == tuple(page.locator(".live-annotation").evaluate("canvas => [canvas.width, canvas.height]"))
    with page.expect_download() as json_download:
        page.get_by_role("button", name="JSON", exact=True).click()
    downloaded_json = json.loads(Path(json_download.value.path()).read_text(encoding="utf-8"))
    assert str(downloaded_json["frame_id"]) == frame_id
    assert "annotation" not in downloaded_json and "original" not in downloaded_json
    assert downloaded_json["processing_ms"]["render"] == downloaded_json["processing_ms"]["encode"] == 0
    record["checks"]["live_canvas_png_and_json_downloads_match_frame"] = True
    page.get_by_role("button", name="继续检测", exact=True).click()
    expect(frame_count).to_contain_text(MULTIPLE_FRAMES, timeout=TIMEOUT)
    page.get_by_role("button", name="停止检测", exact=True).click()
    assert page.locator(".live-preview").evaluate("video => video.srcObject === null")
    record["checks"]["fake_camera_stream_pause_resume_release"] = True

    page.get_by_label("上传检测视频").set_input_files(video)
    expect(page.get_by_text("视频已就绪", exact=True)).to_be_visible()
    page.get_by_role("button", name="开始检测", exact=True).click()
    expect(frame_count).to_contain_text(MULTIPLE_FRAMES, timeout=TIMEOUT)
    record["local_video_stream"] = frame_count.inner_text()
    page.get_by_role("button", name="暂停检测", exact=True).click()
    expect(page.get_by_label("视频播放进度")).to_be_enabled()
    page.get_by_role("button", name="停止检测", exact=True).click()
    expect(page.get_by_label("视频播放进度")).to_have_value("0")
    record["checks"]["local_video_stream_pause_and_reset"] = True
    record["checks"]["media_result_controls_contained_at_three_widths"] = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:5180")
    parser.add_argument("--browser-channel", default=None, help="Optional installed browser channel, for example msedge")
    parser.add_argument("--verify-build", action="store_true", help="Check that the server delivers the local Vite build")
    parser.add_argument("--with-media", action="store_true", help="Generate camera and video fixtures with FFmpeg")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")
    origin = urlsplit(base_url).netloc
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "reports" / "phase2" / "ui" / timestamp
    output.mkdir(parents=True)
    record = {"execution_type": "headless_chromium_real_backend", "base_url": base_url, "viewports": [],
              "checks": {}, "page_errors": [], "external_requests": [], "passed": False}
    direct_scripts: set[str] = set()
    injected_scripts: set[str] = set()
    blocked_requests: list[tuple[str, str]] = []

    def local_only(route: Route) -> None:
        url = urlsplit(route.request.url)
        if url.scheme in {"http", "https"} and url.netloc != origin:
            blocked_requests.append((route.request.url, route.request.resource_type))
            route.abort()
        else:
            route.continue_()

    def new_page(browser: Browser, permissions: list[str]) -> Page:
        context = browser.new_context(viewport={"width": 1920, "height": 1080}, permissions=permissions)
        context.route("**/*", local_only)
        page = context.new_page()
        page.on("pageerror", lambda error: record["page_errors"].append(str(error)))
        document = page.goto(base_url + "/")
        assert document and document.ok
        # Local browser software can insert scripts into the received document.
        injected_scripts.update(ScriptSources(document.text()).sources - direct_scripts)
        return page

    try:
        direct_document = httpx.get(base_url + "/", trust_env=False, timeout=10)
        direct_document.raise_for_status()
        direct_scripts = ScriptSources(direct_document.text).sources
        if args.verify_build:
            record["checks"]["served_index_matches_local_build"] = (
                direct_document.content == (ROOT / "frontend" / "dist" / "index.html").read_bytes()
            )
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=args.browser_channel, headless=True)
            record["browser_version"] = browser.version
            page = new_page(browser, [])
            capture_pages(page, base_url, output, record["viewports"])
            record["checks"]["twelve_page_viewports_and_readable_captions"] = True
            check_controls(page, base_url, record["checks"])
            browser.close()
            if args.with_media:
                with TemporaryDirectory(prefix="phase2-media-") as directory:
                    camera, video = make_media_fixtures(Path(directory))
                    browser = playwright.chromium.launch(channel=args.browser_channel, headless=True, args=[
                        "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                        f"--use-file-for-fake-video-capture={camera}",
                    ])
                    check_media(new_page(browser, ["camera"]), base_url, video, output, record)
                    browser.close()
        record["checks"]["no_page_errors"] = not record["page_errors"]
        record["checks"]["no_unexplained_external_requests"] = all(
            kind == "script" and url in injected_scripts for url, kind in blocked_requests
        )
        record["passed"] = all(record["checks"].values())
    except Exception as error:
        record["failure"] = str(error)
        raise
    finally:
        for url, kind in blocked_requests:
            target = urlsplit(url)
            record["external_requests"].append({
                "origin": f"{target.scheme}://{target.netloc}", "resource_type": kind,
                "present_only_in_browser_document": kind == "script" and url in injected_scripts,
                "blocked": True,
            })
        path = output / "ui-record.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"record": str(path), "passed": record["passed"], "checks": record["checks"]}, ensure_ascii=False))
    if not record["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
