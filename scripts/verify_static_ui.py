"""在已启动的静态站点上执行真实 ONNX 推理与媒体验收，不启动或重启后端。"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urljoin, urlparse

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit"
EXPECTED = {
    "demo_crowd_mixed": {"total": 10, "with_mask": 7, "without_mask": 3, "mask_weared_incorrect": 0},
    "demo_incorrect_wear": {"total": 5, "with_mask": 2, "without_mask": 1, "mask_weared_incorrect": 2},
    "demo_mask_man": {"total": 1, "with_mask": 1, "without_mask": 0, "mask_weared_incorrect": 0},
    "demo_mask_woman": {"total": 1, "with_mask": 1, "without_mask": 0, "mask_weared_incorrect": 0},
    "demo_nomask_man": {"total": 1, "with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 0},
    "demo_nomask_woman": {"total": 1, "with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 0},
}


def result_download(page: Page, directory: Path, name: str) -> dict:
    button = page.get_by_role("button", name="JSON", exact=True)
    page.wait_for_function(
        "Array.from(document.querySelectorAll('button.json-download')).some(button => "
        "button.offsetParent !== null && !button.disabled)", timeout=120_000,
    )
    with page.expect_download() as downloaded:
        button.click()
    path = directory / f"{name}.json"
    downloaded.value.save_as(path)
    return json.loads(path.read_text(encoding="utf-8"))


def check_result(result: dict) -> None:
    assert result["device"] == "wasm"
    assert result["bbox_format"] == "xyxy"
    assert result["bbox_coordinate_space"] == "original_image_pixels"
    assert result["parameters"]["input_size"] == 640
    counts = {"with_mask": 0, "without_mask": 0, "mask_weared_incorrect": 0}
    for item in result["detections"]:
        counts[item["class_name"]] += 1
        x1, y1, x2, y2 = item["bbox"]
        assert 0 <= x1 < x2 <= result["image_width"]
        assert 0 <= y1 < y2 <= result["image_height"]
        assert 0 <= item["confidence"] <= 1
    assert result["summary"] == {"total": len(result["detections"]), **counts}


def wait_ready(page: Page) -> None:
    page.wait_for_function("document.body.innerText.includes('WASM CPU 已启用')", timeout=180_000)


def click_load_model(page: Page) -> None:
    button = page.get_by_role("button", name="加载模型", exact=True)
    button.wait_for(state="visible", timeout=30_000)
    button.click()


def choose_control(page: Page, label: str, value: str, option_label: str) -> None:
    control = page.get_by_label(label, exact=True)
    if control.evaluate("element => element.tagName === 'SELECT'"):
        control.select_option(value)
        return
    control.click()
    page.get_by_role("option", name=option_label, exact=True).click()


def selected_control_label(page: Page, label: str) -> str:
    control = page.get_by_label(label, exact=True)
    if control.evaluate("element => element.tagName === 'SELECT'"):
        return control.locator("option:checked").inner_text()
    return control.inner_text().strip()


def media_files(directory: Path) -> tuple[Path, Path]:
    """以仓库真实示例生成模拟摄像头和短视频，测试不采集用户摄像头。"""
    image = LEGACY / "test_images" / "demo_mask_man.jpg"
    camera = directory / "camera.y4m"
    video = directory / "video.webm"
    common = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-i", str(image),
              "-t", "12", "-vf", "scale=640:360", "-r", "10", "-pix_fmt", "yuv420p"]
    subprocess.run([*common, str(camera)], check=True)
    subprocess.run([*common, "-c:v", "libvpx-vp9", "-b:v", "300k", str(video)], check=True)
    return camera, video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:4173/")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--with-media", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="只验证默认模型、真实预测和网络独立性。")
    parser.add_argument("--browser-channel", default="", help="可选：指定本机浏览器通道（如 chrome 或 msedge）。")
    args = parser.parse_args()
    directory = args.output_dir or Path(tempfile.mkdtemp(prefix="mask-static-ui-"))
    directory.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/") + "/"
    report = {"execution_type": "real_onnx_inference_from_static_http", "base_url": base,
              "provider": "wasm", "checks": {}, "results": {}, "requests": [],
              "page_errors": [], "console_errors": []}

    def check(name: str, passed: bool = True) -> None:
        report["checks"][name] = bool(passed)
        print(f"{name}: {'passed' if passed else 'FAILED'}", flush=True)
        assert passed, name

    def record_page(context) -> Page:
        page = context.new_page()
        page.on("request", lambda request: report["requests"].append({"method": request.method, "url": request.url}))
        page.on("pageerror", lambda error: report["page_errors"].append(str(error)))
        page.on("console", lambda message: report["console_errors"].append(message.text) if message.type == "error" else None)
        return page

    try:
        launch_args = ["--disable-dev-shm-usage", "--autoplay-policy=no-user-gesture-required"]
        video = None
        if args.with_media:
            camera, video = media_files(directory)
            launch_args += ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                            f"--use-file-for-fake-video-capture={camera}"]
        with sync_playwright() as playwright:
            launch_kwargs = {"headless": True, "args": launch_args}
            if args.browser_channel:
                launch_kwargs["channel"] = args.browser_channel
            try:
                browser = playwright.chromium.launch(**launch_kwargs)
            except Exception:
                if args.browser_channel:
                    raise
                browser = None
                for fallback_channel in ("chrome", "msedge"):
                    try:
                        browser = playwright.chromium.launch(headless=True, args=launch_args, channel=fallback_channel)
                        break
                    except Exception:
                        continue
                if browser is None:
                    raise
            report["browser_version"] = browser.version

            def new_context():
                context = browser.new_context(viewport={"width": 1440, "height": 1000},
                                              permissions=["camera"], accept_downloads=True)
                context.add_init_script("Object.defineProperty(navigator, 'gpu', {value: undefined, configurable: true})")
                context.route("**/api/**", lambda route: route.abort())
                return context

            context = new_context()
            page = record_page(context)
            catalog_response = context.request.get(urljoin(base, "catalog.json"))
            assert catalog_response.ok
            catalog = catalog_response.json()
            check("four_static_onnx_models", len(catalog["models"]) == 4
                  and all(model["model_format"] == "onnx" for model in catalog["models"]))
            check("six_static_samples", len(catalog["samples"]) == 6)
            page.goto(base + "#/image", wait_until="domcontentloaded")
            page.get_by_role("button", name="加载模型", exact=True).wait_for(state="visible", timeout=30_000)
            page.wait_for_timeout(800)
            check("no_default_model_download_on_open",
                  not any(item["url"].endswith(".onnx") or item["url"].endswith(".wasm") for item in report["requests"]))
            page.screenshot(path=str(directory / "idle.png"), full_page=True)
            click_load_model(page)
            spinner = page.locator(".model-switcher .custom-select-spinner")
            if spinner.is_visible():
                no_overlap = page.evaluate("""() => {
                  const label = document.querySelector('.model-switcher .custom-select-label');
                  const icon = document.querySelector('.model-switcher .custom-select-spinner');
                  if (!label || !icon) return true;
                  return label.getBoundingClientRect().right <= icon.getBoundingClientRect().left + 0.5;
                }""")
                check("loading_spinner_does_not_overlap_label", bool(no_overlap))
            wait_ready(page)
            result = result_download(page, directory, "default")
            check_result(result)
            check("default_real_prediction", result["model_id"] == catalog["default_model_id"]
                  and result["summary"] == EXPECTED["demo_crowd_mixed"])
            report["results"]["default"] = result
            page.screenshot(path=str(directory / "image.png"), full_page=True)

            reload_request_start = len(report["requests"])
            page.reload(wait_until="domcontentloaded")
            wait_ready(page)
            reload_result = result_download(page, directory, "default-cached-reload")
            check_result(reload_result)
            check("cached_model_auto_applied_on_reload_without_redownload",
                  reload_result["model_id"] == catalog["default_model_id"]
                  and not any(item["url"].endswith(".onnx") for item in report["requests"][reload_request_start:]))

            if not args.smoke_only:
                for sample in catalog["samples"]:
                    page.get_by_role("button", name=sample["label"], exact=True).click()
                    result = result_download(page, directory, sample["id"])
                    check_result(result)
                    check(f"sample_{sample['id']}", result["summary"] == EXPECTED[sample["id"]])
                    report["results"][sample["id"]] = result

                for model in catalog["models"]:
                    choose_control(page, "选择推理模型", model["model_id"], model["weights_filename"])
                    if model["model_id"] != catalog["default_model_id"]:
                        click_load_model(page)
                    wait_ready(page)
                    result = result_download(page, directory, model["model_id"])
                    check_result(result)
                    check(f"model_{model['model_id']}", result["model_id"] == model["model_id"])

                default = next(model for model in catalog["models"] if model["model_id"] == catalog["default_model_id"])
                cached_switch_start = len(report["requests"])
                choose_control(page, "选择推理模型", default["model_id"], default["weights_filename"])
                wait_ready(page)
                check("cached_model_switch_skips_redownload",
                      not any(item["url"].endswith(".onnx") for item in report["requests"][cached_switch_start:]))
                page.get_by_label("上传检测图片", exact=True).set_input_files(str(LEGACY / "test_images" / "demo_incorrect_wear.png"))
                result = result_download(page, directory, "uploaded-image")
                check_result(result)
                check("uploaded_image_local_inference", result["summary"] == EXPECTED["demo_incorrect_wear"])
                with page.expect_download() as downloaded:
                    page.get_by_role("button", name="下载检测结果 PNG", exact=True).click()
                png = directory / "annotation.png"
                downloaded.value.save_as(png)
                with Image.open(png) as image:
                    check("downloaded_png_dimensions", image.size == (result["image_width"], result["image_height"]))

                for width in (1920, 1440, 760):
                    page.set_viewport_size({"width": width, "height": 1080})
                    check(f"no_horizontal_overflow_{width}", page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"))
                page.set_viewport_size({"width": 1440, "height": 1000})
                choose_control(page, "选择浏览器模型来源", "local", "本地 ONNX 文件")
                page.get_by_label("选择本地 ONNX 模型", exact=True).set_input_files(str(LEGACY / "model" / default["weights_filename"]))
                wait_ready(page)
                result = result_download(page, directory, "local-model")
                check_result(result)
                check("local_onnx_file_inference", result["model_id"] == default["model_id"])
                page.evaluate("""() => {
                  const digest = crypto.subtle.digest.bind(crypto.subtle);
                  window.staticTestDigest = digest;
                  crypto.subtle.digest = async (...args) => {
                    const value = await digest(...args);
                    await new Promise(resolve => setTimeout(resolve, 800));
                    return value;
                  };
                }""")
                page.get_by_label("选择本地 ONNX 模型", exact=True).set_input_files(str(LEGACY / "model" / default["weights_filename"]))
                choose_control(page, "选择浏览器模型来源", "site", "网站模型")
                page.wait_for_timeout(1600)
                check("late_file_verification_does_not_override_source",
                      selected_control_label(page, "选择浏览器模型来源") == "网站模型")
                page.evaluate("() => { crypto.subtle.digest = window.staticTestDigest }")
                wait_ready(page)
                choose_control(page, "选择浏览器模型来源", "local", "本地 ONNX 文件")
                page.get_by_label("选择本地 ONNX 模型", exact=True).set_input_files(
                    {"name": "wrong.onnx", "mimeType": "application/octet-stream", "buffer": b"invalid model"})
                page.get_by_role("alert").wait_for()
                check("unverified_local_model_rejected")
                page.get_by_label("选择本地 ONNX 模型", exact=True).set_input_files(str(LEGACY / "model" / default["weights_filename"]))
                wait_ready(page)

                if args.with_media:
                    choose_control(page, "选择浏览器模型来源", "site", "网站模型")
                    wait_ready(page)
                    page.get_by_role("link", name="拍照检测", exact=True).click()
                    page.get_by_role("button", name="打开摄像头", exact=True).click()
                    page.wait_for_function("Array.from(document.querySelectorAll('video')).some(v => v.videoWidth > 0 && v.readyState >= 2)")
                    preview = page.locator("video.camera-preview")
                    preview.evaluate("v => { window.staticCameraStream = v.srcObject }")
                    page.get_by_role("button", name="拍照并检测", exact=True).click()
                    result = result_download(page, directory, "camera")
                    check_result(result)
                    check("fake_camera_real_inference", result["summary"]["total"] > 0)
                    check("camera_preview_and_result_visible", preview.is_visible()
                          and not preview.evaluate("v => v.hidden")
                          and page.get_by_alt_text("拍照三分类检测结果", exact=True).is_visible())
                    current_time = preview.evaluate("v => v.currentTime")
                    page.wait_for_function("time => document.querySelector('video.camera-preview').currentTime > time + 0.15",
                                           arg=current_time, timeout=10_000)
                    check("camera_preview_keeps_playing", preview.evaluate("v => !v.paused && v.srcObject === window.staticCameraStream && v.srcObject.getVideoTracks().every(track => track.readyState === 'live')"))
                    live_view = page.get_by_role("group", name="实时取景", exact=True)
                    photo_view = page.get_by_role("group", name="本次拍照结果", exact=True)
                    live_bounds, photo_bounds = live_view.bounding_box(), photo_view.bounding_box()
                    check("camera_desktop_views_do_not_overlap", live_bounds is not None and photo_bounds is not None
                          and live_bounds["x"] + live_bounds["width"] <= photo_bounds["x"])
                    page.screenshot(path=str(directory / "camera.png"), full_page=True)
                    page.get_by_role("button", name="查看原始画面", exact=True).click()
                    check("camera_original_keeps_preview_visible", page.get_by_alt_text("拍照原图", exact=True).is_visible()
                          and preview.is_visible() and not preview.evaluate("v => v.paused"))
                    page.get_by_role("button", name="查看标注图", exact=True).click()
                    page.set_viewport_size({"width": 390, "height": 844})
                    live_bounds, photo_bounds = live_view.bounding_box(), photo_view.bounding_box()
                    check("camera_mobile_views_do_not_overlap", live_bounds is not None and photo_bounds is not None
                          and live_bounds["y"] + live_bounds["height"] <= photo_bounds["y"]
                          and preview.is_visible() and page.get_by_alt_text("拍照三分类检测结果", exact=True).is_visible())
                    check("camera_mobile_has_no_horizontal_overflow", page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"))
                    page.screenshot(path=str(directory / "camera-390.png"), full_page=True)
                    page.set_viewport_size({"width": 1440, "height": 1000})
                    page.get_by_role("button", name="清除检测结果", exact=True).click()
                    check("camera_clear_keeps_preview", preview.is_visible() and photo_view.count() == 0
                          and not page.get_by_role("button", name="JSON", exact=True).is_enabled())
                    page.get_by_role("button", name="拍照并检测", exact=True).click()
                    next_result = result_download(page, directory, "camera-recaptured")
                    check_result(next_result)
                    check("camera_recapture_updates_result", next_result["request_id"] != result["request_id"]
                          and next_result["summary"]["total"] > 0 and preview.is_visible())
                    page.get_by_role("button", name="关闭摄像头", exact=True).first.click()
                    check("camera_stop_releases_stream", preview.evaluate("v => v.srcObject === null && window.staticCameraStream.getTracks().every(track => track.readyState === 'ended')"))
                    check("camera_stop_preserves_result", page.get_by_alt_text("拍照三分类检测结果", exact=True).is_visible()
                          and page.get_by_role("button", name="JSON", exact=True).is_enabled())
                    page.get_by_role("button", name="打开摄像头", exact=True).click()
                    page.wait_for_function("document.querySelector('video.camera-preview').videoWidth > 0 && document.querySelector('video.camera-preview').readyState >= 2")
                    check("camera_restart_clears_old_result", preview.is_visible() and photo_view.count() == 0
                          and not page.get_by_role("button", name="JSON", exact=True).is_enabled())

                    page.get_by_role("link", name="实时媒体", exact=True).click()
                    page.get_by_role("button", name="打开摄像头", exact=True).click()
                    page.wait_for_function("Array.from(document.querySelectorAll('video')).some(v => v.videoWidth > 0 && v.readyState >= 2)")
                    page.get_by_role("button", name="开始检测", exact=True).click()
                    result = result_download(page, directory, "live-camera")
                    check_result(result)
                    check("live_camera_real_inference", result["summary"]["total"] > 0)
                    page.get_by_role("button", name="关闭摄像头", exact=True).click()
                    check("camera_stop_clears_summary", not page.get_by_role("button", name="JSON", exact=True).is_enabled()
                          and page.get_by_text("当前帧检测框 · 已完成 0 帧", exact=True).is_visible())
                    page.get_by_label("上传检测视频", exact=True).set_input_files(str(video))
                    page.wait_for_function("Array.from(document.querySelectorAll('video')).some(v => v.videoWidth > 0 && v.readyState >= 2)")
                    page.get_by_role("button", name="播放视频", exact=True).click()
                    page.wait_for_function("!document.querySelector('video.live-preview').paused && document.querySelector('video.live-preview').currentTime > 0")
                    check("standalone_video_playback", not page.get_by_role("button", name="JSON", exact=True).is_enabled())
                    page.get_by_role("button", name="暂停视频", exact=True).click()
                    check("standalone_video_pause", page.locator("video.live-preview").evaluate("v => v.paused")
                          and not page.get_by_role("button", name="JSON", exact=True).is_enabled())
                    page.get_by_role("button", name="后退 5 秒", exact=True).click()
                    page.get_by_role("button", name="快进 5 秒", exact=True).click()
                    check("video_forward_5_seconds", abs(page.locator("video.live-preview").evaluate("v => v.currentTime") - 5) < 0.2)
                    page.get_by_role("button", name="后退 5 秒", exact=True).click()
                    check("video_rewind_5_seconds", page.locator("video.live-preview").evaluate("v => v.currentTime") < 0.2)
                    page.get_by_role("button", name="开始检测", exact=True).click()
                    result = result_download(page, directory, "video")
                    check_result(result)
                    check("video_real_inference", result["summary"]["total"] > 0)
                    progress = page.get_by_role("slider", name="视频播放进度", exact=True)
                    check("video_seek_enabled_during_inference", progress.is_enabled())
                    progress.press("ArrowRight")
                    check("video_seek_clears_frame", page.locator("video.live-preview").evaluate("v => v.paused")
                          and not page.get_by_role("button", name="JSON", exact=True).is_enabled())
                    page.get_by_role("button", name="开始检测", exact=True).click()
                    result = result_download(page, directory, "video-after-seek")
                    check_result(result)
                    check("video_inference_after_seek", result["summary"]["total"] > 0)
                    page.get_by_role("button", name="暂停检测", exact=True).click()
                    check("video_pause", "检测已暂停" in page.locator("body").inner_text())
                    page.get_by_role("button", name="继续检测", exact=True).click()
                    result_download(page, directory, "video-resumed")
                    request_start = len(report["requests"])
                    baseline = next(model for model in catalog["models"] if model["model_id"] == "baseline_onnx")
                    choose_control(page, "选择推理模型", baseline["model_id"], baseline["weights_filename"])
                    wait_ready(page)
                    page.get_by_role("button", name="暂停检测", exact=True).wait_for(timeout=120_000)
                    result = result_download(page, directory, "video-model-switched")
                    check_result(result)
                    check("model_switch_resumes_video", result["model_id"] == "baseline_onnx")
                    check("hidden_image_does_not_fetch_during_live_switch",
                          not any("/samples/" in item["url"] for item in report["requests"][request_start:]))
                    page.screenshot(path=str(directory / "live-active.png"), full_page=True)
                    page.get_by_role("button", name="停止检测", exact=True).click()
                    check("video_stop_resets_frame", not page.get_by_role("button", name="JSON", exact=True).is_enabled())
                    page.screenshot(path=str(directory / "live.png"), full_page=True)

                failed_context = new_context()
                failed_context.route("**/catalog.json", lambda route: route.fulfill(
                    content_type="application/json", body='{"schema_version":1,"models":[],"samples":[]}'))
                failed_page = record_page(failed_context)
                failed_page.goto(base + "#/image", wait_until="domcontentloaded")
                failed_page.get_by_role("alert").filter(has_text="静态模型目录不符合").wait_for()
                check("invalid_catalog_rejected")
                failed_context.unroute("**/catalog.json")
                failed_page.get_by_role("button", name="重新加载目录", exact=True).click()
                click_load_model(failed_page)
                wait_ready(failed_page)
                check_result(result_download(failed_page, directory, "catalog-recovered"))
                check("catalog_retry_recovers")
                failed_context.close()

                corrupt_context = new_context()
                corrupted = bytearray((LEGACY / "model" / default["weights_filename"]).read_bytes())
                corrupted[0] ^= 1
                corrupt_pattern = f"**/models/{default['model_id']}-*.onnx"
                corrupt_context.route(corrupt_pattern, lambda route: route.fulfill(
                    content_type="application/octet-stream", body=bytes(corrupted)))
                corrupt_page = record_page(corrupt_context)
                corrupt_page.goto(base + "#/image", wait_until="domcontentloaded")
                click_load_model(corrupt_page)
                corrupt_page.get_by_role("alert").filter(has_text="SHA-256 与登记信息不一致").wait_for(timeout=120_000)
                check("corrupted_static_weights_rejected")
                corrupt_context.unroute(corrupt_pattern)
                corrupt_page.get_by_role("button", name="重试", exact=True).click()
                wait_ready(corrupt_page)
                check_result(result_download(corrupt_page, directory, "weights-recovered"))
                check("weights_retry_recovers")
                corrupt_context.close()

            check("zero_backend_api_requests", not any("/api/" in item["url"] for item in report["requests"]))
            site_host = urlparse(base).netloc
            check("only_get_requests", all(item["method"] == "GET" for item in report["requests"]
                                             if urlparse(item["url"]).netloc == site_host))
            check("zero_browser_page_errors", not report["page_errors"])
            check("zero_browser_console_errors", not report["console_errors"])
            context.close()
            browser.close()
    except Exception as error:
        report["failure"] = str(error)
        try:
            report["failure_body"] = page.locator("body").inner_text()[:6000]
            page.screenshot(path=str(directory / "failure.png"), full_page=True)
        except Exception:
            pass
        raise
    finally:
        report["passed"] = bool(report["checks"]) and all(report["checks"].values()) and "failure" not in report
        path = directory / "verification.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(path), "passed": report["passed"], "checks": len(report["checks"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
