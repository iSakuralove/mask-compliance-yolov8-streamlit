"""在已启动的静态站点上执行真实 ONNX 推理与媒体验收，不启动或重启后端。"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlparse

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit"
EXPECTED = {
    "demo_crowd_mixed": {"total": 9, "with_mask": 6, "without_mask": 3, "mask_weared_incorrect": 0},
    "demo_incorrect_wear": {"total": 3, "with_mask": 2, "without_mask": 0, "mask_weared_incorrect": 1},
    "demo_mask_man": {"total": 2, "with_mask": 1, "without_mask": 1, "mask_weared_incorrect": 0},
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
    button = page.get_by_role("button", name="点击下载", exact=True)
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
    subprocess.run([*common, "-c:v", "libvpx", "-b:v", "300k", str(video)], check=True)
    return camera, video


def camera_storage_counts(page: Page) -> dict:
    return page.evaluate("""() => new Promise((resolve, reject) => {
      const request = indexedDB.open('aether-vision-camera-history', 1);
      request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        const db = request.result;
        const tx = db.transaction(['records', 'photos'], 'readonly');
        const records = tx.objectStore('records').count();
        const photos = tx.objectStore('photos').count();
        tx.oncomplete = () => { resolve({records: records.result, photos: photos.result}); db.close(); };
        tx.onabort = () => { reject(tx.error); db.close(); };
      };
    })""")


def verify_camera(page: Page, directory: Path, check: Callable[[str, bool], None]) -> None:
    """验证真实拍照、画中画、记录保存和清理，不采集用户真实摄像头。"""
    page.get_by_role("link", name="拍照检测", exact=True).click()
    page.get_by_role("button", name="打开摄像头", exact=True).click()
    page.wait_for_function("document.querySelector('video.camera-preview').videoWidth > 0 && document.querySelector('video.camera-preview').readyState >= 2")
    preview = page.locator('video.camera-preview')
    stage = page.locator('.camera-viewport')
    pip = page.locator('.camera-pip-control')
    records = page.locator('.camera-history-item')
    preview.evaluate("v => { window.staticCameraStream = v.srcObject; window.staticCameraVideo = v }")

    def take_photo(name: str) -> dict:
        page.get_by_role('button', name='拍照并检测', exact=True).click()
        result = result_download(page, directory, name)
        check_result(result)
        page.wait_for_function("document.querySelector('.camera-current-save')?.dataset.saved === 'true'")
        return result

    def pip_inside() -> bool:
        return page.evaluate("""() => {
          const stage = document.querySelector('.camera-viewport').getBoundingClientRect();
          const pip = document.querySelector('.camera-pip-control').getBoundingClientRect();
          return pip.left >= stage.left && pip.top >= stage.top && pip.right <= stage.right && pip.bottom <= stage.bottom;
        }""")

    def wait_swap() -> None:
        page.wait_for_function("Array.from(document.querySelectorAll('.camera-feed')).every(view => view.getAnimations().every(animation => animation.playState !== 'running'))")

    first = take_photo('camera')
    check('fake_camera_real_inference', first['summary']['total'] > 0)
    check('camera_preview_and_result_visible', preview.is_visible()
          and page.get_by_alt_text('拍照三分类检测结果', exact=True).is_visible())
    check('camera_large_main_with_pip', stage.get_attribute('data-main-view') == 'photo' and pip_inside()
          and page.locator('.camera-photo-view').bounding_box()['width'] >= stage.bounding_box()['width'] * 0.95
          and pip.bounding_box()['width'] < stage.bounding_box()['width'] * 0.4)
    check('camera_record_saved_atomically', records.count() == 1 and camera_storage_counts(page) == {'records': 1, 'photos': 1})
    check('camera_history_uses_compact_thumbnail', page.evaluate("""() => new Promise((resolve, reject) => {
      const request = indexedDB.open('aether-vision-camera-history', 1);
      request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        const db = request.result;
        const tx = db.transaction('records', 'readonly');
        const records = tx.objectStore('records').getAll();
        tx.oncomplete = async () => {
          db.close();
          const bitmap = await createImageBitmap(records.result[0].thumbnail);
          resolve(Math.max(bitmap.width, bitmap.height) <= 192 && bitmap.width > 0 && bitmap.height > 0);
          bitmap.close();
        };
        tx.onabort = () => { db.close(); reject(tx.error); };
      };
    })"""))
    page.evaluate("""() => {
      window.staticCameraSwapAnimated = false;
      document.querySelectorAll('.camera-feed').forEach(view => view.addEventListener('transitionrun', () => { window.staticCameraSwapAnimated = true }));
    }""")
    pip.click()
    page.wait_for_function('window.staticCameraSwapAnimated === true')
    check('camera_swap_uses_transition', True)
    check('camera_swap_animates_both_views', page.evaluate("""() => {
      const views = Array.from(document.querySelectorAll('.camera-feed'));
      views.forEach(view => view.getAnimations().forEach(animation => { animation.pause(); animation.currentTime = 140; }));
      const main = document.querySelector('.camera-viewport').clientWidth;
      const pip = document.querySelector('.camera-pip-control').offsetWidth;
      return views.every(view => view.getBoundingClientRect().width > pip + 1 && view.getBoundingClientRect().width < main - 1);
    }"""))
    page.screenshot(path=str(directory / 'camera-swap.png'), full_page=True)
    page.evaluate("document.querySelectorAll('.camera-feed').forEach(view => view.getAnimations().forEach(animation => animation.play()))")
    wait_swap()
    check('camera_pip_click_swaps_main', stage.get_attribute('data-main-view') == 'live'
          and page.locator('.camera-live-view').bounding_box()['width'] >= stage.bounding_box()['width'] * 0.95)
    start = pip.bounding_box()
    viewport = stage.bounding_box()
    page.mouse.move(start['x'] + start['width'] / 2, start['y'] + start['height'] / 2)
    page.mouse.down()
    page.mouse.move(viewport['x'] + viewport['width'] * 0.35, viewport['y'] + viewport['height'] * 0.35, steps=8)
    page.mouse.up()
    moved = pip.bounding_box()
    check('camera_pip_drag_moves_without_swap', abs(moved['x'] - start['x']) > 20
          and abs(moved['y'] - start['y']) > 20 and stage.get_attribute('data-main-view') == 'live' and pip_inside())
    page.mouse.move(moved['x'] + moved['width'] / 2, moved['y'] + moved['height'] / 2)
    page.mouse.down()
    page.mouse.move(0, 0, steps=5)
    page.mouse.up()
    check('camera_pip_drag_clamps_to_viewport', pip_inside() and stage.get_attribute('data-main-view') == 'live')
    before_key = pip.bounding_box()['x']
    pip.press('ArrowRight')
    check('camera_pip_keyboard_moves', pip.bounding_box()['x'] > before_key + 5)
    pip.press('Enter')
    wait_swap()
    check('camera_pip_keyboard_swaps', stage.get_attribute('data-main-view') == 'photo')
    page.emulate_media(reduced_motion='reduce')
    pip.click()
    wait_swap()
    check('camera_swap_respects_reduced_motion', stage.get_attribute('data-main-view') == 'live'
          and page.locator('.camera-feed').first.evaluate("view => getComputedStyle(view).transitionDuration === '0s'"))
    pip.click()
    wait_swap()
    page.emulate_media(reduced_motion='no-preference')
    current_time = preview.evaluate('v => v.currentTime')
    page.wait_for_function("time => document.querySelector('video.camera-preview').currentTime > time + 0.15", arg=current_time)
    check('camera_preview_keeps_playing_through_swap', preview.evaluate("v => v === window.staticCameraVideo && !v.paused && v.srcObject === window.staticCameraStream && v.srcObject.getVideoTracks().every(track => track.readyState === 'live')"))
    page.get_by_role('button', name='查看原始画面', exact=True).click()
    check('camera_original_keeps_preview_visible', page.get_by_alt_text('拍照原图', exact=True).is_visible() and preview.is_visible())
    page.get_by_role('button', name='查看标注图', exact=True).click()
    page.screenshot(path=str(directory / 'camera.png'), full_page=True)
    page.set_viewport_size({'width': 390, 'height': 844})
    page.wait_for_function("document.querySelector('.camera-pip-control').getBoundingClientRect().right <= document.querySelector('.camera-viewport').getBoundingClientRect().right")
    check('camera_mobile_pip_stays_inside', pip_inside() and preview.is_visible())
    check('camera_mobile_has_no_horizontal_overflow', page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'))
    pip.scroll_into_view_if_needed()
    touch = page.context.new_cdp_session(page)
    start = pip.bounding_box()
    viewport = stage.bounding_box()
    touch.send('Input.dispatchTouchEvent', {'type': 'touchStart', 'touchPoints': [{'x': start['x'] + start['width'] / 2, 'y': start['y'] + start['height'] / 2}]})
    touch.send('Input.dispatchTouchEvent', {'type': 'touchMove', 'touchPoints': [{'x': viewport['x'] + viewport['width'] * 0.6, 'y': viewport['y'] + viewport['height'] * 0.5}]})
    touch.send('Input.dispatchTouchEvent', {'type': 'touchEnd', 'touchPoints': []})
    check('camera_touch_drag_does_not_swap', stage.get_attribute('data-main-view') == 'photo' and pip_inside()
          and abs(pip.bounding_box()['x'] - start['x']) > 10)
    touch.detach()
    page.screenshot(path=str(directory / 'camera-390.png'), full_page=True)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    second = take_photo('camera-second')
    check('camera_recapture_preserves_previous_record', records.count() == 2 and first['request_id'] != second['request_id'])
    check('camera_history_below_stage_in_same_column', page.evaluate("""() => {
      const stage = document.querySelector('.camera-stage');
      const history = document.querySelector('.camera-history');
      return stage.parentElement === history.parentElement && history.getBoundingClientRect().top >= stage.getBoundingClientRect().bottom
        && Math.abs(history.getBoundingClientRect().width - stage.getBoundingClientRect().width) <= 1;
    }"""))
    page.set_viewport_size({'width': 320, 'height': 844})
    page.wait_for_function("""() => {
      const stage = document.querySelector('.camera-viewport').getBoundingClientRect();
      const pip = document.querySelector('.camera-pip-control').getBoundingClientRect();
      return pip.left >= stage.left && pip.top >= stage.top && pip.right <= stage.right && pip.bottom <= stage.bottom;
    }""")
    wait_swap()
    check('camera_history_scrolls_horizontally', page.locator('.camera-history-list').evaluate("list => list.scrollWidth > list.clientWidth && getComputedStyle(list).overflowX === 'auto' && Math.abs(list.children[0].getBoundingClientRect().top - list.children[1].getBoundingClientRect().top) < 1"))
    page.locator('.camera-history-list').evaluate('list => { list.scrollLeft = list.scrollWidth }')
    page.wait_for_function("document.querySelector('.camera-history-list').scrollLeft > 0")
    check('camera_history_scroll_preserves_page_width', page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'))
    check('camera_narrow_pip_stays_inside', pip_inside())
    page.screenshot(path=str(directory / 'camera-history-320.png'), full_page=True)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    records.nth(1).locator('.camera-record-select').click()
    restored = result_download(page, directory, 'camera-first-restored')
    check('camera_history_selection_restores_result', restored['request_id'] == first['request_id'] and restored['summary'] == first['summary']
          and stage.get_attribute('data-main-view') == 'photo' and preview.is_visible())
    catalog = page.request.get(urljoin(page.url, 'catalog.json')).json()
    current_model = next(model for model in catalog['models'] if model['model_id'] == restored['model_id'])
    alternate_model = next(model for model in catalog['models'] if model['model_id'] != current_model['model_id'])
    choose_control(page, '选择推理模型', alternate_model['model_id'], alternate_model['weights_filename'])
    if page.get_by_role('button', name='点击下载', exact=True).is_visible():
        click_load_model(page)
    wait_ready(page)
    check('camera_model_switch_preserves_history', records.count() == 2
          and result_download(page, directory, 'camera-model-switched')['request_id'] == first['request_id']
          and preview.evaluate('v => v.srcObject === window.staticCameraStream && !v.paused'))
    choose_control(page, '选择推理模型', current_model['model_id'], current_model['weights_filename'])
    wait_ready(page)
    page.get_by_role('button', name='关闭摄像头', exact=True).first.click()
    check('camera_stop_releases_stream', preview.evaluate("v => v.srcObject === null && window.staticCameraStream.getTracks().every(track => track.readyState === 'ended')"))
    check('camera_stop_preserves_history', records.count() == 2 and page.get_by_role('button', name='JSON', exact=True).is_enabled())
    page.reload(wait_until='domcontentloaded')
    wait_ready(page)
    reloaded = result_download(page, directory, 'camera-reloaded')
    check('camera_history_survives_reload', records.count() == 2 and reloaded['request_id'] == second['request_id'])
    page.get_by_role('button', name='打开摄像头', exact=True).click()
    page.wait_for_function("document.querySelector('video.camera-preview').videoWidth > 0 && document.querySelector('video.camera-preview').readyState >= 2")
    preview.evaluate("v => { window.staticCameraStream = v.srcObject; window.staticCameraVideo = v }")
    check('camera_restart_preserves_result', records.count() == 2 and page.get_by_alt_text('拍照三分类检测结果', exact=True).is_visible())

    # 用真实事务中断验证保存失败，不允许写入一半或显示保存成功。
    page.evaluate("""() => {
      window.staticCameraTransaction = IDBDatabase.prototype.transaction;
      IDBDatabase.prototype.transaction = function(...args) {
        const tx = window.staticCameraTransaction.apply(this, args);
        if (this.name === 'aether-vision-camera-history' && args[1] === 'readwrite') queueMicrotask(() => tx.abort());
        return tx;
      };
    }""")
    page.get_by_role('button', name='拍照并检测', exact=True).click()
    unsaved = result_download(page, directory, 'camera-storage-failed')
    page.wait_for_function("document.querySelector('.camera-current-save')?.textContent === '记录未保存'")
    check('camera_storage_failure_preserves_photo', records.count() == 3 and page.get_by_alt_text('拍照三分类检测结果', exact=True).is_visible()
          and camera_storage_counts(page) == {'records': 2, 'photos': 2})
    page.evaluate('() => { IDBDatabase.prototype.transaction = window.staticCameraTransaction }')
    page.get_by_role('button', name='重试保存记录', exact=True).click()
    page.wait_for_function("document.querySelector('.camera-current-save')?.dataset.saved === 'true'")
    check('camera_storage_retry_recovers', camera_storage_counts(page) == {'records': 3, 'photos': 3}
          and result_download(page, directory, 'camera-storage-recovered')['request_id'] == unsaved['request_id'])

    # 注入解码失败，验证照片仍然入档，重试使用原照片而非重新拍摄。
    page.evaluate("""() => {
      window.staticCameraBitmap = window.createImageBitmap;
      let calls = 0;
      window.createImageBitmap = async (...args) => {
        if (++calls === 2) throw new Error('模拟照片检测失败');
        return window.staticCameraBitmap(...args);
      };
    }""")
    page.get_by_role('button', name='拍照并检测', exact=True).click()
    page.get_by_role('alert').filter(has_text='模拟照片检测失败').wait_for()
    page.wait_for_function("document.querySelector('.camera-current-save')?.dataset.saved === 'true'")
    check('camera_failed_inference_keeps_record', records.count() == 4 and page.get_by_alt_text('已拍摄的照片', exact=True).is_visible())
    failed_id = records.first.get_attribute('data-record-id')
    page.evaluate("""() => {
      window.staticCameraDecodePending = false;
      window.createImageBitmap = async (...args) => {
        window.staticCameraDecodePending = true;
        await new Promise(resolve => { window.staticCameraReleaseDecode = resolve; });
        return window.staticCameraBitmap(...args);
      };
    }""")
    page.get_by_role('alert').filter(has_text='模拟照片检测失败').get_by_role('button', name='重试', exact=True).click()
    page.wait_for_function('window.staticCameraDecodePending === true')
    page.get_by_role('button', name='关闭摄像头', exact=True).first.click()
    page.evaluate('() => { window.createImageBitmap = window.staticCameraBitmap; window.staticCameraReleaseDecode(); }')
    page.get_by_role('alert').filter(has_text='检测已中断').wait_for()
    page.wait_for_function("document.querySelector('.camera-current-save')?.dataset.saved === 'true'")
    check('camera_interrupted_inference_keeps_photo', records.count() == 4
          and records.first.get_attribute('data-record-id') == failed_id
          and page.get_by_alt_text('已拍摄的照片', exact=True).is_visible()
          and camera_storage_counts(page) == {'records': 4, 'photos': 4})
    page.get_by_role('alert').filter(has_text='检测已中断').get_by_role('button', name='重试', exact=True).click()
    check_result(result_download(page, directory, 'camera-failed-retried'))
    page.wait_for_function("document.querySelector('.camera-current-save')?.dataset.saved === 'true'")
    check('camera_failed_record_retry_keeps_identity', records.count() == 4 and records.first.get_attribute('data-record-id') == failed_id)
    page.get_by_role('button', name='打开摄像头', exact=True).click()
    page.wait_for_function("document.querySelector('video.camera-preview').videoWidth > 0 && document.querySelector('video.camera-preview').readyState >= 2")
    preview.evaluate("v => { window.staticCameraStream = v.srcObject; window.staticCameraVideo = v }")

    records.last.locator('.camera-record-select').click()
    result_download(page, directory, 'camera-before-delete')
    records.last.locator('.camera-record-delete').click()
    page.get_by_role('button', name='取消', exact=True).click()
    check('camera_delete_cancel_preserves_record', records.count() == 4)
    page.evaluate("""() => {
      IDBDatabase.prototype.transaction = function(...args) {
        const tx = window.staticCameraTransaction.apply(this, args);
        if (this.name === 'aether-vision-camera-history' && args[1] === 'readwrite') queueMicrotask(() => tx.abort());
        return tx;
      };
    }""")
    records.last.locator('.camera-record-delete').click()
    page.get_by_role('button', name='确认删除', exact=True).click()
    page.get_by_role('dialog').get_by_role('alert').filter(has_text='删除失败').wait_for()
    check('camera_delete_failure_preserves_record', records.count() == 4
          and camera_storage_counts(page) == {'records': 4, 'photos': 4})
    page.evaluate('() => { IDBDatabase.prototype.transaction = window.staticCameraTransaction }')
    page.get_by_role('button', name='确认删除', exact=True).click()
    page.wait_for_function("document.querySelectorAll('.camera-history-item').length === 3")
    check('camera_delete_removes_record_and_photo', camera_storage_counts(page) == {'records': 3, 'photos': 3} and preview.is_visible())
    page.get_by_role('button', name='清空记录', exact=True).click()
    page.get_by_role('button', name='取消', exact=True).click()
    check('camera_clear_cancel_preserves_history', records.count() == 3)
    page.evaluate("""() => {
      IDBDatabase.prototype.transaction = function(...args) {
        const tx = window.staticCameraTransaction.apply(this, args);
        if (this.name === 'aether-vision-camera-history' && args[1] === 'readwrite') queueMicrotask(() => tx.abort());
        return tx;
      };
    }""")
    page.get_by_role('button', name='清空记录', exact=True).click()
    page.get_by_role('button', name='确认清空', exact=True).click()
    page.get_by_role('dialog').get_by_role('alert').filter(has_text='清空失败').wait_for()
    check('camera_clear_failure_preserves_history', records.count() == 3 and camera_storage_counts(page) == {'records': 3, 'photos': 3})
    page.evaluate('() => { IDBDatabase.prototype.transaction = window.staticCameraTransaction }')
    page.get_by_role('button', name='确认清空', exact=True).click()
    page.wait_for_function("document.querySelectorAll('.camera-history-item').length === 0")
    check('camera_clear_removes_all_records_and_photos', camera_storage_counts(page) == {'records': 0, 'photos': 0})
    check('camera_clear_keeps_preview_running', preview.is_visible() and preview.evaluate("v => v === window.staticCameraVideo && v.srcObject === window.staticCameraStream && !v.paused")
          and pip.count() == 0 and not page.get_by_role('button', name='JSON', exact=True).is_enabled())
    page.reload(wait_until='domcontentloaded')
    wait_ready(page)
    page.get_by_text('暂无拍照记录，拍照后会自动保留照片和检测结果。', exact=True).wait_for()
    check('camera_cleared_history_stays_empty_after_reload', records.count() == 0)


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
            check("five_static_onnx_models", len(catalog["models"]) == 5
                  and all(model["model_format"] == "onnx" for model in catalog["models"]))
            check("six_static_samples", len(catalog["samples"]) == 6)
            page.goto(base + "#/image", wait_until="domcontentloaded")
            page.get_by_role("button", name="点击下载", exact=True).wait_for(state="visible", timeout=30_000)
            page.wait_for_timeout(800)
            check("no_default_model_download_on_open",
                  not any(item["url"].endswith(".onnx") or item["url"].endswith(".wasm") for item in report["requests"]))
            page.screenshot(path=str(directory / "idle.png"), full_page=True)
            click_load_model(page)
            page.locator('.model-download-control[data-state="loading"] .spinner').wait_for(state="visible", timeout=5_000)
            no_duplicate_spinner = page.evaluate("""() => {
              const selectSpinner = document.querySelector('.model-switcher .custom-select-spinner');
              const loadingControls = document.querySelectorAll('.model-download-control[data-state="loading"] .spinner');
              return !selectSpinner && loadingControls.length === 1;
            }""")
            check("single_download_spinner_without_duplicate", bool(no_duplicate_spinner))
            wait_ready(page)
            page.get_by_label("选择推理模型", exact=True).click()
            completed_ui = page.evaluate("""modelCount => {
              const popover = document.querySelector('.custom-select-popover');
              const options = Array.from(document.querySelectorAll('.custom-select-popover .custom-select-option'));
              if (!popover || options.length !== modelCount) return false;
              const controls = options.map(opt => opt.querySelector('.model-download-control'));
              if (controls.some(ctrl => !ctrl)) return false;
              const states = controls.map(ctrl => ctrl.getAttribute('data-state'));
              const rights = controls.map(ctrl => ctrl.getBoundingClientRect().right);
              const aligned = rights.every(r => Math.abs(r - rights[0]) <= 1);
              return states.filter(s => s === 'completed').length === 1
                && states.filter(s => s === 'idle').length === modelCount - 1
                && aligned
                && !popover.textContent?.includes('已缓存');
            }""", len(catalog["models"]))
            check("in_list_download_control_and_checkmark_aligned", bool(completed_ui))
            page.keyboard.press("Escape")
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
                  and not any(
                      item["url"].endswith((".onnx", ".wasm", ".mjs"))
                      for item in report["requests"][reload_request_start:]
                  ))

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
                    verify_camera(page, directory, check)

                    page.get_by_role("link", name="实时媒体", exact=True).click()
                    page.locator(".live-stage").get_by_role("button", name="打开摄像头", exact=True).click()
                    page.wait_for_function("Array.from(document.querySelectorAll('video')).some(v => v.videoWidth > 0 && v.readyState >= 2)")
                    page.get_by_role("button", name="开始检测", exact=True).click()
                    result = result_download(page, directory, "live-camera")
                    check_result(result)
                    check("live_camera_real_inference", result["summary"]["total"] > 0)
                    page.locator(".live-stage").get_by_role("button", name="关闭摄像头", exact=True).click()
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
