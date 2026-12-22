import os
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright


def restart_streamlit():
    # Terminate any existing streamlit on our app.py
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(proc.info.get("cmdline") or [])
            if "streamlit" in cmd.lower() and "Face-Mask-Detection" in cmd:
                proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    time.sleep(1.5)

    env = os.environ.copy()
    cache = r"F:\YOLO\.cache"
    env["PIP_CACHE_DIR"] = os.path.join(cache, "pip")
    env["TEMP"] = os.path.join(cache, "tmp")
    env["TMP"] = os.path.join(cache, "tmp")
    env["YOLO_CONFIG_DIR"] = os.path.join(cache, "ultralytics")
    env["TORCH_HOME"] = os.path.join(cache, "torch")
    env["MPLCONFIGDIR"] = os.path.join(cache, "matplotlib")
    env["XDG_CACHE_HOME"] = os.path.join(cache, "xdg")
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    out_path = os.path.join(cache, "tmp", "streamlit_out.log")
    err_path = os.path.join(cache, "tmp", "streamlit_err.log")
    out_f = open(out_path, "wb")
    err_f = open(err_path, "wb")

    proc = subprocess.Popen(
        [
            r"F:\YOLO\.venv\Scripts\python.exe",
            "-m", "streamlit", "run",
            r"F:\YOLO\Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit\app.py",
            "--server.port", "8501",
            "--server.address", "127.0.0.1",
            "--server.headless", "true",
        ],
        cwd=r"F:\YOLO\Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit",
        env=env,
        stdout=out_f,
        stderr=err_f,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,
    )
    print("Started Streamlit PID:", proc.pid)

    for _ in range(40):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    print("Health check:", r.read().decode())
                    break
        except Exception:
            pass
    out_f.close()
    err_f.close()


def capture_screenshots():
    out_dir = Path(r"F:\YOLO\screenshots")
    out_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 980})
        page.goto("http://127.0.0.1:8501", wait_until="networkidle", timeout=60000)
        page.wait_for_selector('[data-testid="stMetric"]', timeout=60000)
        time.sleep(3)

        e1 = page.locator('[data-testid="stException"]').count()
        print("Shot 1 (Crowd PT GPU) errors:", e1)
        page.screenshot(path=str(out_dir / "retrain_01_crowd_pt_gpu.png"), full_page=True)

        # Switch to 示例 2 (includes 佩戴不规范) and ONNX GPU engine
        page.get_by_text("示例 1：多人街拍混合场景（戴口罩 + 未戴口罩）").click()
        time.sleep(0.6)
        page.get_by_text("示例 2：三分类综合场景（含佩戴不规范）").click()
        time.sleep(2.5)

        page.get_by_text("YOLOv8s 自训三分类 PyTorch GPU（推荐·高精度 .pt）").click()
        time.sleep(0.6)
        page.get_by_text("YOLOv8s 自训三分类 ONNX GPU（轻量化部署 .onnx）").click()
        time.sleep(4)

        e2 = page.locator('[data-testid="stException"]').count()
        print("Shot 2 (3-Class ONNX GPU) errors:", e2)
        page.screenshot(path=str(out_dir / "retrain_02_3cls_onnx_gpu.png"), full_page=True)

        # Switch to 模型训练与部署评估 tab
        page.locator('[data-testid="stSidebar"]').get_by_text("📊 模型训练与部署评估").click()
        time.sleep(2.5)
        e3 = page.locator('[data-testid="stException"]').count()
        print("Shot 3 (Eval & Deployment Tab) errors:", e3)
        page.screenshot(path=str(out_dir / "retrain_03_eval_tab.png"), full_page=True)

        browser.close()
    print("All retrain verification screenshots captured!")


if __name__ == "__main__":
    restart_streamlit()
    capture_screenshots()
