"""Capture the running four-page console without operating the user's browser."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "phase2" / "preview"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        for name in ("image", "evaluation", "camera", "live"):
            page.goto(f"http://127.0.0.1:5180/#/{name}")
            page.get_by_role("heading", level=1, name={"image": "图片检测", "evaluation": "模型评估", "camera": "拍照检测", "live": "实时媒体"}[name], exact=True).wait_for()
            page.wait_for_function("document.fonts.status === 'loaded'")
            if name == "image":
                page.get_by_text("已完成", exact=True).wait_for(timeout=60_000)
            if name == "evaluation":
                page.get_by_text("96.77%", exact=True).wait_for(timeout=60_000)
            page.screenshot(path=str(OUTPUT / f"{name}-1920.png"), full_page=False)
            geometry = page.evaluate("""() => ({width:innerWidth, height:innerHeight, documentWidth:document.documentElement.scrollWidth, panels:[...document.querySelectorAll('.panel,.evidence-stage')].filter(e=>e.getClientRects().length).map(e=>({class:e.className,x:e.getBoundingClientRect().x,y:e.getBoundingClientRect().y,width:e.getBoundingClientRect().width,height:e.getBoundingClientRect().height}))})""")
            (OUTPUT / f"{name}-geometry.json").write_text(json.dumps(geometry, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUTPUT / "page-errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
        browser.close()
    print(json.dumps({"output": str(OUTPUT), "page_errors": errors}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
