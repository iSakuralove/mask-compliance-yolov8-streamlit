"""Capture the four surfaces at the primary and smaller desktop widths."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "phase2" / "responsive"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        for width, height in ((1920, 1080), (1440, 900), (760, 900)):
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            page_errors: list[str] = []
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            for name, title in (("image", "图片检测"), ("evaluation", "模型评估"), ("camera", "拍照检测"), ("live", "实时媒体")):
                page.goto(f"http://127.0.0.1:5180/#/{name}")
                page.get_by_role("heading", level=1, name=title, exact=True).wait_for()
                page.wait_for_function("document.fonts.status === 'loaded'")
                page.screenshot(path=str(OUTPUT / f"{name}-{width}.png"), full_page=False)
                geometry = page.evaluate("""() => ({width:innerWidth, height:innerHeight, documentWidth:document.documentElement.scrollWidth, documentHeight:document.documentElement.scrollHeight, active:document.querySelector('a[aria-current=page]')?.textContent?.trim()})""")
                record = {"page": name, "viewport": [width, height], **geometry, "page_errors": page_errors.copy()}
                records.append(record)
                (OUTPUT / f"{name}-{width}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            page.close()
        browser.close()
    (OUTPUT / "responsive-record.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    passed = all(record["documentWidth"] <= record["width"] and not record["page_errors"] for record in records)
    print(json.dumps({"output": str(OUTPUT), "passed": passed, "records": len(records)}, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
