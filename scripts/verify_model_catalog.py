"""Load every verified local model profile and run one real semantic prediction."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit" / "test_images" / "demo_crowd_mixed.png"
OUTPUT_ROOT = ROOT / "reports" / "phase2" / "model-catalog"
sys.path.insert(0, str(ROOT))

from mask_detection import InferenceService, ModelCatalog, ModelManager


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    image_path = args.image.resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"无法读取验收图片：{image_path}")

    catalog = ModelCatalog.load()
    records = []
    for profile in catalog.profiles:
        manager = ModelManager(profile=profile, device=args.device)
        manager.load()
        result = InferenceService(manager).predict_image(image, 0.40, 0.45)
        info = manager.info
        records.append({
            "model_id": profile.model_id,
            "label": profile.label,
            "model_format": info.model_format,
            "engine": info.engine,
            "device": info.device,
            "input_shape": list(info.input_shape),
            "class_count": info.class_count,
            "raw_class_names": {str(key): value for key, value in info.raw_class_names.items()},
            "raw_class_ids_seen": sorted({item.raw_class_id for item in result.detections if item.raw_class_id is not None}),
            "semantic_class_names_seen": sorted({item.class_name for item in result.detections}),
            "summary": result.summary,
            "detection_count": len(result.detections),
        })

    expected_ids = {profile.model_id for profile in catalog.profiles}
    checks = {
        "eight_catalog_profiles": len(records) == 8 and {item["model_id"] for item in records} == expected_ids,
        "all_weights_loaded": all(item["input_shape"] == [1, 3, 640, 640] for item in records),
        "all_results_use_three_semantics": all(
            set(item["summary"]) == {"total", "with_mask", "without_mask", "mask_weared_incorrect"}
            and item["summary"]["total"] == item["detection_count"]
            for item in records
        ),
        "raw_class_counts_match_catalog": all(
            item["class_count"] == len(item["raw_class_names"]) for item in records
        ),
    }
    record = {
        "execution_type": "real_model_catalog_load_and_inference",
        "image": str(image_path),
        "device_requested": args.device,
        "models": records,
        "checks": checks,
        "passed": all(checks.values()),
    }
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = OUTPUT_ROOT / timestamp
    output.mkdir(parents=True, exist_ok=True)
    path = output / "model-catalog-record.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path), "passed": record["passed"], "checks": checks}, ensure_ascii=False))
    if not record["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
