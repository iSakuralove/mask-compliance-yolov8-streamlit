from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import cv2
import numpy as np
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)

from mask_detection import AnnotationRenderer, CLASS_NAMES, ImageCodec, InferenceService, LABELS_ZH, ModelManager

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit"
DEMO_NAMES = (
    "demo_crowd_mixed.png", "demo_incorrect_wear.png", "demo_mask_man.jpg",
    "demo_mask_woman.jpg", "demo_nomask_man.jpg", "demo_nomask_woman.jpg",
)


def pytest_addoption(parser):
    parser.addoption("--phase1-artifacts", default=None, help="Directory for per-image JSON and PNG evidence")
    parser.addoption("--inference-device", default="auto", help="auto, cpu, or cuda:N; no silent CUDA fallback")


@pytest.fixture(scope="session")
def artifact_dir(request, tmp_path_factory):
    configured = request.config.getoption("--phase1-artifacts")
    path = Path(configured).resolve() if configured else tmp_path_factory.mktemp("phase1_evidence")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def primary_manager(request):
    return ModelManager(device=request.config.getoption("--inference-device"))


def same_detections(first, second):
    return (
        first.summary == second.summary
        and len(first.detections) == len(second.detections)
        and all(
            a.class_id == b.class_id
            and abs(a.confidence - b.confidence) <= 1e-5
            and np.allclose(a.bbox, b.bbox, atol=1e-3, rtol=0)
            for a, b in zip(first.detections, second.detections, strict=True)
        )
    )


@pytest.fixture(scope="session")
def real_runs(primary_manager, artifact_dir):
    model = primary_manager.load()
    service = InferenceService(primary_manager)
    codec = ImageCodec()
    renderer = AnnotationRenderer()
    records = {}
    for name in DEMO_NAMES:
        source = APP_DIR / "test_images" / name
        image = codec.read(source)
        original = image.copy()
        first = service.predict_image(image, conf=0.40, iou=0.45)
        second = service.predict_image(image, conf=0.40, iou=0.45)
        started = time.perf_counter()
        annotated = renderer.render(image, first)
        render_ms = (time.perf_counter() - started) * 1000.0
        encoded = codec.encode_png(annotated)
        decoded_output = codec.decode(encoded)
        height, width = image.shape[:2]
        counts = Counter(d.class_id for d in first.detections)
        expected_summary = {"total": len(first.detections), **{CLASS_NAMES[key]: counts[key] for key in CLASS_NAMES}}
        checks = {
            "model_load": primary_manager.info.model_format == "pt",
            "three_class_mapping": model.names == dict(CLASS_NAMES) and all(
                d.class_name == CLASS_NAMES[d.class_id] and d.label_zh == LABELS_ZH[d.class_id]
                for d in first.detections
            ),
            "inference": len(first.detections) > 0,
            "original_pixel_bbox": all(
                0 <= d.bbox[0] < d.bbox[2] <= width and 0 <= d.bbox[1] < d.bbox[3] <= height
                for d in first.detections
            ),
            "confidence": all(0.40 - 1e-6 <= d.confidence <= 1 for d in first.detections),
            "separate_class_summary": first.summary == expected_summary,
            "chinese_annotation": bool(renderer.font_name) and bool(np.any(annotated != original)),
            "output_dimensions": annotated.shape == image.shape == decoded_output.shape,
            "no_unknown_class": all(d.class_id in CLASS_NAMES for d in first.detections),
            "repeated_prediction": same_detections(first, second),
            "input_unchanged": bool(np.array_equal(image, original)),
            "fixed_network_input": primary_manager.info.input_shape == (1, 3, 640, 640),
            "actual_device": first.device == second.device == primary_manager.info.device,
            "png_lossless": bool(np.array_equal(annotated, decoded_output)),
        }
        output_path = artifact_dir / f"{source.stem}_annotated.png"
        output_path.write_bytes(encoded)
        record = {
            "execution_type": "real_weights_real_existing_image",
            "source": source.relative_to(ROOT).as_posix(),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "parameters": {"conf": 0.40, "iou": 0.45, "imgsz": 640, "rect": False},
            "checks": checks,
            "first_result": first.to_dict(),
            "repeat_result": second.to_dict(),
            "render_ms": render_ms,
            "actual_network_input_shape": list(model.predictor.contract_input_shape),
            "font_path": str(renderer.font_path),
            "font_name": renderer.font_name,
            "annotated_png": output_path.name,
            "annotated_png_sha256": hashlib.sha256(encoded).hexdigest(),
        }
        write_json(artifact_dir / f"{source.stem}.json", record)
        records[name] = {"record": record, "first": first, "second": second}
    write_json(artifact_dir / "real_inference.json", {
        "model": primary_manager.info.to_dict(),
        "actual_model_names": model.names,
        "actual_detection_head_nc": model.model.model[-1].nc,
        "test_threads": {"opencv": cv2.getNumThreads(), "torch": torch.get_num_threads()},
        "samples": [records[name]["record"] for name in DEMO_NAMES],
        "scope": "Contract and pipeline regression on six examples; not a labeled accuracy evaluation or FPS benchmark.",
    })
    return records
