"""Evaluate the final merged model on training and real-world regression sets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO
from ultralytics.data.augment import Compose, LetterBox
from ultralytics.data.dataset import YOLODataset
import ultralytics.data.base as base_dataset_module
import ultralytics.data.dataset as dataset_module
import ultralytics.data.loaders as loaders_module
import ultralytics.utils.patches as patches_module


WORKSPACE = Path(__file__).resolve().parents[1]
RUN_DIR = WORKSPACE / "runs_retrain" / "yolov8s_final_merged_v9"
PT_PATH = RUN_DIR / "weights" / "best.pt"
ONNX_PATH = RUN_DIR / "weights" / "best.onnx"
DATASET_DIR = WORKSPACE / "datasets" / "merged_mask_final_v2"
V4_DATA = DATASET_DIR / "dataset.yaml"
UNIFIED_DATA = DATASET_DIR / "dataset_unified_holdout.yaml"
NAJ_DATA = DATASET_DIR / "dataset_naj_holdout.yaml"
HARD_NEGATIVE_ROOT = Path(
    r"G:\TIM临时文件\真人照片_未佩戴口罩与非口罩遮挡_200张\真人照片_未佩戴口罩与非口罩遮挡_200张"
)


def pillow_imread(filename, flags=1):
    with Image.open(filename) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        rgb = np.asarray(image).copy()
    return rgb[:, :, ::-1]


def fixed_size_transforms(self, hyp):
    transforms = Compose([LetterBox(new_shape=self.imgsz, scaleup=False)])
    transforms.append(
        self.format_class(
            bbox_format="xywh",
            normalize=True,
            return_mask=self.use_segments,
            return_keypoint=self.use_keypoints,
            return_obb=self.use_obb,
            batch_idx=True,
            mask_ratio=hyp.mask_ratio,
            mask_overlap=False,
            bgr=0.0,
        )
    )
    return transforms


patches_module.imread = pillow_imread
base_dataset_module.imread = pillow_imread
dataset_module.imread = pillow_imread
loaders_module.imread = pillow_imread
YOLODataset.build_transforms = fixed_size_transforms


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def metric_summary(metrics: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "results_dict": json_value(metrics.results_dict),
    }
    box = getattr(metrics, "box", None)
    if box is not None:
        for name in ("mp", "mr", "map50", "map", "maps", "ap_class_index", "p", "r", "ap50", "ap"):
            if hasattr(box, name):
                summary[name] = json_value(getattr(box, name))
    return summary


def validate(model_path: Path, data_path: Path, name: str, device: str | int) -> dict[str, Any]:
    model = YOLO(str(model_path), task="detect")
    metrics = model.val(
        data=str(data_path),
        split="val",
        imgsz=640,
        batch=8,
        device=device,
        workers=0,
        plots=False,
        save=False,
        verbose=False,
        project=str(RUN_DIR / "validation_runs"),
        name=name,
        exist_ok=True,
    )
    return metric_summary(metrics)


def hard_negative_summary(model_path: Path, device: str | int) -> dict[str, Any]:
    model = YOLO(str(model_path), task="detect")
    groups = {
        "unmasked_100": HARD_NEGATIVE_ROOT / "未佩戴口罩_100张",
        "non_mask_occlusion_100": HARD_NEGATIVE_ROOT / "非口罩遮挡_100张",
    }
    output: dict[str, Any] = {"conf": 0.25, "device": str(device), "groups": {}}
    for group_name, directory in groups.items():
        paths = sorted(directory.glob("*.jpg"))
        images_with_mask = 0
        with_mask_boxes = 0
        class_boxes = {"with_mask": 0, "without_mask": 0, "mask_weared_incorrect": 0}
        max_with_mask_conf = None
        for result in model.predict(
            source=[str(path) for path in paths],
            imgsz=640,
            conf=0.25,
            iou=0.45,
            device=device,
            stream=True,
            verbose=False,
        ):
            image_with_mask = False
            for class_id, confidence in zip(
                result.boxes.cls.detach().cpu().tolist(),
                result.boxes.conf.detach().cpu().tolist(),
                strict=True,
            ):
                labels = {0: "with_mask", 1: "without_mask", 2: "mask_weared_incorrect"}
                class_name = labels.get(int(class_id), str(int(class_id)))
                if class_name in class_boxes:
                    class_boxes[class_name] += 1
                if int(class_id) == 0:
                    image_with_mask = True
                    with_mask_boxes += 1
                    max_with_mask_conf = max(max_with_mask_conf or 0.0, float(confidence))
            if image_with_mask:
                images_with_mask += 1
        output["groups"][group_name] = {
            "images": len(paths),
            "images_with_mask_prediction": images_with_mask,
            "with_mask_boxes": with_mask_boxes,
            "raw_class_boxes": class_boxes,
            "max_with_mask_conf": max_with_mask_conf,
        }
    return output


def demo_counts(model_path: Path, device: str | int) -> dict[str, Any]:
    image = WORKSPACE / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit" / "test_images" / "demo_crowd_mixed.png"
    model = YOLO(str(model_path), task="detect")
    output = {}
    for conf in (0.25, 0.40, 0.49):
        result = model.predict(
            source=str(image), imgsz=640, conf=conf, iou=0.45, device=device, verbose=False
        )[0]
        counts = {"with_mask": 0, "without_mask": 0, "mask_weared_incorrect": 0}
        for class_id in result.boxes.cls.detach().cpu().tolist():
            counts[{0: "with_mask", 1: "without_mask", 2: "mask_weared_incorrect"}[int(class_id)]] += 1
        output[str(conf)] = {"total": len(result.boxes), "classes": counts}
    return output


def main() -> None:
    for path in (PT_PATH, ONNX_PATH, V4_DATA, UNIFIED_DATA, NAJ_DATA):
        if not path.exists():
            raise FileNotFoundError(path)

    report = {
        "model": {
            "pt": str(PT_PATH),
            "pt_sha256": sha256(PT_PATH),
            "onnx": str(ONNX_PATH),
            "onnx_sha256": sha256(ONNX_PATH),
            "classes": {"0": "with_mask", "1": "without_mask", "2": "mask_weared_incorrect"},
        },
        "pt_validation": {
            "v4_val": validate(PT_PATH, V4_DATA, "pt_v4_val", 0),
            "unified_val_holdout": validate(PT_PATH, UNIFIED_DATA, "pt_unified_val", 0),
            "naj_test_holdout": validate(PT_PATH, NAJ_DATA, "pt_naj_test", 0),
        },
        "onnx_validation": {
            "unified_val_holdout": validate(ONNX_PATH, UNIFIED_DATA, "onnx_unified_val", "cpu"),
            "naj_test_holdout": validate(ONNX_PATH, NAJ_DATA, "onnx_naj_test", "cpu"),
        },
        "hard_negative_pt": hard_negative_summary(PT_PATH, "cpu"),
        "hard_negative_onnx": hard_negative_summary(ONNX_PATH, "cpu"),
        "demo_crowd_pt": demo_counts(PT_PATH, 0),
    }
    target = RUN_DIR / "final_validation_report.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
