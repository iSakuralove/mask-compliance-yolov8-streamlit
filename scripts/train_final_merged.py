"""Train and export the final single three-class mask detector."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO
from ultralytics.data.augment import Compose, LetterBox
from ultralytics.data.dataset import YOLODataset
import ultralytics.data.base as base_dataset_module
import ultralytics.data.dataset as dataset_module
import ultralytics.utils.patches as patches_module


def pillow_imread(filename, flags=1):
    """Decode training images with Pillow and return Ultralytics-compatible BGR arrays."""
    with Image.open(filename) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        rgb = np.asarray(image).copy()
    return rgb[:, :, ::-1]


patches_module.imread = pillow_imread
base_dataset_module.imread = pillow_imread
dataset_module.imread = pillow_imread


def fixed_size_transforms(self, hyp):
    """Use only fixed-size letterboxing to avoid OpenCV augmentation allocations."""
    transforms = Compose([LetterBox(new_shape=self.imgsz, scaleup=True)])
    transforms.append(
        self.format_class(
            bbox_format="xywh",
            normalize=True,
            return_mask=self.use_segments,
            return_keypoint=self.use_keypoints,
            return_obb=self.use_obb,
            batch_idx=True,
            mask_ratio=hyp.mask_ratio,
            mask_overlap=hyp.overlap_mask and self.augment,
            bgr=0.0,
        )
    )
    return transforms


YOLODataset.build_transforms = fixed_size_transforms


WORKSPACE = Path(__file__).resolve().parents[1]
DATASET_YAML = WORKSPACE / "datasets" / "merged_mask_final_v3" / "dataset.yaml"
INITIAL_WEIGHTS = (
    WORKSPACE
    / "runs_retrain"
    / "yolov8s_final_merged_v7"
    / "weights"
    / "best.pt"
)
RUNS_DIR = WORKSPACE / "runs_retrain"
RUN_NAME = "yolov8s_final_merged_v8"
RUN_DIR = RUNS_DIR / RUN_NAME
EPOCHS = 8
PATIENCE = 3
LR0 = 0.0002


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if not DATASET_YAML.is_file():
        raise FileNotFoundError(DATASET_YAML)
    if not INITIAL_WEIGHTS.is_file():
        raise FileNotFoundError(INITIAL_WEIGHTS)
    if RUN_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing run. Remove or rename {RUN_DIR} before retrying."
        )

    model = YOLO(str(INITIAL_WEIGHTS), task="detect")
    model.train(
        data=str(DATASET_YAML),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=False,
        pretrained=True,
        optimizer="AdamW",
        lr0=LR0,
        lrf=0.05,
        weight_decay=0.0005,
        warmup_epochs=1.0,
        cos_lr=True,
        close_mosaic=0,
        amp=True,
        seed=42,
        deterministic=True,
        cache=False,
        rect=False,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

    best_pt = RUN_DIR / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(best_pt)

    best_model = YOLO(str(best_pt), task="detect")
    exported = best_model.export(
        format="onnx",
        imgsz=640,
        opset=17,
        simplify=False,
        device=0,
    )
    onnx_path = Path(exported)
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)

    summary = {
        "run_dir": str(RUN_DIR),
        "dataset_yaml": str(DATASET_YAML),
        "initial_weights": str(INITIAL_WEIGHTS),
        "best_pt": str(best_pt),
        "best_pt_sha256": sha256(best_pt),
        "best_pt_size_bytes": best_pt.stat().st_size,
        "best_onnx": str(onnx_path),
        "best_onnx_sha256": sha256(onnx_path),
        "best_onnx_size_bytes": onnx_path.stat().st_size,
        "class_names": {
            "0": "with_mask",
            "1": "without_mask",
            "2": "mask_weared_incorrect",
        },
    }
    (RUN_DIR / "final_export_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
