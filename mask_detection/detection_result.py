"""Validated, JSON-serializable detections in original-image pixel coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from .errors import DetectionValidationError, UnknownClassError
from .model_catalog import ModelProfile, normalize_class_names
from .model_contract import CLASS_NAMES, LABELS_ZH, validate_class_names


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    label_zh: str
    confidence: float
    bbox: tuple[float, float, float, float]
    raw_class_id: int | None = None
    raw_class_name: str | None = None

    def __post_init__(self) -> None:
        if type(self.class_id) is not int or self.class_id not in CLASS_NAMES:
            raise UnknownClassError(f"未知检测类别：{self.class_id!r}；禁止归入已佩戴口罩。")
        if self.class_name != CLASS_NAMES[self.class_id] or self.label_zh != LABELS_ZH[self.class_id]:
            raise DetectionValidationError("检测类别的英文/中文名称与类别 ID 不一致。")
        if (
            isinstance(self.confidence, bool) or not isinstance(self.confidence, Real)
            or not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1
        ):
            raise DetectionValidationError(f"检测置信度无效：{self.confidence!r}。")
        if (
            not isinstance(self.bbox, tuple) or len(self.bbox) != 4
            or not all(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) for value in self.bbox)
        ):
            raise DetectionValidationError("bbox 必须包含四个有限数值 (x1, y1, x2, y2)。")
        if self.raw_class_id is not None and (type(self.raw_class_id) is not int or self.raw_class_id < 0):
            raise DetectionValidationError("原始模型类别 ID 无效。")
        if self.raw_class_name is not None and (not isinstance(self.raw_class_name, str) or not self.raw_class_name):
            raise DetectionValidationError("原始模型类别名称无效。")
        x1, y1, x2, y2 = self.bbox
        if x1 < 0 or y1 < 0 or x1 >= x2 or y1 >= y2:
            raise DetectionValidationError(f"bbox 的原图坐标无效：{self.bbox!r}。")

    def to_dict(self) -> dict[str, Any]:
        result = {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "label_zh": self.label_zh,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
        }
        if self.raw_class_id is not None:
            result["raw_class_id"] = self.raw_class_id
        if self.raw_class_name is not None:
            result["raw_class_name"] = self.raw_class_name
        return result


@dataclass(frozen=True)
class TimingMs:
    preprocess: float
    inference: float
    postprocess: float
    total: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and value >= 0 for value in self.to_dict().values()):
            raise DetectionValidationError("推理耗时必须为有限的非负毫秒数。")

    def to_dict(self) -> dict[str, float]:
        return {
            "preprocess": self.preprocess,
            "inference": self.inference,
            "postprocess": self.postprocess,
            "total": self.total,
        }


@dataclass(frozen=True)
class DetectionResult:
    image_width: int
    image_height: int
    detections: tuple[Detection, ...]
    timing_ms: TimingMs
    device: str

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in (self.image_width, self.image_height)):
            raise DetectionValidationError("结果图片宽高必须为正整数。")
        if not isinstance(self.detections, tuple) or not all(isinstance(d, Detection) for d in self.detections):
            raise DetectionValidationError("detections 必须为 Detection 对象组成的不可变元组。")
        if not isinstance(self.timing_ms, TimingMs) or not isinstance(self.device, str) or not self.device:
            raise DetectionValidationError("结果必须记录有效的耗时和实际设备。")
        for detection in self.detections:
            if detection.bbox[2] > self.image_width or detection.bbox[3] > self.image_height:
                raise DetectionValidationError(f"bbox 超出原始输入图片尺寸：{detection.bbox!r}。")

    @property
    def summary(self) -> dict[str, int]:
        counts = {name: 0 for name in CLASS_NAMES.values()}
        for detection in self.detections:
            counts[detection.class_name] += 1
        return {"total": len(self.detections), **counts}

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "bbox_format": "xyxy",
            "bbox_coordinate_space": "original_image_pixels",
            "detections": [detection.to_dict() for detection in self.detections],
            "summary": self.summary,
            "timing_ms": self.timing_ms.to_dict(),
            "device": self.device,
        }

    @classmethod
    def from_ultralytics(
        cls, result: Any, image_width: int, image_height: int, device: str, total_ms: float,
        profile: ModelProfile | None = None,
    ) -> DetectionResult:
        if profile is None:
            validate_class_names(result.names)
            raw_names = dict(CLASS_NAMES)
            semantic_ids = {class_id: class_id for class_id in raw_names}
        else:
            raw_names = normalize_class_names(result.names)
            profile.validate_runtime_names(raw_names)
            semantic_ids = profile.semantic_class_ids
        if tuple(result.orig_shape) != (image_height, image_width):
            raise DetectionValidationError("Ultralytics 返回的原图尺寸与输入尺寸不一致。")
        detections = []
        boxes = result.boxes
        if boxes is not None:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy()
            if classes.ndim != 1 or xyxy.shape != (len(classes), 4) or confidences.shape != classes.shape:
                raise DetectionValidationError("检测框、置信度和类别数组的形状不一致。")
            for coords, score, raw_id in zip(xyxy, confidences, classes, strict=True):
                if (
                    not np.isfinite(raw_id)
                    or raw_id != int(raw_id)
                    or int(raw_id) not in raw_names
                    or int(raw_id) not in semantic_ids
                ):
                    raise UnknownClassError(f"未知检测类别：{raw_id!r}；禁止归入已佩戴口罩。")
                raw_class_id = int(raw_id)
                class_id = int(semantic_ids[raw_class_id])
                bbox = tuple(float(value) for value in coords)
                # Ultralytics has already restored xyxy to orig_shape. Do not scale again.
                detections.append(
                    Detection(
                        class_id, CLASS_NAMES[class_id], LABELS_ZH[class_id], float(score), bbox,
                        raw_class_id=raw_class_id, raw_class_name=raw_names[raw_class_id],
                    )
                )
        speed = result.speed
        try:
            timing = TimingMs(*(float(speed[key]) for key in ("preprocess", "inference", "postprocess")), total_ms)
        except (KeyError, TypeError, ValueError) as exc:
            raise DetectionValidationError("模型未返回有效的 preprocess/inference/postprocess 耗时。") from exc
        return cls(image_width, image_height, tuple(detections), timing, device)
