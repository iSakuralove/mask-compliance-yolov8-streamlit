"""The single image prediction interface, independent of any web framework."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from numbers import Real

import numpy as np

from .detection_result import DetectionResult
from .errors import InferenceError, MaskDetectionError, ParameterValidationError
from .image_codec import ImageCodec
from .model_manager import ModelManager


class InferenceService:
    def __init__(self, model_manager: ModelManager | None = None):
        self.model_manager = model_manager if model_manager is not None else ModelManager()

    @staticmethod
    def _threshold(value: float, name: str) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ParameterValidationError(f"{name} 必须为 [0, 1] 内的有限数值。")
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ParameterValidationError(f"{name} 必须为 [0, 1] 内的有限数值，实际为 {value!r}。")
        return value

    def predict_image(self, image_bgr: np.ndarray, conf: float = 0.40, iou: float = 0.45) -> DetectionResult:
        """Return xyxy float boxes in the supplied BGR image's original pixel space.

        timing_ms.total includes validation, lock waiting, integrity checks, model
        prediction and result conversion. First-call loading/warmup is included if
        the caller has not loaded the model. Decode and rendering are separate.
        """
        started = time.perf_counter()
        ImageCodec.validate_bgr(image_bgr)
        conf = self._threshold(conf, "conf")
        iou = self._threshold(iou, "iou")
        height, width = image_bgr.shape[:2]
        with self.model_manager.prediction_lock:
            model = self.model_manager.load()
            try:
                raw_results = model.predict(
                    source=np.ascontiguousarray(image_bgr),
                    **self.model_manager.prediction_kwargs(conf, iou),
                )
            except MaskDetectionError:
                raise
            except Exception as exc:
                raise InferenceError(f"图片推理失败：{exc}") from exc
            if not isinstance(raw_results, (list, tuple)) or len(raw_results) != 1:
                raise InferenceError("单图推理必须返回只包含一个结果的列表。")
            device, _, _ = self.model_manager.validate_runtime(model)
            converted = DetectionResult.from_ultralytics(
                raw_results[0], width, height, device, (time.perf_counter() - started) * 1000.0,
                profile=self.model_manager.profile,
            )
            measured_inference = getattr(getattr(model, "predictor", None), "accurate_inference_ms", None)
            if (
                not isinstance(measured_inference, Real)
                or not math.isfinite(float(measured_inference))
                or measured_inference < 0
            ):
                measured_inference = converted.timing_ms.inference
            timing = replace(converted.timing_ms, total=(time.perf_counter() - started) * 1000.0)
            timing = replace(timing, inference=float(measured_inference))
            return replace(converted, timing_ms=timing)
