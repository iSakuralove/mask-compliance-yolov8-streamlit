from __future__ import annotations

import base64
import functools
import os
import threading
import time

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")
os.environ["YOLO_AUTOINSTALL"] = "false"

import anyio
import cv2
import torch

from mask_detection import AnnotationRenderer, ImageCodec, InferenceService, ModelCatalog, ModelInfo, ModelManager, ModelProfile

from .errors import APIError
from .settings import Settings


class InferenceGateway:
    """Bound accepted work and serialize the shared predictor off the event loop."""

    def __init__(self, manager: ModelManager, settings: Settings, catalog: ModelCatalog):
        self.manager = manager
        self.info = manager.info
        self.settings = settings
        self.catalog = catalog
        self.service = InferenceService(manager)
        self.codec = ImageCodec(settings.max_upload_bytes, settings.max_image_pixels)
        self.frame_codec = ImageCodec(settings.max_frame_bytes, settings.max_frame_pixels)
        self.renderer = AnnotationRenderer()
        self.limiter = anyio.CapacityLimiter(1)
        self.pending = 0
        self.websocket_count = 0
        self._state_lock = threading.RLock()

    @property
    def active_profile(self) -> ModelProfile:
        with self._state_lock:
            return self.manager.profile

    def model_options(self) -> list[dict]:
        with self._state_lock:
            return self.catalog.to_dict(self.manager.profile.model_id)

    def switch_model(self, model_id: str) -> ModelInfo:
        profile = self.catalog.get(model_id)
        with self._state_lock:
            if profile.model_id == self.active_profile.model_id:
                self.manager.load()
                return self.info
            next_manager = ModelManager(profile=profile, device=self.settings.device)
            next_manager.load()
            self.manager = next_manager
            self.service = InferenceService(next_manager)
            self.info = next_manager.info
            return self.info

    def snapshot(self) -> tuple[ModelManager, ModelInfo, ModelProfile]:
        with self._state_lock:
            manager = self.manager
            return manager, self.info, manager.profile

    def verified_snapshot(self) -> tuple[ModelManager, ModelInfo, ModelProfile]:
        with self._state_lock:
            manager = self.manager
            manager.verify_weights()
            return manager, self.info, manager.profile

    def _execute(
        self, data: bytes, conf: float, iou: float, request_id: str,
        include_original: bool, frame: bool, include_annotation: bool,
    ) -> dict:
        started = time.perf_counter()
        codec = self.frame_codec if frame else self.codec
        image = codec.decode(data)
        decoded = time.perf_counter()
        result = self.service.predict_image(image, conf, iou)
        inferred = time.perf_counter()
        rendered = time.perf_counter()
        annotation = None
        if include_annotation:
            annotated = self.renderer.render(image, result)
            rendered = time.perf_counter()
            annotation = {
                "mime_type": "image/png", "filename": "mask_detection.png",
                "data_url": "data:image/png;base64," + base64.b64encode(codec.encode_png(annotated)).decode("ascii"),
            }
        original = None
        if include_original:
            original = {
                "mime_type": "image/png", "filename": "original.png",
                "data_url": "data:image/png;base64," + base64.b64encode(codec.encode_png(image)).decode("ascii"),
            }
        encoded = time.perf_counter()
        return {
            **result.to_dict(), "request_id": request_id, "counting_unit": "detection_boxes",
            "model_id": self.info.model_id, "model_label": self.info.display_name,
            "engine": self.info.engine, "contract_id": self.info.contract_id,
            "parameters": {"conf": conf, "iou": iou, "input_size": 640},
            "processing_ms": {
                "decode": (decoded - started) * 1000,
                "predict": (inferred - decoded) * 1000,
                "render": (rendered - inferred) * 1000,
                "encode": (encoded - rendered) * 1000,
                "total": (encoded - started) * 1000,
            },
            "annotation": annotation, "original": original,
        }

    async def predict(
        self, data: bytes, conf: float, iou: float, request_id: str,
        include_original: bool = True, frame: bool = False, include_annotation: bool = True,
    ) -> dict:
        max_bytes = self.settings.max_frame_bytes if frame else self.settings.max_upload_bytes
        if not data:
            raise APIError("empty_image", "图片内容为空，请重新选择图片。")
        if len(data) > max_bytes:
            raise APIError("image_too_large", f"图片超过 {max_bytes // (1024 * 1024)} MB 上限。", 413)
        # These operations execute on the single event-loop thread before yielding.
        if self.pending >= self.settings.max_pending_predictions:
            raise APIError("inference_busy", "推理服务忙，请等待当前检测完成后重试。", 429)
        self.pending += 1
        started = time.perf_counter()
        try:
            response = await anyio.to_thread.run_sync(
                functools.partial(
                    self._execute, data, conf, iou, request_id,
                    include_original, frame, include_annotation,
                ),
                limiter=self.limiter,
            )
            response["processing_ms"]["request_total"] = (time.perf_counter() - started) * 1000
            return response
        finally:
            self.pending -= 1


def configure_threads(settings: Settings) -> None:
    cv2.setNumThreads(settings.threads)
    torch.set_num_threads(settings.threads)
