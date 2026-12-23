from __future__ import annotations

# 线程和自动安装环境必须在导入数值库、推理模块前设置。
# ruff: noqa: E402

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
import numpy as np
import torch

from mask_detection import AnnotationRenderer, DetectionResult, ImageCodec, InferenceService, ModelCatalog, ModelInfo, ModelManager, ModelProfile

from .errors import APIError
from .settings import Settings


class InferenceGateway:
    """有界并行处理 CPU 阶段，只串行共享模型推理和切换。"""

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
        self.cpu_limiter = anyio.CapacityLimiter(settings.max_pending_predictions)
        self.admission = anyio.CapacityLimiter(settings.max_pending_predictions)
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

    def _decode(self, data: bytes, frame: bool) -> tuple[np.ndarray, float]:
        started = time.perf_counter()
        codec = self.frame_codec if frame else self.codec
        image = codec.decode(data)
        return image, (time.perf_counter() - started) * 1000

    def _predict(self, image: np.ndarray, conf: float, iou: float) -> tuple[DetectionResult, ModelInfo, float]:
        started = time.perf_counter()
        with self._state_lock:
            service, info = self.service, self.info
        result = service.predict_image(image, conf, iou)
        return result, info, (time.perf_counter() - started) * 1000

    def _outputs(self, image: np.ndarray, result: DetectionResult, include_original: bool) -> tuple[dict, dict | None, float, float]:
        started = time.perf_counter()
        annotated = self.renderer.render(image, result)
        rendered = time.perf_counter()
        annotation = {
            "mime_type": "image/png", "filename": "mask_detection.png",
            "data_url": "data:image/png;base64," + base64.b64encode(self.codec.encode_png(annotated)).decode("ascii"),
        }
        original = None
        if include_original:
            original = {
                "mime_type": "image/png", "filename": "original.png",
                "data_url": "data:image/png;base64," + base64.b64encode(self.codec.encode_png(image)).decode("ascii"),
            }
        encoded = time.perf_counter()
        return annotation, original, (rendered - started) * 1000, (encoded - rendered) * 1000

    async def predict(self, data: bytes, conf: float, iou: float, request_id: str,
                      include_original: bool = True, frame: bool = False) -> dict:
        max_bytes = self.settings.max_frame_bytes if frame else self.settings.max_upload_bytes
        if not data:
            raise APIError("empty_image", "图片内容为空，请重新选择图片。")
        if len(data) > max_bytes:
            raise APIError("image_too_large", f"图片超过 {max_bytes // (1024 * 1024)} MB 上限。", 413)
        started = time.perf_counter()
        if frame:
            # 等待者数量受 WebSocket 连接上限约束，CapacityLimiter 按等待顺序分配。
            await self.admission.acquire()
        else:
            try:
                self.admission.acquire_nowait()
            except anyio.WouldBlock as exc:
                raise APIError("inference_busy", "推理服务忙，请等待当前检测完成后重试。", 429) from exc
        self.pending += 1
        try:
            image, decode_ms = await anyio.to_thread.run_sync(
                functools.partial(self._decode, data, frame), limiter=self.cpu_limiter,
            )
            result, info, predict_ms = await anyio.to_thread.run_sync(
                functools.partial(self._predict, image, conf, iou),
                limiter=self.limiter,
            )
            response = {
                **result.to_dict(), "request_id": request_id, "counting_unit": "detection_boxes",
                "model_id": info.model_id, "model_label": info.display_name,
                "engine": info.engine, "contract_id": info.contract_id,
                "parameters": {"conf": conf, "iou": iou, "input_size": info.input_shape[-1]},
            }
            render_ms = encode_ms = 0.0
            if not frame:
                annotation, original, render_ms, encode_ms = await anyio.to_thread.run_sync(
                    functools.partial(self._outputs, image, result, include_original), limiter=self.cpu_limiter,
                )
                response.update(annotation=annotation, original=original)
            total_ms = decode_ms + predict_ms + render_ms + encode_ms
            request_ms = (time.perf_counter() - started) * 1000
            response["processing_ms"] = {
                "decode": decode_ms, "predict": predict_ms, "render": render_ms, "encode": encode_ms,
                "total": total_ms, "request_total": request_ms,
                "queue_and_dispatch": max(0.0, request_ms - total_ms),
            }
            return response
        finally:
            self.pending -= 1
            self.admission.release()


def configure_threads(settings: Settings) -> None:
    cv2.setNumThreads(settings.threads)
    torch.set_num_threads(settings.threads)
