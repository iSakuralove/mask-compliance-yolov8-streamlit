"""串行模型执行器；所有 YOLO 状态仅由同一个工作线程访问。"""

from __future__ import annotations

import asyncio
import gc
import io
import logging
import os
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .catalog import MODELS, classify_label
from .config import Settings
from .errors import ApiError
from .schemas import Detection, DetectionOptions, DetectionResult, Summary

LOGGER = logging.getLogger(__name__)


def decode_image(content: bytes, settings: Settings) -> np.ndarray:
    """校验真实格式、像素和 EXIF 朝向，返回 RGB；失败抛出 ApiError。"""
    if not content:
        raise ApiError(422, "EMPTY_FILE", "文件为空，请重新选择图片。")
    if len(content) > settings.max_image_bytes:
        raise ApiError(413, "FILE_TOO_LARGE", "图片超过 10 MiB 容量上限。")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ApiError(415, "UNSUPPORTED_IMAGE", "仅支持 JPEG 和 PNG 图片。")
                if image.width * image.height > settings.max_image_pixels:
                    raise ApiError(413, "IMAGE_TOO_LARGE", "图片像素超过容量上限。")
                image.load()
                return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ApiError(413, "IMAGE_TOO_LARGE", "图片像素超过容量上限。") from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ApiError(422, "INVALID_IMAGE", "图片损坏或内容并非有效图片。") from error


class YoloEngine:
    """按需加载一个可信模型，复用原版 BGR 预处理和 YOLO predict。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.active_id: str | None = None
        self.device = "未加载"
        self.model = None

    def load(self, model_id: str) -> None:
        """在工作线程切换并预热模型；资源缺失或后端不可用时抛 ApiError。"""
        if self.active_id == model_id:
            return
        model_path = self.settings.asset_dir / "model" / MODELS[model_id]["filename"]
        if not model_path.is_file():
            raise ApiError(503, "MODEL_UNAVAILABLE", "模型文件缺失，请检查服务部署。")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.settings.work_dir / "ultralytics"))
        os.environ.setdefault("TORCH_HOME", str(self.settings.work_dir / "torch"))
        # 禁用运行时自动安装，依赖变化只能通过已锁定的安装流程发生。
        os.environ["YOLO_AUTOINSTALL"] = "False"
        import torch
        from ultralytics import YOLO

        use_cuda = self.settings.device != "cpu" and torch.cuda.is_available()
        if self.settings.device == "cuda" and not use_cuda:
            raise ApiError(503, "CUDA_UNAVAILABLE", "配置要求 CUDA，但当前没有可用 GPU。")
        if model_path.suffix == ".onnx" and use_cuda:
            import onnxruntime

            use_cuda = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
            if self.settings.device == "cuda" and not use_cuda:
                raise ApiError(503, "CUDA_UNAVAILABLE", "ONNX CUDA provider 不可用。")
        self.model = None
        self.active_id = None
        self.device = "未加载"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = YOLO(str(model_path), task="detect")
        device: int | str = 0 if use_cuda else "cpu"
        model.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=device, verbose=False)
        if model_path.suffix == ".onnx":
            providers = model.predictor.model.session.get_providers()
            if self.settings.device == "cuda" and "CUDAExecutionProvider" not in providers:
                raise ApiError(503, "CUDA_UNAVAILABLE", "ONNX 会话未启用 CUDA。")
            self.device = "cuda:0" if "CUDAExecutionProvider" in providers else "cpu"
        else:
            self.device = "cuda:0" if use_cuda else "cpu"
        self.model = model
        self.active_id = model_id

    def predict(self, rgb: np.ndarray, options: DetectionOptions, request_id: str) -> DetectionResult:
        """返回数值检测结果和分类统计；不在执行器之外访问 YOLO。"""
        started = time.perf_counter()
        self.load(options.model_id)
        prediction = self.model.predict(
            source=np.ascontiguousarray(rgb[:, :, ::-1]),
            conf=options.confidence,
            iou=options.iou,
            device=0 if self.device.startswith("cuda") else "cpu",
            verbose=False,
        )[0]
        detections = []
        summary = Summary()
        if prediction.boxes is not None:
            for box in prediction.boxes:
                class_id = int(box.cls[0].item())
                raw_label = str(prediction.names.get(class_id, class_id))
                label, group = classify_label(raw_label)
                summary.total += 1
                setattr(summary, group, getattr(summary, group) + 1)
                detections.append(
                    Detection(
                        class_id=class_id, raw_label=raw_label, label=label, group=group,
                        confidence=float(box.conf[0].item()),
                        bbox_xyxy=tuple(float(value) for value in box.xyxy[0].tolist()),
                    )
                )
        return DetectionResult(
            request_id=request_id, model_id=options.model_id, device=self.device,
            width=rgb.shape[1], height=rgb.shape[0], detections=detections, summary=summary,
            inference_ms=float(prediction.speed.get("inference", 0)),
            service_ms=(time.perf_counter() - started) * 1000,
        )


class InferenceRunner:
    """有界调度；请求取消后也等底层运算完成才归还容量。"""

    def __init__(self, settings: Settings, factory: Callable = YoloEngine) -> None:
        self.settings = settings
        self.engine = factory(settings)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mask-inference")
        self.pending = 0
        self.ready = False

    def validate_model(self, model_id: str) -> None:
        """只接受注册模型；不允许客户端指定文件或网络地址。"""
        if model_id not in MODELS:
            raise ApiError(404, "MODEL_NOT_FOUND", "模型不存在，请从列表中选择。")

    async def start(self) -> None:
        """默认模型预热失败时保留健康接口，但 readiness 明确为失败。"""
        try:
            self.validate_model(self.settings.default_model)
            await self.run(self.engine.load, self.settings.default_model)
            self.ready = True
        except Exception:
            LOGGER.exception("默认模型预热失败")

    async def run(self, function: Callable, *args):
        """提交一个工作单元；容量不足抛 429，不阻塞事件循环。"""
        if self.pending >= self.settings.max_pending_inferences:
            raise ApiError(429, "INFERENCE_BUSY", "推理服务繁忙，请稍后重试。")
        self.pending += 1
        future = asyncio.get_running_loop().run_in_executor(self.executor, function, *args)

        def completed(done: asyncio.Future) -> None:
            self.pending -= 1
            # 客户端取消后仍取走异常，避免无人接收的 Future 警告。
            if not done.cancelled():
                done.exception()

        future.add_done_callback(completed)
        return await asyncio.shield(future)

    async def predict(self, rgb: np.ndarray, options: DetectionOptions, request_id: str) -> DetectionResult:
        """按请求隔离参数，模型错误转换为稳定的服务错误。"""
        self.validate_model(options.model_id)
        started = time.perf_counter()
        try:
            detection = await self.run(self.engine.predict, rgb, options, request_id)
            detection.service_ms = (time.perf_counter() - started) * 1000
            self.ready = True
            return detection
        except ApiError:
            self.ready = self.engine.active_id is not None
            raise
        except Exception as error:
            self.ready = self.engine.active_id is not None
            LOGGER.exception("模型推理失败 request_id=%s", request_id)
            raise ApiError(503, "MODEL_UNAVAILABLE", "模型推理失败，请检查后端运行环境。") from error

    async def close(self) -> None:
        """等待实际工作结束后退出，避免进程关闭时中断模型写入。"""
        await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=True)
