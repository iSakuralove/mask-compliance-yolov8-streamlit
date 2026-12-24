"""Load one verified PyTorch model and serialize access to its predictor."""

from __future__ import annotations

import os
import platform
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .errors import MaskDetectionError, ModelContractError, ModelIntegrityError, ModelLoadError
from .model_catalog import ModelProfile
from .model_contract import CLASS_NAMES, ModelContract


def _create_yolo_model(weights_path: Path) -> Any:
    cache = Path(__file__).resolve().parents[1] / ".cache"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache / "ultralytics"))
    os.environ.setdefault("TORCH_HOME", str(cache / "torch"))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    # Infer the task from the checkpoint instead of forcing a possibly wrong task.
    return YOLO(str(weights_path))


def _fixed_size_predictor(input_size: int) -> type:
    from ultralytics.models.yolo.detect.predict import DetectionPredictor

    class FixedSizeDetectionPredictor(DetectionPredictor):
        def inference(self, im: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            device = torch.device(self.device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            output = super().inference(im, *args, **kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            self.accurate_inference_ms = (time.perf_counter() - started) * 1000.0
            return output

        def preprocess(self, images: Any) -> torch.Tensor:
            tensor = super().preprocess(images)
            self.contract_input_shape = tuple(tensor.shape)
            expected = (1, 3, input_size, input_size)
            if self.contract_input_shape != expected:
                raise ModelContractError(
                    f"模型实际输入必须为 {expected!r}，实际为 {self.contract_input_shape!r}。"
                )
            return tensor

    return FixedSizeDetectionPredictor


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    display_name: str
    engine: str
    class_count: int
    contract_id: str
    weights_path: str
    sha256: str
    size_bytes: int
    task: str
    model_format: str
    input_shape: tuple[int, int, int, int]
    device: str
    device_name: str
    checkpoint_ultralytics_version: str | None
    runtime_ultralytics_version: str
    runtime_torch_version: str
    runtime_python_version: str
    architecture: str
    raw_class_names: dict[int, str]
    model_group: str = "first_training"
    model_group_label: str = "第一次训练模型"

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "input_shape": list(self.input_shape),
            "class_names": dict(CLASS_NAMES),
        }


class ModelManager:
    def __init__(
        self,
        contract: ModelContract | None = None,
        device: str | int = "auto",
        profile: ModelProfile | None = None,
    ):
        if contract is not None and profile is not None:
            raise ModelContractError("不能同时指定 contract 和 profile。")
        if profile is None:
            contract = contract if contract is not None else ModelContract.load()
            profile = ModelProfile.from_contract(contract)
        self.contract = contract if contract is not None else profile
        self.profile = profile
        self.requested_device = device
        self.prediction_lock = threading.RLock()
        self._model: Any = None
        self._info: ModelInfo | None = None
        self._device: str | None = None
        self._predictor_type: type | None = None
        self._verified_weight_signature: tuple[int, int, int, int] | None = None
        self._verified_weight_digest: str | None = None

    def _resolve_device(self) -> str:
        requested = self.requested_device
        if requested == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if type(requested) is int:
            requested = f"cuda:{requested}"
        try:
            device = torch.device(requested)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ModelLoadError(f"无效推理设备：{self.requested_device!r}。") from exc
        if device.type == "cpu":
            return "cpu"
        if device.type != "cuda":
            raise ModelLoadError("本阶段只支持 CPU 和 CUDA 推理设备。")
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ModelLoadError(f"指定的 CUDA 设备不可用：cuda:{index}；不会静默切换设备。")
        return f"cuda:{index}"

    def prediction_kwargs(self, conf: float, iou: float) -> dict[str, Any]:
        if self._device is None or self._predictor_type is None:
            raise ModelLoadError("必须先加载模型，才能创建推理参数。")
        return {
            "conf": conf,
            "iou": iou,
            "imgsz": self.profile.input_size,
            "rect": False,
            "device": self._device,
            "predictor": self._predictor_type,
            "batch": 1,
            "stream": False,
            "quantize": None,
            "augment": False,
            "classes": None,
            "agnostic_nms": False,
            "max_det": 300,
            "save": False,
            "save_txt": False,
            "save_crop": False,
            "show": False,
            "verbose": False,
        }

    def validate_runtime(self, model: Any) -> tuple[str, str, tuple[int, int, int, int]]:
        predictor = model.predictor
        actual_device = str(predictor.device)
        actual_format = predictor.model.format
        shape = getattr(predictor, "contract_input_shape", None)
        if actual_format != self.profile.model_format:
            raise ModelContractError(
                f"实际模型格式必须为 {self.profile.model_format!r}，实际为 {actual_format!r}。"
            )
        if actual_device != self._device:
            raise ModelContractError(f"实际设备 {actual_device!r} 与选定设备 {self._device!r} 不一致。")
        expected_shape = (1, 3, self.profile.input_size, self.profile.input_size)
        if shape != expected_shape or tuple(predictor.imgsz) != (self.profile.input_size, self.profile.input_size):
            raise ModelContractError(f"实际推理输入尺寸违反模型契约：{shape!r}。")
        self.profile.validate_runtime_names(predictor.model.names)
        return actual_device, actual_format, shape

    def _weight_signature(self) -> tuple[int, int, int, int]:
        path = self.profile.weights_path
        if not path.is_file():
            raise ModelIntegrityError(f"模型文件不存在：{path}")
        try:
            stat = path.stat()
        except OSError as exc:
            raise ModelIntegrityError(f"无法读取模型文件属性：{path}；{exc}") from exc
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino

    def _verify_weights_for_load(self) -> str:
        signature = self._weight_signature()
        if signature == self._verified_weight_signature and self._verified_weight_digest == self.profile.sha256:
            assert self._verified_weight_digest is not None
            return self._verified_weight_digest
        digest = self.contract.verify_weights()
        self._verified_weight_signature = self._weight_signature()
        self._verified_weight_digest = digest
        return digest

    def load(self) -> Any:
        """Load the model once and recheck its file metadata on cached calls."""
        with self.prediction_lock:
            digest = self._verify_weights_for_load()
            if self._model is not None:
                return self._model
            self._device = self._resolve_device()
            try:
                model = _create_yolo_model(self.profile.weights_path)
                self.profile.validate_model(model)
                if self.profile.model_format == "pt" and not isinstance(model.model, torch.nn.Module):
                    raise ModelContractError("实际模型不是 PyTorch 模块。")
                self._predictor_type = _fixed_size_predictor(self.profile.input_size)
                if self.profile.model_format == "pt":
                    model.to(self._device)
                model.predict(
                    source=np.zeros((self.profile.input_size, self.profile.input_size, 3), dtype=np.uint8),
                    **self.prediction_kwargs(0.40, 0.45),
                )
                actual_device, actual_format, shape = self.validate_runtime(model)
                # Catch replacement during model initialization as well.
                self.contract.verify_weights()
                self._verified_weight_signature = self._weight_signature()
                self._verified_weight_digest = digest
                from ultralytics import __version__ as ultralytics_version

                self._info = ModelInfo(
                    model_id=self.profile.model_id,
                    model_group=self.profile.model_group,
                    model_group_label=self.profile.model_group_label,
                    display_name=self.profile.label,
                    engine=self.profile.engine,
                    class_count=len(self.profile.classes),
                    contract_id=self.profile.model_id,
                    weights_path=str(self.profile.weights_path),
                    sha256=digest,
                    size_bytes=self.profile.weights_path.stat().st_size,
                    task=model.task,
                    model_format=actual_format,
                    input_shape=shape,
                    device=actual_device,
                    device_name=(
                        torch.cuda.get_device_name(torch.device(actual_device))
                        if actual_device.startswith("cuda:") else platform.processor() or "CPU"
                    ),
                    checkpoint_ultralytics_version=self.profile.checkpoint_ultralytics_version,
                    runtime_ultralytics_version=ultralytics_version,
                    runtime_torch_version=str(torch.__version__),
                    runtime_python_version=platform.python_version(),
                    architecture=type(model.model).__name__,
                    raw_class_names=dict(self.profile.raw_class_names),
                )
            except MaskDetectionError:
                raise
            except Exception as exc:
                raise ModelLoadError(
                    f"模型加载/初始化失败：{self.contract.weights_path}；设备={self._device}；{exc}"
                ) from exc
            self._model = model
            return model

    def verify_weights(self) -> str:
        return self.profile.verify_weights()

    @property
    def info(self) -> ModelInfo:
        with self.prediction_lock:
            if self._info is None:
                self.load()
            assert self._info is not None
            return self._info
