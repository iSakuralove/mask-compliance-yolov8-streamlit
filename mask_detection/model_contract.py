"""Frozen identity and metadata checks for the production candidate."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .errors import ModelContractError, ModelIntegrityError

CLASS_NAMES = MappingProxyType(
    {0: "with_mask", 1: "without_mask", 2: "mask_weared_incorrect"}
)
LABELS_ZH = MappingProxyType(
    {0: "已佩戴口罩", 1: "未佩戴口罩", 2: "佩戴不规范"}
)
DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[1] / "config" / "model_contract.json"
WEIGHTS_FILENAME = "yolov8s_unified_3cls_best.pt"


def validate_class_names(names: Any) -> None:
    """Require exactly the three integer IDs and their original English names."""
    if (
        not isinstance(names, Mapping)
        or any(type(key) is not int for key in names)
        or dict(names) != dict(CLASS_NAMES)
    ):
        raise ModelContractError(
            f"类别契约不一致：期望 {dict(CLASS_NAMES)!r}，实际 {names!r}。"
            "禁止将未知类别归入已佩戴口罩。"
        )


@dataclass(frozen=True)
class ModelContract:
    contract_id: str
    weights_path: Path
    sha256: str
    checkpoint_ultralytics_version: str
    task: str = "detect"
    model_format: str = "pt"
    input_size: int = 640

    def __post_init__(self) -> None:
        if not isinstance(self.weights_path, Path):
            raise ModelContractError("weights_path 必须为 pathlib.Path。")
        if self.weights_path.name != WEIGHTS_FILENAME or self.model_format != "pt":
            raise ModelContractError(f"本阶段只允许 {WEIGHTS_FILENAME}，不自动切换 ONNX。")
        if self.task != "detect" or type(self.input_size) is not int or self.input_size != 640:
            raise ModelContractError("模型契约必须为 detect，输入尺寸必须为 640。")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ModelContractError("sha256 必须为已冻结的 64 位小写十六进制指纹。")
        if (
            not isinstance(self.contract_id, str) or not self.contract_id
            or not isinstance(self.checkpoint_ultralytics_version, str)
            or not self.checkpoint_ultralytics_version
        ):
            raise ModelContractError("必须记录契约标识和权重的 Ultralytics 版本。")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONTRACT_PATH) -> ModelContract:
        contract_path = Path(path).resolve()
        try:
            data = json.loads(contract_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ModelContractError(f"无法读取模型契约：{contract_path}；{exc}") from exc
        expected_fields = {
            "schema_version", "contract_id", "weights_path", "sha256", "task", "format",
            "input_size", "checkpoint_ultralytics_version", "classes", "bbox_format",
            "bbox_coordinate_space",
        }
        if not isinstance(data, dict) or set(data) != expected_fields:
            raise ModelContractError("模型契约字段不完整或包含不支持的字段。")
        expected_classes = [
            {"id": key, "name": name, "label_zh": LABELS_ZH[key]}
            for key, name in CLASS_NAMES.items()
        ]
        classes = data["classes"]
        if (
            classes != expected_classes
            or any(type(item.get("id")) is not int for item in classes)
        ):
            raise ModelContractError("模型契约的三分类英文/中文映射被修改。")
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ModelContractError("不支持的模型契约 schema_version。")
        if data["bbox_format"] != "xyxy" or data["bbox_coordinate_space"] != "original_image_pixels":
            raise ModelContractError("bbox 必须采用原始输入图片像素坐标 xyxy。")
        if not isinstance(data["weights_path"], str) or not data["weights_path"]:
            raise ModelContractError("weights_path 必须是非空本地文件路径。")
        return cls(
            contract_id=data["contract_id"],
            weights_path=(contract_path.parent / data["weights_path"]).resolve(),
            sha256=data["sha256"],
            task=data["task"],
            model_format=data["format"],
            input_size=data["input_size"],
            checkpoint_ultralytics_version=data["checkpoint_ultralytics_version"],
        )

    def verify_weights(self) -> str:
        """Hash the local file without downloading, rewriting, or choosing another model."""
        if not self.weights_path.is_file():
            raise ModelIntegrityError(f"正式模型文件不存在：{self.weights_path}")
        try:
            with self.weights_path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise ModelIntegrityError(f"无法读取正式模型文件：{self.weights_path}；{exc}") from exc
        if actual != self.sha256:
            raise ModelIntegrityError(
                f"模型权重指纹不一致，文件可能被替换：{self.weights_path}；"
                f"期望 SHA-256={self.sha256}，实际 SHA-256={actual}。"
            )
        return actual

    def validate_model(self, model: Any) -> None:
        if getattr(model, "task", None) != self.task:
            raise ModelContractError(f"模型 task 必须为 detect，实际为 {getattr(model, 'task', None)!r}。")
        validate_class_names(model.names)
        try:
            class_count = model.model.model[-1].nc
        except (AttributeError, IndexError, TypeError) as exc:
            raise ModelContractError("无法读取模型检测头的类别数。") from exc
        if type(class_count) is not int or class_count != 3:
            raise ModelContractError(f"模型检测头必须为 3 类，实际为 {class_count!r}。")
        checkpoint = getattr(model, "ckpt", None)
        if not isinstance(checkpoint, dict):
            raise ModelContractError("无法读取 PyTorch 权重的版本和训练输入尺寸。")
        train_args = checkpoint.get("train_args")
        imgsz = train_args.get("imgsz") if isinstance(train_args, dict) else None
        valid_size = (type(imgsz) is int and imgsz == 640) or (
            isinstance(imgsz, (list, tuple))
            and len(imgsz) == 2
            and all(type(value) is int and value == 640 for value in imgsz)
        )
        if not valid_size:
            raise ModelContractError(f"权重训练输入尺寸必须为 640，实际为 {imgsz!r}。")
        version = checkpoint.get("version")
        if version != self.checkpoint_ultralytics_version:
            raise ModelContractError(
                f"权重版本不一致：期望 {self.checkpoint_ultralytics_version!r}，实际 {version!r}。"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "weights_path": str(self.weights_path),
            "sha256": self.sha256,
            "task": self.task,
            "format": self.model_format,
            "input_size": self.input_size,
            "checkpoint_ultralytics_version": self.checkpoint_ultralytics_version,
            "classes": [
                {"id": key, "name": name, "label_zh": LABELS_ZH[key]}
                for key, name in CLASS_NAMES.items()
            ],
            "bbox_format": "xyxy",
            "bbox_coordinate_space": "original_image_pixels",
        }
