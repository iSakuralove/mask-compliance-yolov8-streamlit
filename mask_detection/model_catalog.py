"""Verified local model profiles and their semantic class mappings."""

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
from .model_contract import CLASS_NAMES, LABELS_ZH, ModelContract

MODEL_CATALOG_PATH = Path(__file__).resolve().parents[1] / "config" / "model_catalog.json"
MODEL_GROUP_LABELS = {
    "original": "原始模型",
    "first_training": "第一次训练模型",
    "current": "当前模型",
}


def normalize_class_names(names: Any) -> dict[int, str]:
    if not isinstance(names, Mapping):
        raise ModelContractError(f"模型类别映射必须是字典，实际为 {names!r}。")
    normalized: dict[int, str] = {}
    for key, value in names.items():
        try:
            class_id = int(key)
        except (TypeError, ValueError) as exc:
            raise ModelContractError(f"模型类别 ID 无效：{key!r}。") from exc
        if type(key) is not int and str(class_id) != str(key):
            raise ModelContractError(f"模型类别 ID 无效：{key!r}。")
        if not isinstance(value, str) or not value:
            raise ModelContractError(f"模型类别名称无效：{value!r}。")
        normalized[class_id] = value
    return normalized


@dataclass(frozen=True)
class ModelClass:
    class_id: int
    name: str
    label_zh: str
    semantic_id: int


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    label: str
    short_label: str
    description: str
    weights_path: Path
    sha256: str
    task: str
    model_format: str
    engine: str
    input_size: int
    checkpoint_ultralytics_version: str | None
    recommended: bool
    classes: tuple[ModelClass, ...]
    model_group: str = "first_training"

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str):
            raise ModelContractError(f"模型 ID 无效：{self.model_id!r}。")
        if not re.fullmatch(r"[a-z][a-z0-9_-]+", self.model_id):
            raise ModelContractError(f"模型 ID 无效：{self.model_id!r}。")
        if not isinstance(self.model_group, str) or self.model_group not in MODEL_GROUP_LABELS:
            raise ModelContractError(f"模型分组无效：{self.model_group!r}。")
        if any(not isinstance(value, str) or not value for value in (self.label, self.short_label, self.description, self.engine)):
            raise ModelContractError("模型目录中的显示名称、描述和引擎必须为非空字符串。")
        if self.checkpoint_ultralytics_version is not None and (
            not isinstance(self.checkpoint_ultralytics_version, str) or not self.checkpoint_ultralytics_version
        ):
            raise ModelContractError("checkpoint_ultralytics_version 必须为非空字符串或 null。")
        if type(self.recommended) is not bool:
            raise ModelContractError("模型目录中的 recommended 必须为布尔值。")
        if not isinstance(self.weights_path, Path) or not self.weights_path.is_absolute() or not self.weights_path.name:
            raise ModelContractError("模型权重必须是非空的绝对路径。")
        if not isinstance(self.task, str) or not isinstance(self.model_format, str) or self.task != "detect" or self.model_format not in {"pt", "onnx"}:
            raise ModelContractError("模型目录只支持 detect 任务的 pt 或 onnx 权重。")
        if type(self.input_size) is not int or self.input_size != 640:
            raise ModelContractError("模型目录中的输入尺寸必须为 640。")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ModelContractError("模型目录中的 sha256 必须为 64 位小写十六进制指纹。")
        if not self.classes or not all(isinstance(item, ModelClass) for item in self.classes) or any(
            type(item.class_id) is not int
            or not isinstance(item.name, str) or not item.name
            or not isinstance(item.label_zh, str) or not item.label_zh
            or type(item.semantic_id) is not int
            for item in self.classes
        ):
            raise ModelContractError("模型类别字段无效。")
        if [item.class_id for item in self.classes] != list(range(len(self.classes))):
            raise ModelContractError("模型类别 ID 必须从 0 连续排列。")
        if any(item.semantic_id not in CLASS_NAMES for item in self.classes):
            raise ModelContractError("模型类别必须映射到三种固定口罩语义。")

    @property
    def raw_class_names(self) -> Mapping[int, str]:
        return MappingProxyType({item.class_id: item.name for item in self.classes})

    @property
    def semantic_class_ids(self) -> Mapping[int, int]:
        return MappingProxyType({item.class_id: item.semantic_id for item in self.classes})

    @property
    def model_group_label(self) -> str:
        return MODEL_GROUP_LABELS[self.model_group]

    def verify_weights(self) -> str:
        if not self.weights_path.is_file():
            raise ModelIntegrityError(f"模型文件不存在：{self.weights_path}")
        try:
            with self.weights_path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise ModelIntegrityError(f"无法读取模型文件：{self.weights_path}；{exc}") from exc
        if actual != self.sha256:
            raise ModelIntegrityError(
                f"模型权重指纹不一致：{self.weights_path}；期望 SHA-256={self.sha256}，实际 SHA-256={actual}。"
            )
        return actual

    def validate_model(self, model: Any) -> None:
        if getattr(model, "task", None) != self.task:
            raise ModelContractError(f"模型 task 必须为 detect，实际为 {getattr(model, 'task', None)!r}。")
        actual_names = normalize_class_names(getattr(model, "names", None))
        if dict(actual_names) != dict(self.raw_class_names):
            raise ModelContractError(
                f"模型类别契约不一致：期望 {dict(self.raw_class_names)!r}，实际 {actual_names!r}。"
            )
        if self.model_format == "pt":
            try:
                class_count = model.model.model[-1].nc
            except (AttributeError, IndexError, TypeError):
                class_count = len(actual_names)
            if type(class_count) is not int or class_count != len(self.classes):
                raise ModelContractError("模型检测头类别数与模型目录不一致。")
            checkpoint = getattr(model, "ckpt", None)
            if not isinstance(checkpoint, dict):
                raise ModelContractError("无法读取 PyTorch 权重的训练输入尺寸。")
            train_args = checkpoint.get("train_args")
            imgsz = train_args.get("imgsz") if isinstance(train_args, dict) else None
            valid_size = (type(imgsz) is int and imgsz == self.input_size) or (
                isinstance(imgsz, (list, tuple))
                and len(imgsz) == 2
                and all(type(value) is int and value == self.input_size for value in imgsz)
            )
            if not valid_size:
                raise ModelContractError(f"权重训练输入尺寸必须为 {self.input_size}，实际为 {imgsz!r}。")
            if self.checkpoint_ultralytics_version and checkpoint.get("version") != self.checkpoint_ultralytics_version:
                raise ModelContractError("权重版本与模型目录不一致。")

    def validate_runtime_names(self, names: Any) -> None:
        if normalize_class_names(names) != dict(self.raw_class_names):
            raise ModelContractError("运行时模型类别与模型目录不一致。")

    def to_dict(self, *, available: bool | None = None, availability_error: str | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {
            "model_id": self.model_id,
            "model_group": self.model_group,
            "model_group_label": self.model_group_label,
            "label": self.label,
            "short_label": self.short_label,
            "description": self.description,
            "weights_filename": self.weights_path.name,
            "weights_url": f"/api/v1/models/{self.model_id}/weights",
            "sha256": self.sha256,
            "model_format": self.model_format,
            "browser_supported": self.model_format == "onnx",
            "engine": self.engine,
            "input_size": self.input_size,
            "class_count": len(self.classes),
            "recommended": self.recommended,
            "classes": [
                {
                    "id": item.class_id,
                    "name": item.name,
                    "label_zh": item.label_zh,
                    "semantic_id": item.semantic_id,
                }
                for item in self.classes
            ],
        }
        if available is not None:
            result["available"] = available
        if availability_error:
            result["availability_error"] = availability_error
        return result

    @classmethod
    def from_contract(cls, contract: ModelContract) -> ModelProfile:
        return cls(
            model_id=contract.contract_id, model_group="first_training",
            label=contract.contract_id, short_label=contract.contract_id,
            description="冻结的三分类 PyTorch 模型", weights_path=contract.weights_path,
            sha256=contract.sha256, task=contract.task, model_format=contract.model_format,
            engine="PyTorch", input_size=contract.input_size,
            checkpoint_ultralytics_version=contract.checkpoint_ultralytics_version, recommended=True,
            classes=tuple(
                ModelClass(class_id, name, LABELS_ZH[class_id], class_id)
                for class_id, name in CLASS_NAMES.items()
            ),
        )


class ModelCatalog:
    def __init__(self, profiles: tuple[ModelProfile, ...]):
        if not profiles or len({profile.model_id for profile in profiles}) != len(profiles):
            raise ModelContractError("模型目录必须包含唯一的模型 ID。")
        self.profiles = profiles
        self._by_id = {profile.model_id: profile for profile in profiles}

    @classmethod
    def load(cls, path: str | Path = MODEL_CATALOG_PATH) -> ModelCatalog:
        catalog_path = Path(path).resolve()
        try:
            data = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ModelContractError(f"无法读取模型目录：{catalog_path}；{exc}") from exc
        if not isinstance(data, dict) or set(data) != {"schema_version", "models"} or data["schema_version"] != 1:
            raise ModelContractError("模型目录 schema_version 或字段不受支持。")
        if not isinstance(data["models"], list):
            raise ModelContractError("模型目录 models 必须为列表。")
        profiles = []
        expected_fields = {
            "id", "label", "short_label", "description", "weights_path", "sha256",
            "task", "format", "engine", "input_size", "checkpoint_ultralytics_version",
            "recommended", "classes",
        }
        for raw in data["models"]:
            if not isinstance(raw, dict) or set(raw) - {"model_group"} != expected_fields or not isinstance(raw["classes"], list):
                raise ModelContractError("模型目录条目字段不完整或包含未知字段。")
            classes = tuple(
                ModelClass(
                    class_id=item["id"], name=item["name"], label_zh=item["label_zh"],
                    semantic_id=item["semantic_id"],
                )
                for item in raw["classes"]
                if isinstance(item, dict) and set(item) == {"id", "name", "label_zh", "semantic_id"}
            )
            if len(classes) != len(raw["classes"]):
                raise ModelContractError("模型目录中的类别字段无效。")
            profiles.append(cls._profile_from_raw(raw, catalog_path.parent, classes))
        return cls(tuple(profiles))

    @staticmethod
    def _profile_from_raw(raw: dict[str, Any], base: Path, classes: tuple[ModelClass, ...]) -> ModelProfile:
        weights_path = raw["weights_path"]
        if not isinstance(weights_path, str) or not weights_path:
            raise ModelContractError("模型目录中的 weights_path 必须为非空字符串。")
        model_group = raw.get("model_group", "first_training")
        if "model_group" not in raw:
            if raw["id"] in ("baseline_pt", "baseline_onnx", "original_7cls_pt", "original_7cls_onnx"):
                model_group = "original"
            elif raw["id"] in ("hardcase_v3_pt", "hardcase_v3_onnx"):
                model_group = "current"
        return ModelProfile(
            model_id=raw["id"], model_group=model_group, label=raw["label"], short_label=raw["short_label"],
            description=raw["description"], weights_path=(base / weights_path).resolve(),
            sha256=raw["sha256"], task=raw["task"], model_format=raw["format"],
            engine=raw["engine"], input_size=raw["input_size"],
            checkpoint_ultralytics_version=raw["checkpoint_ultralytics_version"],
            recommended=raw["recommended"], classes=classes,
        )

    def get(self, model_id: str) -> ModelProfile:
        try:
            return self._by_id[model_id]
        except KeyError as exc:
            raise ModelContractError(f"没有找到模型 {model_id!r}。") from exc

    def to_dict(self, active_model_id: str) -> list[dict[str, Any]]:
        models = []
        for profile in self.profiles:
            try:
                profile.verify_weights()
            except ModelIntegrityError as exc:
                models.append({
                    **profile.to_dict(available=False),
                    "active": profile.model_id == active_model_id,
                    "availability_error": str(exc),
                })
            else:
                models.append({**profile.to_dict(available=True), "active": profile.model_id == active_model_id})
        return models
