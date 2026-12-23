from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json

import pytest

from mask_detection import CLASS_NAMES, LABELS_ZH, ModelContract, ModelManager
from mask_detection.errors import ModelContractError, ModelIntegrityError, ModelLoadError
from mask_detection.model_contract import DEFAULT_CONTRACT_PATH, WEIGHTS_FILENAME


def metadata_model(**changes):
    fields = {
        "task": "detect",
        "names": dict(CLASS_NAMES),
        "model": SimpleNamespace(model=[SimpleNamespace(nc=3)]),
        "ckpt": {"version": "8.4.253", "train_args": {"imgsz": 640}},
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


def test_frozen_contract_file():
    contract = ModelContract.load()
    assert contract.weights_path.name == WEIGHTS_FILENAME
    assert contract.sha256 == "7dc263b7f60c145660325637b2b20352495694ef0fc8a9d548edd54fa07e7e04"
    assert contract.input_size == 640
    assert contract.task == "detect"
    assert contract.model_format == "pt"
    assert dict(LABELS_ZH) == {0: "已佩戴口罩", 1: "未佩戴口罩", 2: "佩戴不规范"}


@pytest.mark.parametrize("field,value", [
    ("task", "segment"), ("format", "onnx"), ("input_size", 320),
    ("input_size", True), ("sha256", "not-a-hash"),
    ("bbox_format", "xywh"), ("bbox_coordinate_space", "normalized"),
    ("classes", [{"id": 0, "name": "unknown", "label_zh": "已佩戴口罩"}]),
    ("schema_version", 2), ("contract_id", 12),
])
def test_invalid_contract_rejected(tmp_path, field, value):
    data = json.loads(DEFAULT_CONTRACT_PATH.read_text(encoding="utf-8"))
    data[field] = value
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ModelContractError):
        ModelContract.load(path)


@pytest.mark.parametrize("changes", [
    {"task": "segment"},
    {"names": {0: "with_mask", 1: "without_mask"}},
    {"names": {0: "without_mask", 1: "with_mask", 2: "mask_weared_incorrect"}},
    {"names": {**dict(CLASS_NAMES), 3: "unknown"}},
    {"model": SimpleNamespace(model=[SimpleNamespace(nc=4)])},
    {"ckpt": {"version": "8.4.253", "train_args": {"imgsz": 320}}},
    {"ckpt": {"version": "8.4.253", "train_args": {}}},
    {"ckpt": {"version": "wrong", "train_args": {"imgsz": 640}}},
])
def test_model_metadata_mismatch_rejected(changes):
    with pytest.raises(ModelContractError):
        ModelContract.load().validate_model(metadata_model(**changes))


def test_valid_metadata_and_square_size():
    contract = ModelContract.load()
    contract.validate_model(metadata_model())
    contract.validate_model(metadata_model(ckpt={"version": "8.4.253", "train_args": {"imgsz": [640, 640]}}))


def test_missing_weight_does_not_invoke_loader(tmp_path):
    contract = replace(ModelContract.load(), weights_path=tmp_path / WEIGHTS_FILENAME)
    with patch("mask_detection.model_manager._create_yolo_model") as loader:
        with pytest.raises(ModelIntegrityError, match="不存在"):
            ModelManager(contract).load()
        loader.assert_not_called()


def test_replaced_weight_rejected_even_for_cached_model(tmp_path):
    path = tmp_path / WEIGHTS_FILENAME
    path.write_bytes(b"original")
    contract = replace(ModelContract.load(), weights_path=path, sha256=hashlib.sha256(b"original").hexdigest())
    manager = ModelManager(contract)
    cached = object()
    manager._model = cached
    assert manager.load() is cached
    path.write_bytes(b"replaced")  # Only a small, temporary fake weight is modified.
    with patch("mask_detection.model_manager._create_yolo_model") as loader:
        with pytest.raises(ModelIntegrityError, match="指纹不一致"):
            manager.load()
        loader.assert_not_called()


def test_loader_failure_is_explicit(tmp_path):
    path = tmp_path / WEIGHTS_FILENAME
    path.write_bytes(b"not-a-pytorch-checkpoint")
    contract = replace(ModelContract.load(), weights_path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with patch("mask_detection.model_manager._create_yolo_model", side_effect=RuntimeError("controlled loader failure")):
        with pytest.raises(ModelLoadError, match="controlled loader failure"):
            ModelManager(contract, device="cpu").load()


def test_unavailable_explicit_cuda_does_not_fallback():
    with patch("mask_detection.model_manager.torch.cuda.is_available", return_value=False):
        with pytest.raises(ModelLoadError, match="不可用"):
            ModelManager(device="cuda:0")._resolve_device()


def test_actual_corrupt_checkpoint_has_explicit_load_error(tmp_path):
    path = tmp_path / WEIGHTS_FILENAME
    path.write_bytes(b"corrupt-pytorch-checkpoint")
    contract = replace(ModelContract.load(), weights_path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ModelLoadError, match="模型加载/初始化失败"):
        ModelManager(contract, device="cpu").load()
