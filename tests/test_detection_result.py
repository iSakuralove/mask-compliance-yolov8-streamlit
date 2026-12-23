from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mask_detection import CLASS_NAMES, Detection, DetectionResult, LABELS_ZH
from mask_detection.errors import DetectionValidationError, ModelContractError, UnknownClassError


def raw_result(classes=(0, 1, 2), confidence=None, bbox=None, names=None, shape=(80, 120)):
    count = len(classes)
    return SimpleNamespace(
        names=dict(CLASS_NAMES) if names is None else names,
        orig_shape=shape,
        speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0},
        boxes=SimpleNamespace(
            xyxy=torch.tensor(bbox if bbox is not None else [[1.25, 2.5, 40.75, 60.5]] * count).reshape(count, 4),
            conf=torch.tensor(confidence if confidence is not None else [0.8] * count),
            cls=torch.tensor(classes),
        ),
    )


def convert(raw):
    return DetectionResult.from_ultralytics(raw, 120, 80, "cpu", 8.0)


def test_three_categories_preserved_and_original_pixel_coordinates():
    result = convert(raw_result())
    assert result.summary == {"total": 3, "with_mask": 1, "without_mask": 1, "mask_weared_incorrect": 1}
    assert result.detections[0].bbox == (1.25, 2.5, 40.75, 60.5)
    assert [d.label_zh for d in result.detections] == list(LABELS_ZH.values())
    assert result.to_dict()["bbox_format"] == "xyxy"
    assert result.to_dict()["bbox_coordinate_space"] == "original_image_pixels"


def test_empty_result_keeps_all_zero_counts():
    result = convert(raw_result(classes=()))
    assert result.summary == {"total": 0, "with_mask": 0, "without_mask": 0, "mask_weared_incorrect": 0}
    assert result.to_dict()["detections"] == []


@pytest.mark.parametrize("class_id", [-1, 3, 7, 0.5, np.nan, np.inf])
def test_unknown_and_fractional_classes_raise(class_id):
    with pytest.raises(UnknownClassError, match="禁止归入已佩戴口罩"):
        convert(raw_result(classes=(class_id,)))


def test_unknown_result_names_raise_instead_of_mapping_compliant():
    with pytest.raises(ModelContractError):
        convert(raw_result(classes=(0,), names={0: "unknown"}))


@pytest.mark.parametrize("score", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_confidence_rejected(score):
    with pytest.raises(DetectionValidationError):
        convert(raw_result(classes=(0,), confidence=[score]))


@pytest.mark.parametrize("bbox", [
    [-1, 2, 40, 60], [1, -2, 40, 60], [1, 2, 121, 60], [1, 2, 40, 81],
    [40, 2, 1, 60], [1, 60, 40, 2], [1, 2, 1, 60], [1, 2, np.nan, 60],
])
def test_invalid_original_bbox_rejected(bbox):
    with pytest.raises(DetectionValidationError):
        convert(raw_result(classes=(0,), bbox=[bbox]))


def test_orig_shape_mismatch_rejected():
    with pytest.raises(DetectionValidationError):
        convert(raw_result(shape=(640, 640)))


def test_incorrect_wear_cannot_be_constructed_as_compliant():
    with pytest.raises(DetectionValidationError):
        Detection(2, "with_mask", "已佩戴口罩", 0.8, (1, 2, 40, 60))


def test_summary_copy_cannot_mutate_result():
    result = convert(raw_result())
    result.summary["with_mask"] = 999
    assert result.summary["with_mask"] == 1
