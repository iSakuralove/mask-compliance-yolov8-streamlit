from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mask_detection import InferenceService
from mask_detection.errors import ImageValidationError, InferenceError, ParameterValidationError


def stub_manager(predictions=None, failure=None):
    predict = Mock(return_value=predictions, side_effect=failure)
    return SimpleNamespace(
        prediction_lock=nullcontext(),
        load=Mock(return_value=SimpleNamespace(predict=predict)),
        prediction_kwargs=Mock(return_value={}),
        validate_runtime=Mock(return_value=("cpu", "pt", (1, 3, 640, 640))),
    )


@pytest.mark.parametrize("name,value", [
    ("conf", -0.1), ("conf", 1.1), ("conf", float("nan")), ("conf", float("inf")),
    ("conf", True), ("conf", "0.4"), ("iou", -0.1), ("iou", 1.1), ("iou", None),
])
def test_invalid_threshold_rejected_before_loading(name, value):
    manager = stub_manager()
    parameters = {"conf": 0.4, "iou": 0.45, name: value}
    with pytest.raises(ParameterValidationError):
        InferenceService(manager).predict_image(np.zeros((20, 30, 3), dtype=np.uint8), **parameters)
    manager.load.assert_not_called()


def test_invalid_image_rejected_before_loading():
    manager = stub_manager()
    with pytest.raises(ImageValidationError):
        InferenceService(manager).predict_image(np.zeros((20, 30), dtype=np.uint8), 0.4, 0.45)
    manager.load.assert_not_called()


@pytest.mark.parametrize("predictions", [None, [], [object(), object()]])
def test_wrong_number_of_prediction_results_rejected(predictions):
    with pytest.raises(InferenceError):
        InferenceService(stub_manager(predictions)).predict_image(np.zeros((20, 30, 3), dtype=np.uint8))


def test_predictor_failure_is_explicit():
    with pytest.raises(InferenceError, match="controlled inference failure"):
        InferenceService(stub_manager(failure=RuntimeError("controlled inference failure"))).predict_image(
            np.zeros((20, 30, 3), dtype=np.uint8)
        )
