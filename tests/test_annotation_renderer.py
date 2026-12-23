import numpy as np
import pytest

from mask_detection import AnnotationRenderer, CLASS_NAMES, Detection, DetectionResult, LABELS_ZH, TimingMs
from mask_detection.errors import DetectionValidationError, FontError


def test_three_chinese_labels_draw_with_distinct_colors_and_preserve_input():
    image = np.full((200, 450, 3), 255, dtype=np.uint8)
    original = image.copy()
    detections = tuple(
        Detection(key, CLASS_NAMES[key], LABELS_ZH[key], 0.8, (key * 150 + 5, 40, key * 150 + 140, 160))
        for key in CLASS_NAMES
    )
    result = DetectionResult(450, 200, detections, TimingMs(1, 2, 3, 8), "cpu")
    output = AnnotationRenderer().render(image, result)
    assert np.array_equal(image, original)
    assert output.shape == image.shape
    assert output.dtype == np.uint8
    # Interior label-bar pixels use the original app's three semantic colors (in BGR).
    assert tuple(output[40, 5]) == (94, 197, 34)
    assert tuple(output[40, 155]) == (68, 68, 239)
    assert tuple(output[40, 305]) == (11, 158, 245)
    assert np.any(output != image)


def test_missing_font_raises_instead_of_silent_english_only_fallback(tmp_path):
    with pytest.raises(FontError):
        AnnotationRenderer(font_path=tmp_path / "missing.ttf")


def test_render_image_dimensions_must_match_result():
    result = DetectionResult(30, 20, (), TimingMs(0, 0, 0, 0), "cpu")
    with pytest.raises(DetectionValidationError):
        AnnotationRenderer().render(np.zeros((21, 30, 3), dtype=np.uint8), result)


def test_empty_render_returns_separate_equal_image():
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    result = DetectionResult(30, 20, (), TimingMs(0, 0, 0, 0), "cpu")
    output = AnnotationRenderer().render(image, result)
    assert np.array_equal(image, output)
    assert not np.shares_memory(image, output)
