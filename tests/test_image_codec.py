import io
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from mask_detection import ImageCodec
from mask_detection.errors import ImageCodecError, ImageValidationError


def test_png_roundtrip_preserves_bgr_pixels():
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    image[:, :15] = (0, 0, 255)
    image[:, 15:] = (255, 0, 0)
    codec = ImageCodec()
    assert np.array_equal(codec.decode(codec.encode_png(image)), image)


def test_exif_jpeg_orientation_is_corrected():
    image = Image.new("RGB", (120, 80), color=(180, 50, 10))
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    decoded = ImageCodec().decode(buffer.getvalue())
    assert decoded.shape == (120, 80, 3)


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\xff\xd8\xffbad", b"\x89PNG\r\n\x1a\nbad"])
def test_invalid_encoded_image_does_not_call_pillow_open(payload):
    with patch.object(Image, "open", side_effect=AssertionError("Global Image.open must not be used")) as image_open:
        with pytest.raises(ImageCodecError):
            ImageCodec().decode(payload)
        image_open.assert_not_called()


def test_invalid_image_after_ultralytics_import_does_not_install_plugins():
    import ultralytics.utils.checks

    with patch.object(ultralytics.utils.checks, "check_requirements", side_effect=AssertionError("No auto-install")) as install:
        with pytest.raises(ImageCodecError):
            ImageCodec().decode(b"\xff\xd8\xffcorrupt")
        install.assert_not_called()


def test_pixel_and_byte_limits():
    encoded = ImageCodec.encode_png(np.zeros((20, 30, 3), dtype=np.uint8))
    with pytest.raises(ImageCodecError):
        ImageCodec(max_pixels=599).decode(encoded)
    with pytest.raises(ImageCodecError):
        ImageCodec(max_bytes=len(encoded) - 1).decode(encoded)
    with pytest.raises(ImageCodecError):
        ImageCodec(max_bytes=len(encoded) - 1).decode(memoryview(np.frombuffer(encoded, dtype=np.uint8).reshape(1, -1)))


@pytest.mark.parametrize("image", [
    None, [], np.zeros((20, 30), dtype=np.uint8), np.zeros((20, 30, 4), dtype=np.uint8),
    np.zeros((20, 30, 3), dtype=np.float32), np.zeros((0, 30, 3), dtype=np.uint8),
])
def test_invalid_bgr_arrays_rejected(image):
    with pytest.raises(ImageValidationError):
        ImageCodec.validate_bgr(image)


def test_missing_image_has_explicit_error(tmp_path):
    with pytest.raises(ImageCodecError, match="无法读取图片"):
        ImageCodec().read(tmp_path / "missing.png")
