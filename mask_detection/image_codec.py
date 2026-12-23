"""Bounded JPG/PNG decoding, EXIF normalization, and BGR PNG encoding."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageOps, JpegImagePlugin, PngImagePlugin

from .errors import ImageCodecError, ImageValidationError


class ImageCodec:
    def __init__(self, max_bytes: int = 20 * 1024 * 1024, max_pixels: int = 25_000_000):
        if type(max_bytes) is not int or type(max_pixels) is not int or min(max_bytes, max_pixels) < 1:
            raise ValueError("图片字节数和像素数上限必须为正整数。")
        self.max_bytes = max_bytes
        self.max_pixels = max_pixels

    @staticmethod
    def validate_bgr(image_bgr: np.ndarray) -> None:
        if (
            not isinstance(image_bgr, np.ndarray)
            or image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or min(image_bgr.shape[:2]) < 1
        ):
            raise ImageValidationError("输入必须为非空 uint8 HWC 三通道 BGR numpy 数组。")

    def decode(self, data: bytes | bytearray | memoryview) -> np.ndarray:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ImageCodecError("图片内容必须为 bytes、bytearray 或 memoryview。")
        byte_count = data.nbytes if isinstance(data, memoryview) else len(data)
        if not 0 < byte_count <= self.max_bytes:
            raise ImageCodecError(f"图片内容为空、类型无效或超过 {self.max_bytes} 字节上限。")
        payload = bytes(data)
        if payload.startswith(b"\x89PNG\r\n\x1a\n"):
            decoder = PngImagePlugin.PngImageFile
        elif payload.startswith(b"\xff\xd8\xff"):
            decoder = JpegImagePlugin.JpegImageFile
        else:
            raise ImageCodecError("只接受具有有效文件标识的 JPG/JPEG/PNG 图片。")
        try:
            # Direct plugin construction bypasses Ultralytics' patched Image.open,
            # whose unsupported-input fallback can attempt to install pi-heif.
            with decoder(io.BytesIO(payload)) as image:
                width, height = image.size
                if min(width, height) < 1 or width * height > self.max_pixels:
                    raise ImageCodecError(f"图片超过 {self.max_pixels} 像素上限或尺寸无效。")
                image.load()
                upright = ImageOps.exif_transpose(image)
                try:
                    rgb = np.array(upright.convert("RGB"), dtype=np.uint8)
                finally:
                    upright.close()
        except ImageCodecError:
            raise
        except (OSError, ValueError, SyntaxError) as exc:
            raise ImageCodecError(f"图片解码失败：{exc}") from exc
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def read(self, path: str | Path) -> np.ndarray:
        image_path = Path(path)
        try:
            if image_path.stat().st_size > self.max_bytes:
                raise ImageCodecError(f"图片超过 {self.max_bytes} 字节上限：{image_path}")
            data = image_path.read_bytes()
        except OSError as exc:
            raise ImageCodecError(f"无法读取图片：{image_path}；{exc}") from exc
        return self.decode(data)

    @staticmethod
    def encode_png(image_bgr: np.ndarray) -> bytes:
        ImageCodec.validate_bgr(image_bgr)
        try:
            success, encoded = cv2.imencode(".png", np.ascontiguousarray(image_bgr))
        except cv2.error as exc:
            raise ImageCodecError(f"PNG 编码失败：{exc}") from exc
        if not success:
            raise ImageCodecError("PNG 编码器没有返回有效图片。")
        return encoded.tobytes()
