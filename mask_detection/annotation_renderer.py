"""Render three distinct Chinese labels without changing the image dimensions."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detection_result import DetectionResult
from .errors import DetectionValidationError, FontError
from .image_codec import ImageCodec
from .model_contract import LABELS_ZH

COLORS_RGB = {0: (34, 197, 94), 1: (239, 68, 68), 2: (245, 158, 11)}


@lru_cache(maxsize=32)
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        font = ImageFont.truetype(path, size)
        missing = font.getmask("\U0010ffff")
        missing_signature = (missing.size, bytes(missing))
        for char in set("".join(LABELS_ZH.values())):
            mask = font.getmask(char)
            if not mask.getbbox() or (mask.size, bytes(mask)) == missing_signature:
                raise FontError(f"字体缺少所需中文字符 {char!r}：{path}")
        return font
    except (OSError, ValueError) as exc:
        raise FontError(f"中文字体加载失败：{path}；{exc}") from exc


class AnnotationRenderer:
    def __init__(self, font_path: str | Path | None = None):
        font_path = font_path or os.environ.get("MASK_FONT_PATH")
        windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        candidates = [Path(font_path)] if font_path is not None else [
            windows_fonts / "msyhbd.ttc",
            windows_fonts / "msyh.ttc",
            windows_fonts / "simhei.ttf",
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
            Path.home() / ".local/share/fonts/NotoSansCJKsc-Regular.otf",
            Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            Path("/System/Library/Fonts/PingFang.ttc"),
        ]
        problems = []
        for path in candidates:
            if not path.is_file():
                continue
            try:
                font = _load_font(str(path.resolve()), 20)
                self.font_path = path.resolve()
                self.font_name = font.getname()
                break
            except FontError as exc:
                problems.append(str(exc))
        else:
            raise FontError(
                "未找到覆盖全部三分类标签的中文字体，请通过 font_path 指定可用字体。"
                + ("；".join(problems) if problems else "")
            )

    def render(self, image_bgr: np.ndarray, result: DetectionResult) -> np.ndarray:
        ImageCodec.validate_bgr(image_bgr)
        height, width = image_bgr.shape[:2]
        if (width, height) != (result.image_width, result.image_height):
            raise DetectionValidationError("绘制输入图片尺寸与检测结果的原图尺寸不一致。")
        if not result.detections:
            return image_bgr.copy()
        pil_image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        scale_base = min(width, height)
        font_size = max(11, min(26, int(scale_base * 0.032)))
        line_width = max(2, min(4, int(scale_base * 0.005)))
        pad = 3 if scale_base < 450 else 5
        font = _load_font(str(self.font_path), font_size)
        for detection in result.detections:
            color = COLORS_RGB[detection.class_id]
            x1, y1, x2, y2 = (
                min(width - 1, round(detection.bbox[0])),
                min(height - 1, round(detection.bbox[1])),
                min(width - 1, round(detection.bbox[2])),
                min(height - 1, round(detection.bbox[3])),
            )
            draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=line_width)
            caption = f"{detection.label_zh} {detection.confidence * 100:.1f}%"
            text_bbox = draw.textbbox((0, 0), caption, font=font)
            label_width = min(width, text_bbox[2] - text_bbox[0] + pad * 2)
            label_height = min(height, text_bbox[3] - text_bbox[1] + pad * 2)
            left = min(x1, width - label_width)
            top = max(0, y1 - label_height)
            draw.rectangle(
                [(left, top), (left + label_width - 1, top + label_height - 1)], fill=color
            )
            draw.text(
                (left + pad - text_bbox[0], top + pad - text_bbox[1]),
                caption,
                fill=(255, 255, 255),
                font=font,
            )
        return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
