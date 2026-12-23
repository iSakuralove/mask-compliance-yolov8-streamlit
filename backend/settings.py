from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_APP = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit"


@dataclass(frozen=True)
class Settings:
    device: str = "auto"
    model_id: str = "unified_pt"
    threads: int = 1
    max_upload_bytes: int = 20 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_frame_bytes: int = 5 * 1024 * 1024
    max_frame_pixels: int = 2_000_000
    max_pending_predictions: int = 2
    max_websockets: int = 4
    allowed_origins: tuple[str, ...] = (
        "http://127.0.0.1:5180", "http://localhost:5180",
        "http://127.0.0.1:8000", "http://localhost:8000",
    )
    data_dir: Path = field(default_factory=lambda: ROOT / "backend" / "data")
    frontend_dist: Path = field(default_factory=lambda: ROOT / "frontend" / "dist")

    def __post_init__(self) -> None:
        limits = (
            self.threads, self.max_upload_bytes, self.max_image_pixels,
            self.max_frame_bytes, self.max_frame_pixels,
            self.max_pending_predictions, self.max_websockets,
        )
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("线程数和资源上限必须为正整数。")

    @classmethod
    def from_environment(cls) -> Settings:
        defaults = cls()
        origins = os.environ.get("MASK_ALLOWED_ORIGINS")
        return cls(
            device=os.environ.get("MASK_DEVICE", "auto"),
            model_id=os.environ.get("MASK_MODEL_ID", "unified_pt"),
            threads=int(os.environ.get("MASK_THREADS", "1")),
            allowed_origins=tuple(part.strip().rstrip("/") for part in origins.split(",") if part.strip())
            if origins else defaults.allowed_origins,
        )
