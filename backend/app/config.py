"""运行配置；路径只在服务端解析，容量限制适用于全部客户端。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = REPOSITORY_ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit"


@dataclass(frozen=True)
class Settings:
    """集中定义受控演示的资源上限，测试可显式替换目录和限额。"""

    asset_dir: Path = LEGACY_ROOT
    work_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("MASK_WORK_DIR", str(REPOSITORY_ROOT / ".cache" / "api"))
        )
    )
    default_model: str = "unified-pt"
    device: str = field(default_factory=lambda: os.getenv("MASK_DEVICE", "auto"))
    max_image_bytes: int = 10 * 1024 * 1024
    max_upload_overhead_bytes: int = 64 * 1024
    max_image_pixels: int = 20_000_000
    max_video_bytes: int = 100 * 1024 * 1024
    max_video_pixels: int = 1920 * 1080
    max_video_seconds: float = 120
    max_video_frames: int = 3600
    max_jobs: int = 2
    max_retained_jobs: int = 20
    max_pending_inferences: int = 8
    max_streams: int = 4
    task_ttl_seconds: float = 1800
    decoder_timeout_seconds: float = 10
    stream_timeout_seconds: float = 30

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("MASK_DEVICE 必须是 auto、cpu 或 cuda")
