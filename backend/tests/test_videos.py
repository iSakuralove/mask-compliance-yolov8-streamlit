from __future__ import annotations

import asyncio
import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.config import Settings
from backend.app.schemas import DetectionOptions, DetectionResult, Summary
from backend.app.videos import VideoManager


class FakeRunner:
    """以固定结果隔离 YOLO，同时执行真实 FFprobe/FFmpeg 解码流程。"""

    async def predict(self, rgb: np.ndarray, options: DetectionOptions, request_id: str) -> DetectionResult:
        """返回对应输入尺寸的可核对帧结果。"""
        return DetectionResult(
            request_id=request_id,
            model_id=options.model_id,
            device="cpu",
            width=rgb.shape[1],
            height=rgb.shape[0],
            detections=[],
            summary=Summary(),
            inference_ms=1,
            service_ms=2,
        )


class SlowRunner(FakeRunner):
    """允许测试在当前帧阻塞期间请求取消，再验证安全退出。"""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def predict(self, rgb: np.ndarray, options: DetectionOptions, request_id: str) -> DetectionResult:
        self.started.set()
        await self.release.wait()
        return await super().predict(rgb, options, request_id)


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    """创建低成本 MP4；缺少系统 FFmpeg 时明确跳过解码集成测试。"""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("视频集成测试需要 ffmpeg 和 ffprobe")
    video_path = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            "color=c=red:s=64x48:r=5:d=0.4", "-c:v", "mpeg4",
            "-pix_fmt", "yuv420p", "-y", str(video_path),
        ],
        check=True,
        timeout=10,
        capture_output=True,
    )
    return video_path


def test_video_job_decodes_frames_and_deletes_upload(tiny_video: Path, tmp_path: Path) -> None:
    """真实视频完成逐帧解码后返回同帧结果并删除临时输入。"""
    async def run() -> None:
        manager = VideoManager(Settings(work_dir=tmp_path / "work"), FakeRunner())
        await manager.start()
        uploaded = manager.directory / "server-generated.upload"
        uploaded.write_bytes(tiny_video.read_bytes())
        job = manager.submit(uploaded, "mov", DetectionOptions(), "video-1")

        await asyncio.wait_for(job.task, timeout=5)

        assert job.status == "succeeded"
        assert job.frames_processed > 0
        assert job.preview is not None
        assert job.latest is not None
        assert job.latest.width == 64
        assert job.latest.height == 48
        assert not uploaded.exists()
        assert job.public()["preview_base64"]
        await manager.close()

    asyncio.run(run())


@pytest.mark.parametrize("rotation", [90, -90, 180])
def test_video_rotation_matches_ffmpeg_display_orientation(tmp_path: Path, rotation: int) -> None:
    """旋转元数据应同时校正推理尺寸、预览尺寸和画面方向。"""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("视频集成测试需要 ffmpeg 和 ffprobe")
    source_image = Image.new("RGB", (96, 64))
    source_image.paste("red", (0, 0, 48, 32))
    source_image.paste("green", (48, 0, 96, 32))
    source_image.paste("blue", (0, 32, 48, 64))
    source_image.paste("yellow", (48, 32, 96, 64))
    image_path, source, rotated = tmp_path / "source.png", tmp_path / "source.mp4", tmp_path / "rotated.mp4"
    source_image.save(image_path)
    subprocess.run([
        "ffmpeg", "-v", "error", "-loop", "1", "-i", str(image_path),
        "-t", "0.4", "-r", "5", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-y", str(source),
    ], check=True, capture_output=True, timeout=10)
    help_text = subprocess.check_output(["ffmpeg", "-h", "full"], stderr=subprocess.DEVNULL)
    if b"-display_rotation" in help_text:
        arguments = ["-display_rotation:v:0", str(rotation), "-i", str(source), "-c", "copy"]
    else:
        arguments = ["-i", str(source), "-c", "copy", "-metadata:s:v:0", f"rotate={rotation}"]
    subprocess.run(["ffmpeg", "-v", "error", *arguments, "-y", str(rotated)],
                   check=True, capture_output=True, timeout=10)
    reference = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(rotated), "-frames:v", "1",
        "-f", "image2pipe", "-c:v", "png", "pipe:1",
    ], timeout=10)
    expected = Image.open(io.BytesIO(reference)).convert("RGB")

    async def run() -> None:
        manager = VideoManager(Settings(work_dir=tmp_path / "work"), FakeRunner())
        await manager.start()
        uploaded = manager.directory / "rotation.upload"
        uploaded.write_bytes(rotated.read_bytes())
        try:
            job = manager.submit(uploaded, "mov", DetectionOptions(), "rotation")
            await asyncio.wait_for(job.task, 5)
            assert job.status == "succeeded"
            assert (job.latest.width, job.latest.height) == expected.size
            preview = Image.open(io.BytesIO(job.preview)).convert("RGB")
            assert preview.size == expected.size
            # JPEG 有损压缩，只比较远离边界的四个色块中心。
            for x in (expected.width // 4, expected.width * 3 // 4):
                for y in (expected.height // 4, expected.height * 3 // 4):
                    np.testing.assert_allclose(preview.getpixel((x, y)), expected.getpixel((x, y)), atol=5)
        finally:
            await manager.close()

    asyncio.run(run())


def test_video_cancel_waits_for_current_frame_and_deletes_upload(
    tiny_video: Path, tmp_path: Path
) -> None:
    """取消在途帧后结束为 cancelled，并释放上传文件。"""
    async def run() -> None:
        runner = SlowRunner()
        manager = VideoManager(Settings(work_dir=tmp_path / "work"), runner)
        await manager.start()
        uploaded = manager.directory / "cancel-me.upload"
        uploaded.write_bytes(tiny_video.read_bytes())
        job = manager.submit(uploaded, "mov", DetectionOptions(), "video-cancel")

        await asyncio.wait_for(runner.started.wait(), timeout=5)
        await manager.cancel_job(job.id)
        runner.release.set()
        await asyncio.wait_for(job.task, timeout=5)

        assert job.status == "cancelled"
        assert not uploaded.exists()
        await manager.close()

    asyncio.run(run())


def test_video_job_rejects_corrupt_container(tmp_path: Path) -> None:
    """损坏视频进入失败终态，不残留上传文件。"""
    if not shutil.which("ffprobe"):
        pytest.skip("视频集成测试需要 ffprobe")

    async def run() -> None:
        manager = VideoManager(Settings(work_dir=tmp_path / "work"), FakeRunner())
        await manager.start()
        uploaded = manager.directory / "broken.upload"
        uploaded.write_bytes(b"not a video container")
        job = manager.submit(uploaded, "mov", DetectionOptions(), "video-broken")

        await asyncio.wait_for(job.task, timeout=5)

        assert job.status == "failed"
        assert job.error is not None
        assert job.error["code"] == "INVALID_VIDEO"
        assert not uploaded.exists()
        await manager.close()

    asyncio.run(run())
