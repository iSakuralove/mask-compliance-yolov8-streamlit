"""有界视频任务：FFmpeg 子进程可超时终止，取消和终态均清理上传文件。"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from .config import Settings
from .errors import ApiError
from .inference import InferenceRunner
from .schemas import DetectionOptions, DetectionResult

LOGGER = logging.getLogger(__name__)
TERMINAL = {"succeeded", "failed", "cancelled"}


@dataclass
class VideoJob:
    """内存任务状态；检测计数按当前帧解释，不代表跨帧去重人数。"""

    id: str
    path: Path
    format_name: Literal["mov", "avi"]
    options: DetectionOptions
    request_id: str
    status: str = "queued"
    frames_processed: int = 0
    total_frames: int = 0
    fps: float = 0
    latest: DetectionResult | None = None
    preview: bytes | None = None
    error: dict[str, str] | None = None
    finished_at: float | None = None
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None

    def public(self) -> dict:
        """返回可序列化状态，过滤路径、任务对象和二进制预览。"""
        return {
            "id": self.id,
            "status": self.status,
            "frames_processed": self.frames_processed,
            "total_frames": self.total_frames,
            "fps": self.fps,
            "model_id": self.options.model_id,
            "latest": self.latest.model_dump() if self.latest else None,
            "error": self.error,
            "preview_url": f"/api/v1/videos/{self.id}/preview" if self.preview else None,
            "preview_base64": base64.b64encode(self.preview).decode() if self.preview else None,
        }


class VideoManager:
    """最多保留有限数量任务；一个解码任务逐帧公平地提交到公共推理器。"""

    def __init__(self, settings: Settings, runner: InferenceRunner) -> None:
        self.settings = settings
        self.runner = runner
        self.directory = settings.work_dir / "videos"
        self.jobs: dict[str, VideoJob] = {}
        self.slots = asyncio.Semaphore(1)
        self.reaper: asyncio.Task | None = None
        self.uploads = 0

    async def start(self) -> None:
        """清理上次退出遗留的本服务上传文件，并启动周期清理。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in self.directory.glob("*.upload"):
            path.unlink(missing_ok=True)
        self.reaper = asyncio.create_task(self._reap())

    async def _reap(self) -> None:
        while True:
            await asyncio.sleep(30)
            self.expire()

    def expire(self) -> None:
        """删除到期终态任务；运行中的任务不按保留期限强行中断。"""
        now = time.monotonic()
        expired = [
            key for key, job in self.jobs.items()
            if job.finished_at is not None
            and now - job.finished_at >= self.settings.task_ttl_seconds
        ]
        for key in expired:
            self.jobs.pop(key)

    def ensure_capacity(self) -> None:
        """上传前限制并发上传及非终态任务数量。"""
        self.expire()
        active = sum(job.status not in TERMINAL for job in self.jobs.values())
        if active + self.uploads >= self.settings.max_jobs:
            raise ApiError(429, "VIDEO_BUSY", "视频任务已满，请等待完成或取消已有任务。")

    def submit(
        self,
        path: Path,
        format_name: Literal["mov", "avi"],
        options: DetectionOptions,
        request_id: str,
    ) -> VideoJob:
        """接收已校验大小的本地上传；返回立即可查询的任务。"""
        self.expire()
        if len(self.jobs) >= self.settings.max_retained_jobs:
            completed = [job for job in self.jobs.values() if job.status in TERMINAL]
            if completed:
                self.jobs.pop(min(completed, key=lambda job: job.finished_at or 0).id)
        job = VideoJob(uuid.uuid4().hex, path, format_name, options, request_id)
        self.jobs[job.id] = job
        job.task = asyncio.create_task(self._process(job))
        return job

    def get(self, job_id: str) -> VideoJob:
        """查询任务；重启、过期或未知任务都明确返回资源不存在。"""
        self.expire()
        if job_id not in self.jobs:
            raise ApiError(404, "VIDEO_NOT_FOUND", "视频任务不存在或已过期，请重新上传。")
        return self.jobs[job_id]

    async def cancel_job(self, job_id: str) -> VideoJob:
        """请求取消；当前帧结束后确认 cancelled，重复取消可安全调用。"""
        job = self.get(job_id)
        if job.status not in TERMINAL:
            job.cancel.set()
        return job

    async def _probe(self, job: VideoJob) -> dict:
        process = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
            "-f", job.format_name,
            "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames:stream_side_data=rotation:format=duration,format_name",
            "-of", "json", str(job.path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(), self.settings.decoder_timeout_seconds
            )
            if process.returncode != 0 or len(stdout) > 65536:
                raise ApiError(422, "INVALID_VIDEO", "视频无法解码或没有有效画面。")
            metadata = json.loads(stdout)
            stream = metadata["streams"][0]
            width, height = int(stream["width"]), int(stream["height"])
            duration = float(metadata["format"]["duration"])
            rate = stream["avg_frame_rate"].split("/")
            fps = float(rate[0]) / float(rate[1])
            if not all(math.isfinite(value) and value > 0 for value in (duration, fps)):
                raise ValueError("invalid video metadata")
            if width <= 0 or height <= 0 or width * height > self.settings.max_video_pixels:
                raise ApiError(413, "VIDEO_TOO_LARGE", "视频分辨率超过 1920×1080 像素总量上限。")
            if duration > self.settings.max_video_seconds or duration * fps > self.settings.max_video_frames:
                raise ApiError(413, "VIDEO_TOO_LONG", "视频超过 120 秒或 3600 帧上限。")
            rotation = float(next(
                (item["rotation"] for item in stream.get("side_data_list", []) if "rotation" in item),
                0,
            ))
            # ponytail: 固定 rawvideo 尺寸支持 90° 整数倍；任意角度需另行探测滤镜输出尺寸。
            if not math.isfinite(rotation) or not math.isclose(
                rotation, round(rotation / 90) * 90, abs_tol=0.01,
            ):
                raise ApiError(422, "INVALID_VIDEO", "视频旋转角度不受支持，请转换为常规 MP4。")
            if round(rotation / 90) % 2:
                width, height = height, width
            return {"width": width, "height": height, "fps": fps, "frames": math.ceil(duration * fps)}
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, json.JSONDecodeError) as error:
            raise ApiError(422, "INVALID_VIDEO", "视频元信息无效，请转换为常规 MP4 后重试。") from error
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    async def _process(self, job: VideoJob) -> None:
        process = None
        try:
            async with self.slots:
                if job.cancel.is_set():
                    return
                metadata = await self._probe(job)
                if job.cancel.is_set():
                    return
                job.status = "running"
                job.total_frames = metadata["frames"]
                job.fps = metadata["fps"]
                width, height = metadata["width"], metadata["height"]
                process = await asyncio.create_subprocess_exec(
                    "ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
                    "-f", job.format_name, "-i", str(job.path),
                    "-map", "0:v:0",
                    "-an", "-sn", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                    limit=width * height * 3 + 1,
                )
                while not job.cancel.is_set():
                    try:
                        frame = await asyncio.wait_for(
                            process.stdout.readexactly(width * height * 3),
                            self.settings.decoder_timeout_seconds,
                        )
                    except asyncio.IncompleteReadError as error:
                        if error.partial:
                            raise ApiError(422, "INVALID_VIDEO", "视频包含不完整画面。") from error
                        break
                    if job.frames_processed >= self.settings.max_video_frames:
                        raise ApiError(413, "VIDEO_TOO_LONG", "视频实际帧数超过上限。")
                    rgb = np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
                    # 队列已满时让出时间，不把其他客户端的容量压力误判成视频损坏。
                    while not job.cancel.is_set():
                        try:
                            detection = await self.runner.predict(rgb, job.options, job.request_id)
                            break
                        except ApiError as error:
                            if error.status != 429:
                                raise
                            await asyncio.sleep(0.1)
                    if job.cancel.is_set():
                        break
                    # 预览和检测结果在同一次状态更新中发布，轮询不会取到不同帧。
                    preview = await asyncio.to_thread(encode_preview, rgb)
                    job.latest = detection
                    job.preview = preview
                    job.frames_processed += 1
                if not job.cancel.is_set():
                    await asyncio.wait_for(process.wait(), self.settings.decoder_timeout_seconds)
                    if process.returncode or job.frames_processed == 0:
                        raise ApiError(422, "INVALID_VIDEO", "视频无法完整解码。")
                    job.status = "succeeded"
        except ApiError as error:
            job.error = {"code": error.code, "message": error.message}
            job.status = "failed"
        except (TimeoutError, FileNotFoundError):
            job.error = {"code": "VIDEO_DECODER_UNAVAILABLE", "message": "视频解码超时或 FFmpeg 未安装。"}
            job.status = "failed"
        except asyncio.CancelledError:
            job.cancel.set()
        except Exception:
            LOGGER.exception("视频任务失败 request_id=%s", job.request_id)
            job.error = {"code": "VIDEO_FAILED", "message": "视频处理失败，请检查服务日志。"}
            job.status = "failed"
        finally:
            if process is not None:
                if process.returncode is None:
                    process.kill()
                await process.wait()
            if job.cancel.is_set():
                job.status = "cancelled"
            job.finished_at = time.monotonic()
            job.path.unlink(missing_ok=True)

    async def close(self) -> None:
        """停止任务和解码子进程，完成临时文件清理。"""
        if self.reaper:
            self.reaper.cancel()
            await asyncio.gather(self.reaper, return_exceptions=True)
        tasks = []
        for job in self.jobs.values():
            if job.task and not job.task.done():
                job.cancel.set()
                job.task.cancel()
                tasks.append(job.task)
        await asyncio.gather(*tasks, return_exceptions=True)


def encode_preview(rgb: np.ndarray) -> bytes:
    """缩小预览以限制轮询流量，框坐标保留在检测原图空间供前端换算。"""
    output = io.BytesIO()
    preview = Image.fromarray(rgb)
    preview.thumbnail((960, 960))
    preview.save(output, format="JPEG", quality=80)
    return output.getvalue()
