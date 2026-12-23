from __future__ import annotations

import asyncio
import io
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.config import Settings
from backend.app.errors import ApiError
from backend.app.inference import InferenceRunner, decode_image
from backend.app.schemas import DetectionOptions, DetectionResult, Summary


class BlockingEngine:
    """用可控阻塞替代 YOLO，验证真实执行器的排队和取消行为。"""

    def __init__(self, settings: Settings) -> None:
        self.active_id: str | None = None
        self.device = "cpu"
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls: list[tuple[str, DetectionOptions]] = []
        self.threads: set[int] = set()

    def load(self, model_id: str) -> None:
        """记录在同一工作线程上的模型切换。"""
        self.active_id = model_id
        self.threads.add(threading.get_ident())

    def predict(self, rgb, options: DetectionOptions, request_id: str) -> DetectionResult:
        """阻塞首个请求，允许主线程在计算未结束时排队或取消。"""
        self.load(options.model_id)
        self.calls.append((request_id, options))
        if request_id == "first":
            self.started.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError("测试未释放首个推理请求")
        return DetectionResult(
            request_id=request_id,
            model_id=options.model_id,
            device=self.device,
            width=rgb.shape[1],
            height=rgb.shape[0],
            detections=[],
            summary=Summary(),
            inference_ms=1,
            service_ms=1,
        )


def test_inference_queue_is_bounded_and_preserves_each_request(tmp_path: Path) -> None:
    """两个请求顺序执行且参数互不覆盖，满容量的第三个请求返回 429。"""
    async def run() -> None:
        runner = InferenceRunner(
            Settings(work_dir=tmp_path, max_pending_inferences=2), BlockingEngine
        )
        first_options = DetectionOptions(model_id="unified-pt", confidence=0.55, iou=0.35)
        second_options = DetectionOptions(model_id="baseline-s", confidence=0.7, iou=0.5)
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        tasks = []
        try:
            await runner.start()
            tasks.append(asyncio.create_task(runner.predict(image, first_options, "first")))
            assert await asyncio.to_thread(runner.engine.started.wait, 5)
            tasks.append(asyncio.create_task(runner.predict(image, second_options, "second")))
            await asyncio.sleep(0)

            with pytest.raises(ApiError) as rejected:
                await runner.predict(image, DetectionOptions(), "overflow")
            assert rejected.value.status == 429
            assert rejected.value.code == "INFERENCE_BUSY"

            runner.engine.release.set()
            results = await asyncio.wait_for(asyncio.gather(*tasks), 5)
            assert [result.model_id for result in results] == ["unified-pt", "baseline-s"]
            assert runner.engine.calls == [("first", first_options), ("second", second_options)]
            assert len(runner.engine.threads) == 1
        finally:
            runner.engine.release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await runner.close()

    asyncio.run(run())


def test_cancelled_request_keeps_capacity_until_computation_finishes(tmp_path: Path) -> None:
    """取消客户端等待不会释放仍在计算的槽位，计算结束后可接受新请求。"""
    async def run() -> None:
        runner = InferenceRunner(
            Settings(work_dir=tmp_path, max_pending_inferences=1), BlockingEngine
        )
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        task = None
        try:
            await runner.start()
            task = asyncio.create_task(runner.predict(image, DetectionOptions(), "first"))
            assert await asyncio.to_thread(runner.engine.started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            with pytest.raises(ApiError) as rejected:
                await runner.predict(image, DetectionOptions(), "while-running")
            assert rejected.value.code == "INFERENCE_BUSY"
            runner.engine.release.set()

            async def next_request() -> DetectionResult:
                while True:
                    try:
                        return await runner.predict(image, DetectionOptions(), "after-finish")
                    except ApiError as error:
                        if error.code != "INFERENCE_BUSY":
                            raise
                        await asyncio.sleep(0)

            result = await asyncio.wait_for(next_request(), 5)
            assert result.request_id == "after-finish"
            assert [request_id for request_id, _ in runner.engine.calls] == ["first", "after-finish"]
        finally:
            runner.engine.release.set()
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
            await runner.close()

    asyncio.run(run())


def test_image_decode_applies_exif_orientation() -> None:
    """相机 JPEG 的 EXIF 方向先归一化，检测坐标使用旋转后的尺寸。"""
    image = Image.new("RGB", (8, 6), color=(20, 30, 40))
    exif = image.getexif()
    exif[274] = 6
    content = io.BytesIO()
    image.save(content, format="JPEG", exif=exif)

    decoded = decode_image(content.getvalue(), Settings())

    assert decoded.shape == (8, 6, 3)
