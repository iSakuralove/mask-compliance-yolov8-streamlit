from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.catalog import classify_label
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas import DetectionOptions, DetectionResult, Summary


class FakeEngine:
    """为 API 集成测试提供可观察的模型元信息。"""

    active_id = "unified-pt"
    device = "cpu"


class FakeRunner:
    """只替代模型边界，保留 FastAPI 的真实请求处理。"""

    def __init__(self) -> None:
        self.engine = FakeEngine()
        self.ready = False
        self.calls: list[tuple[DetectionOptions, str]] = []

    async def start(self) -> None:
        """模拟默认模型预热成功。"""
        self.ready = True

    async def close(self) -> None:
        """模拟释放模型资源。"""

    async def predict(self, rgb, options: DetectionOptions, request_id: str) -> DetectionResult:
        """记录调用参数并返回固定检测结果。"""
        self.calls.append((options, request_id))
        return DetectionResult(
            request_id=request_id,
            model_id=options.model_id,
            device="cpu",
            width=rgb.shape[1],
            height=rgb.shape[0],
            detections=[],
            summary=Summary(),
            inference_ms=1.25,
            service_ms=2.5,
        )


def make_png() -> bytes:
    """生成与真实上传相同格式的最小 PNG。"""
    output = io.BytesIO()
    Image.new("RGB", (8, 6), color=(20, 30, 40)).save(output, format="PNG")
    return output.getvalue()


def test_unrecognized_model_class_is_not_counted_as_compliant() -> None:
    """未知类别沿用原始名称并独立统计，不被当成合规。"""
    assert classify_label("new-model-class") == ("new-model-class", "unknown")
    assert classify_label("with_mask") == ("已佩戴口罩", "compliant")


def make_client(tmp_path: Path) -> tuple[TestClient, FakeRunner]:
    """创建不加载真实模型的测试应用。"""
    runner = FakeRunner()
    settings = Settings(asset_dir=tmp_path, work_dir=tmp_path)
    app = create_app(settings=settings, runner=runner)
    return TestClient(app), runner


def test_health_and_ready_report_service_state(tmp_path: Path) -> None:
    """健康检查可用，预热后的 readiness 返回设备信息。"""
    client, _ = make_client(tmp_path)
    with client:
        health = client.get("/api/v1/health")
        ready = client.get("/api/v1/ready")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert ready.status_code == 200
    assert ready.json()["device"] == "cpu"


def test_models_do_not_expose_server_paths(tmp_path: Path) -> None:
    """模型清单保留白名单信息，响应中不出现本机路径。"""
    client, _ = make_client(tmp_path)
    with client:
        response = client.get("/api/v1/models")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 4
    assert all("/home/" not in str(item) for item in payload)
    assert payload[0]["active"] is True


def test_evaluation_returns_complete_historical_tables(tmp_path: Path) -> None:
    """完整返回四个模型和四个类别的历史指标，并标明数据性质。"""
    client, _ = make_client(tmp_path)
    with client:
        response = client.get("/api/v1/evaluation")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["rows"]) == 4
    assert len(payload["per_class"]) == 4
    assert "未在本次启动中重新测量" in payload["source"]


def test_image_detection_returns_structured_result_and_preserves_options(tmp_path: Path) -> None:
    """图片接口将 multipart 参数传给执行器并返回结构化结果。"""
    client, runner = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/v1/detections/image",
            files={"file": ("sample.png", make_png(), "image/png")},
            data={"model_id": "unified-pt", "confidence": "0.55", "iou": "0.35"},
        )

    assert response.status_code == 200
    assert response.json()["width"] == 8
    assert runner.calls[0][0].confidence == 0.55
    assert runner.calls[0][0].iou == 0.35
    assert response.headers["x-request-id"] == runner.calls[0][1]


def test_image_detection_rejects_non_image_content(tmp_path: Path) -> None:
    """图片扩展名不能绕过真实内容解码校验。"""
    client, runner = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/v1/detections/image",
            files={"file": ("sample.png", b"not-an-image", "image/png")},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_IMAGE"
    assert runner.calls == []


def test_image_detection_rejects_unknown_model(tmp_path: Path) -> None:
    """客户端只能选择登记过的模型 ID。"""
    client, _ = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/v1/detections/image",
            files={"file": ("sample.png", make_png(), "image/png")},
            data={"model_id": "../../secret"},
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODEL_NOT_FOUND"


def test_stream_detection_pairs_frame_id_with_result(tmp_path: Path) -> None:
    """实时协议返回客户端帧号，调用方可避免框绘制到错误画面。"""
    client, runner = make_client(tmp_path)
    with client, client.websocket_connect("/api/v1/streams/detect") as websocket:
        websocket.send_json(
            {"type": "configure", "model_id": "unified-pt", "confidence": 0.4, "iou": 0.45}
        )
        assert websocket.receive_json()["type"] == "configured"
        websocket.send_text('{"type":"frame","frame_id":7}')
        websocket.send_bytes(make_png())
        message = websocket.receive_json()

    assert message["type"] == "result"
    assert message["frame_id"] == 7
    assert runner.calls[0][0].model_id == "unified-pt"


def test_stream_detection_reports_invalid_frame_header(tmp_path: Path) -> None:
    """实时协议遇到坏帧头时返回可识别错误而不泄露异常。"""
    client, _ = make_client(tmp_path)
    with client, client.websocket_connect("/api/v1/streams/detect") as websocket:
        websocket.send_json(
            {"type": "configure", "model_id": "unified-pt", "confidence": 0.4, "iou": 0.45}
        )
        assert websocket.receive_json()["type"] == "configured"
        websocket.send_text('{"type":"frame","frame_id":-1}')
        message = websocket.receive_json()

    assert message["type"] == "error"
    assert message["error"]["code"] == "INVALID_FRAME_HEADER"



class FakeVideoManager:
    """替代视频后台，保留上传接口的真实写入和状态响应。"""

    def __init__(self, directory: Path) -> None:
        from backend.app.videos import VideoJob

        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.uploads = 0
        self.job = None
        self.VideoJob = VideoJob

    def ensure_capacity(self) -> None:
        """测试中始终有可用槽位。"""

    def submit(
        self,
        path: Path,
        format_name: Literal["mov", "avi"],
        options: DetectionOptions,
        request_id: str,
    ):
        """记录服务端生成的临时文件并创建任务状态。"""
        self.job = self.VideoJob("video-test", path, format_name, options, request_id)
        return self.job

    def get(self, job_id: str):
        """返回已登记任务。"""
        if job_id != "video-test" or self.job is None:
            from backend.app.errors import ApiError

            raise ApiError(404, "VIDEO_NOT_FOUND", "视频任务不存在或已过期，请重新上传。")
        return self.job

    async def cancel_job(self, job_id: str):
        """模拟可重复取消。"""
        job = self.get(job_id)
        job.cancel.set()
        job.status = "cancelled"
        return job

    async def close(self) -> None:
        """释放测试资源。"""


def test_video_upload_creates_queryable_job(tmp_path: Path) -> None:
    """视频接口返回 202、任务 ID，原始文件名不进入服务端任务路径。"""
    client, _ = make_client(tmp_path)
    with client:
        fake_manager = FakeVideoManager(tmp_path / "videos")
        client.app.state.videos = fake_manager
        response = client.post(
            "/api/v1/videos",
            files={"file": ("../../private.mp4", b"video-bytes", "video/mp4")},
            data={"model_id": "unified-pt"},
        )
        status = client.get("/api/v1/videos/video-test")
        cancelled = client.delete("/api/v1/videos/video-test")

    assert response.status_code == 202
    assert response.json()["id"] == "video-test"
    assert "private" not in str(fake_manager.job.path)
    assert fake_manager.job.format_name == "mov"
    assert status.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
