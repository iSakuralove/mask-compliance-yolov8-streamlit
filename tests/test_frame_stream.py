"""通过真实 HTTP/WebSocket 适配器验证实时帧协议，只替换模型执行边界。"""
from __future__ import annotations

import json
import threading
from contextlib import ExitStack
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.settings import Settings
from mask_detection import CLASS_NAMES


class ScriptedYOLO:
    def __init__(self):
        self.task = "detect"
        self.names = dict(CLASS_NAMES)
        self.model = torch.nn.Module()
        self.model.model = [SimpleNamespace(nc=3)]
        self.ckpt = {"version": "8.4.253", "train_args": {"imgsz": 640}}
        self.predictor = SimpleNamespace(
            device="cpu", model=SimpleNamespace(format="pt", names=self.names),
            imgsz=(640, 640), contract_input_shape=(1, 3, 640, 640),
        )
        self.block = False
        self.entered = threading.Event()
        self.proceed = threading.Event()

    def to(self, _device):
        return self

    def predict(self, source, **_kwargs):
        if self.block:
            self.entered.set()
            if not self.proceed.wait(timeout=5):
                raise RuntimeError("测试未释放模型执行。")
        return [SimpleNamespace(
            names=self.names, orig_shape=source.shape[:2],
            boxes=SimpleNamespace(
                xyxy=torch.tensor([[12.0, 10.0, 48.0, 44.0]]),
                conf=torch.tensor([0.9]), cls=torch.tensor([0.0]),
            ), speed={"preprocess": 1.0, "inference": 2.0, "postprocess": 1.0},
        )]


@pytest.fixture
def stream_client(monkeypatch):
    model = ScriptedYOLO()
    monkeypatch.setattr("mask_detection.model_manager._create_yolo_model", lambda _path: model)
    with TestClient(create_app(Settings(device="cpu"))) as client:
        yield client, model
        model.proceed.set()


def jpeg_image() -> bytes:
    ok, encoded = cv2.imencode(".jpg", np.full((64, 64, 3), 180, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def packet(frame_id: int, image: bytes | None = None, **parameters) -> bytes:
    if image is None:
        image = jpeg_image()
    header = json.dumps({"type": "frame", "frame_id": frame_id, "conf": 0.4, "iou": 0.45, **parameters}).encode()
    return len(header).to_bytes(4, "big") + header + image


def test_binary_frame_returns_only_detection_data_and_http_keeps_png(stream_client):
    client, _ = stream_client
    with client.websocket_connect("/api/v1/stream") as socket:
        ready = socket.receive_json()
        assert ready["frame_protocol"] == "binary-v1"
        socket.send_bytes(packet(7))
        message = socket.receive_json()
        assert message["type"] == "result"
        assert message["frame_id"] == 7
        result = message["result"]
        assert result["summary"] == {"total": 1, "with_mask": 1, "without_mask": 0, "mask_weared_incorrect": 0}
        assert result["image_width"] == result["image_height"] == 64
        assert result["detections"][0]["bbox"] == [12.0, 10.0, 48.0, 44.0]
        assert "annotation" not in result and "original" not in result
        assert result["processing_ms"]["render"] == result["processing_ms"]["encode"] == 0
        assert len(json.dumps(message).encode()) < 4096
    response = client.post("/api/v1/predict/file", files={"file": ("frame.jpg", jpeg_image(), "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["annotation"]["data_url"].startswith("data:image/png;base64,")
    assert response.json()["original"]["mime_type"] == "image/png"


@pytest.mark.parametrize("payload", [
    b"", b"\x00\x00\x00", (1025).to_bytes(4, "big") + b"{}",
    (12).to_bytes(4, "big") + b"{}", (2).to_bytes(4, "big") + b"[]" + b"jpeg",
    (1).to_bytes(4, "big") + b"\xff" + b"jpeg",
    packet(-1), packet(0, conf=1.1), packet(0, conf=True), packet(0, image=b"not-an-image"),
])
def test_bad_binary_frame_is_rejected_and_connection_recovers(stream_client, payload):
    client, _ = stream_client
    with client.websocket_connect("/api/v1/stream") as socket:
        socket.receive_json()
        socket.send_bytes(payload)
        assert socket.receive_json()["type"] == "error"
        socket.send_bytes(packet(1))
        message = socket.receive_json()
        assert message["type"] == "result" and message["frame_id"] == 1


def test_text_and_duplicate_frames_are_rejected(stream_client):
    client, _ = stream_client
    with client.websocket_connect("/api/v1/stream") as socket:
        socket.receive_json()
        socket.send_json({"type": "frame", "frame_id": 0})
        assert socket.receive_json()["error"]["code"] == "invalid_request"
        socket.send_bytes(packet(3))
        assert socket.receive_json()["type"] == "result"
        socket.send_bytes(packet(3))
        assert socket.receive_json()["error"]["code"] == "stale_frame"
        socket.send_bytes(packet(4))
        assert socket.receive_json()["frame_id"] == 4


def test_metadata_must_use_utf8(stream_client):
    client, _ = stream_client
    header = '{"type":"frame","frame_id":0,"conf":0.4,"iou":0.45}'.encode("utf-16")
    with client.websocket_connect("/api/v1/stream") as socket:
        socket.receive_json()
        socket.send_bytes(len(header).to_bytes(4, "big") + header + jpeg_image())
        assert socket.receive_json()["error"]["code"] == "invalid_request"


def test_slow_stream_keeps_only_latest_pending_frame(stream_client):
    client, model = stream_client
    with client.websocket_connect("/api/v1/stream") as socket:
        socket.receive_json()
        model.block = True
        socket.send_bytes(packet(0))
        assert model.entered.wait(timeout=2)
        socket.send_bytes(packet(1))
        socket.send_bytes(packet(2))
        # 错误响应构成接收屏障，确认第二、第三帧已进入接收流程。
        socket.send_bytes(b"invalid")
        assert socket.receive_json()["type"] == "error"
        model.proceed.set()
        assert socket.receive_json()["frame_id"] == 0
        latest = socket.receive_json()
        assert latest["type"] == "result" and latest["frame_id"] == 2
        assert latest["dropped_frames"] == 1
    assert client.app.state.gateway.websocket_count == 0


def test_forbidden_origin_does_not_reserve_stream_slot(stream_client):
    client, _ = stream_client
    from fastapi import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/v1/stream", headers={"origin": "https://untrusted.invalid"}):
            pass
    assert client.app.state.gateway.websocket_count == 0


def test_all_streams_make_progress_when_admission_is_full(stream_client):
    client, model = stream_client
    with ExitStack() as stack:
        sockets = [stack.enter_context(client.websocket_connect("/api/v1/stream")) for _ in range(4)]
        for socket in sockets:
            assert socket.receive_json()["type"] == "ready"
        model.block = True
        sockets[0].send_bytes(packet(10))
        assert model.entered.wait(timeout=2)
        for index, socket in enumerate(sockets[1:], 11):
            socket.send_bytes(packet(index))
        sockets[-1].send_bytes(b"invalid")
        assert sockets[-1].receive_json()["type"] == "error"
        model.proceed.set()
        for index, socket in enumerate(sockets, 10):
            message = socket.receive_json()
            assert message["type"] == "result" and message["frame_id"] == index
    assert client.app.state.gateway.websocket_count == 0
    assert client.app.state.gateway.pending == 0


@pytest.mark.parametrize("image", [
    b"x" * (5 * 1024 * 1024 + 1),
    cv2.imencode(".png", np.zeros((1000, 2001, 3), dtype=np.uint8))[1].tobytes(),
])
def test_frame_byte_and_pixel_limits_are_enforced(stream_client, image):
    client, _ = stream_client
    with client.websocket_connect("/api/v1/stream") as socket:
        socket.receive_json()
        socket.send_bytes(packet(0, image=image))
        message = socket.receive_json()
        assert message["type"] == "error"
        assert message["error"]["code"] in {"image_too_large", "invalid_image_or_parameters"}
        socket.send_bytes(packet(1))
        assert socket.receive_json()["type"] == "result"
