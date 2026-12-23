"""单消息二进制帧协议，每路最多一帧处理中、一个最新待处理帧。"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass

import anyio
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.websockets import WebSocketState

from mask_detection.errors import MaskDetectionError

from .errors import APIError, core_error, error_body
from .runtime import InferenceGateway
from .schemas import FrameMessage, FramePredictionDTO
from .settings import Settings

FRAME_PROTOCOL = "binary-v1"
MAX_HEADER_BYTES = 1024


@dataclass(frozen=True)
class QueuedFrame:
    message: FrameMessage
    image: bytes
    request_id: str


def decode_frame(payload: bytes, max_frame_bytes: int) -> tuple[FrameMessage, bytes]:
    """前四字节为大端 JSON 头长度，随后是 UTF-8 元数据和 JPG/PNG 原始字节。"""
    if len(payload) > max_frame_bytes + MAX_HEADER_BYTES + 4:
        raise APIError("image_too_large", "视频帧超过字节数上限。", 413)
    if len(payload) < 4:
        raise APIError("invalid_request", "二进制帧缺少长度头。")
    header_size = int.from_bytes(payload[:4], "big")
    if not 0 < header_size <= MAX_HEADER_BYTES or 4 + header_size > len(payload):
        raise APIError("invalid_request", "二进制帧元数据长度无效。")
    message = FrameMessage.model_validate(json.loads(payload[4:4 + header_size].decode("utf-8")))
    image = payload[4 + header_size:]
    if not image:
        raise APIError("empty_image", "视频帧图像为空。")
    if len(image) > max_frame_bytes:
        raise APIError("image_too_large", "视频帧超过字节数上限。", 413)
    return message, image


async def serve_frames(websocket: WebSocket, gateway: InferenceGateway, settings: Settings) -> None:
    origin = websocket.headers.get("origin")
    if origin and origin not in settings.allowed_origins:
        await websocket.close(code=1008, reason="Origin is not allowed")
        return
    if gateway.websocket_count >= settings.max_websockets:
        await websocket.close(code=1013, reason="Too many active streams")
        return
    gateway.websocket_count += 1
    last_frame = -1
    dropped_frames = 0
    sender, receiver = anyio.create_memory_object_stream[QueuedFrame](1)
    try:
        await websocket.accept()
        await websocket.send_json({
            "type": "ready", "frame_protocol": FRAME_PROTOCOL,
            "model": gateway.info.to_dict(), "max_frame_bytes": settings.max_frame_bytes,
            "max_frame_header_bytes": MAX_HEADER_BYTES,
        })
        async with sender, receiver, anyio.create_task_group() as group:
            async def send(message: dict) -> None:
                if websocket.client_state != WebSocketState.CONNECTED:
                    return
                await websocket.send_json(message)

            async def receive_frames() -> None:
                nonlocal last_frame, dropped_frames
                try:
                    while True:
                        payload = await websocket.receive()
                        if payload["type"] == "websocket.disconnect":
                            return
                        request_id = uuid.uuid4().hex
                        frame_id = None
                        try:
                            data = payload.get("bytes")
                            if data is None:
                                raise APIError("invalid_request", "请使用 binary-v1 二进制帧协议。")
                            message, image = decode_frame(data, settings.max_frame_bytes)
                            frame_id = message.frame_id
                            if frame_id <= last_frame:
                                raise APIError("stale_frame", "帧编号必须严格递增，请重新启动检测。")
                            last_frame = frame_id
                            queued = QueuedFrame(message, image, request_id)
                            try:
                                sender.send_nowait(queued)
                            except anyio.WouldBlock:
                                # 接收任务和处理任务运行在同一事件循环，此处不让出控制权。
                                receiver.receive_nowait()
                                dropped_frames += 1
                                sender.send_nowait(queued)
                        except (ValidationError, ValueError):
                            await send({"type": "error", "frame_id": frame_id, **error_body(
                                "invalid_request", "帧元数据无效，请检查 UTF-8 JSON、递增编号及 0–1 阈值。", request_id,
                            )})
                        except APIError as exc:
                            await send({"type": "error", "frame_id": frame_id, **error_body(exc.code, exc.message, request_id)})
                except WebSocketDisconnect:
                    pass
                finally:
                    group.cancel_scope.cancel()

            async def process_frames() -> None:
                try:
                    async for queued in receiver:
                        message = queued.message
                        try:
                            result = await gateway.predict(
                                queued.image, message.conf, message.iou, queued.request_id,
                                include_original=False, frame=True,
                            )
                            await send({
                                "type": "result", "frame_id": message.frame_id, "dropped_frames": dropped_frames,
                                "result": FramePredictionDTO.model_validate(result).model_dump(),
                            })
                        except APIError as exc:
                            await send({"type": "error", "frame_id": message.frame_id,
                                        **error_body(exc.code, exc.message, queued.request_id)})
                        except MaskDetectionError as exc:
                            code, _ = core_error(exc)
                            await send({"type": "error", "frame_id": message.frame_id,
                                        **error_body(code, str(exc), queued.request_id)})
                except WebSocketDisconnect:
                    group.cancel_scope.cancel()

            group.start_soon(receive_frames)
            group.start_soon(process_frames)
    except WebSocketDisconnect:
        pass
    finally:
        gateway.websocket_count -= 1
