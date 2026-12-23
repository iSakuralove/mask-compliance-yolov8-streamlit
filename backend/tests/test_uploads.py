"""验证上传在 multipart 解析前受限，使用真实 ASGI 接收和临时文件。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from starlette import formparsers

from backend.app.config import Settings
from backend.app.main import create_app
from backend.tests.test_api import FakeRunner, make_png


def multipart(content: bytes, filename: str = "sample.png") -> bytes:
    """生成只有一个文件的真实 multipart 请求体。"""
    return (
        b"--test-boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\""
        + filename.encode()
        + b"\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        + content
        + b"\r\n--test-boundary--\r\n"
    )


async def post_chunks(app, path: str, body: bytes, content_length: str | None = None,
                      entered: asyncio.Event | None = None,
                      release: asyncio.Event | None = None) -> tuple[int, dict, int]:
    """分块调用真实应用，记录收到的字节；事件可暂停首个上传。"""
    consumed = 0
    messages = []
    response_sent = asyncio.Event()
    headers = [(b"content-type", b"multipart/form-data; boundary=test-boundary")]
    if content_length is not None:
        headers.append((b"content-length", content_length.encode()))

    async def receive():
        nonlocal consumed
        if consumed < len(body):
            if entered is not None:
                entered.set()
            if release is not None:
                await release.wait()
            chunk = body[consumed:consumed + 1024]
            consumed += len(chunk)
            return {"type": "http.request", "body": chunk, "more_body": consumed < len(body)}
        await response_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            response_sent.set()

    await app({
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
        "raw_path": path.encode(), "root_path": "", "query_string": b"", "headers": headers,
        "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 8000),
    }, receive, send)
    status = next(message["status"] for message in messages if message["type"] == "http.response.start")
    payload = b"".join(message.get("body", b"") for message in messages
                       if message["type"] == "http.response.body")
    return status, json.loads(payload), consumed


def test_declared_oversized_upload_is_rejected_before_spooling(tmp_path: Path) -> None:
    """Content-Length 超限时不能先创建 multipart 临时文件。"""
    app = create_app(Settings(work_dir=tmp_path, max_image_bytes=256), FakeRunner())
    with TestClient(app) as client, patch.object(
        formparsers, "SpooledTemporaryFile", wraps=formparsers.SpooledTemporaryFile,
    ) as spool:
        response = client.post("/api/v1/detections/image", files={
            "file": ("large.png", b"x" * (70 * 1024), "image/png"),
        }, headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert response.headers["x-request-id"] == response.json()["request_id"]
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    spool.assert_not_called()


@pytest.mark.parametrize("content_length", [None, "1"])
def test_streamed_upload_limit_stops_receiving_and_closes_files(
    tmp_path: Path, content_length: str | None,
) -> None:
    """缺少或低报 Content-Length 都不能绕过接收字节上限。"""
    async def run() -> None:
        settings = Settings(work_dir=tmp_path, max_image_bytes=256)
        app = create_app(settings, FakeRunner())
        body = multipart(b"x" * (70 * 1024))
        files = []
        original = formparsers.SpooledTemporaryFile

        def track(*args, **kwargs):
            file = original(*args, **kwargs)
            files.append(file)
            return file

        async with app.router.lifespan_context(app):
            with patch.object(formparsers, "SpooledTemporaryFile", track):
                status, payload, consumed = await post_chunks(
                    app, "/api/v1/detections/image", body, content_length,
                )
        assert status == 413
        assert payload["error"]["code"] == "FILE_TOO_LARGE"
        assert consumed <= settings.max_image_bytes + 64 * 1024 + 1024
        assert consumed < len(body)
        assert files and all(file.closed for file in files)

    asyncio.run(run())


def test_video_capacity_is_reserved_before_receiving_upload(tmp_path: Path) -> None:
    """首个上传接收中就占用容量，第二个请求应在读文件前返回 429。"""
    async def run() -> None:
        app = create_app(Settings(work_dir=tmp_path, max_jobs=1), FakeRunner())
        entered, release = asyncio.Event(), asyncio.Event()
        async with app.router.lifespan_context(app):
            first = asyncio.create_task(post_chunks(
                app, "/api/v1/videos", multipart(b"video", "sample.mp4"),
                entered=entered, release=release,
            ))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                assert app.state.videos.uploads == 1
                status, payload, consumed = await post_chunks(
                    app, "/api/v1/videos", multipart(b"second", "sample.mp4"),
                )
                assert status == 429
                assert payload["error"]["code"] == "VIDEO_BUSY"
                assert consumed == 0
            finally:
                release.set()
                await first
            assert app.state.videos.uploads == 0

    asyncio.run(run())


def test_image_at_file_limit_still_accepts_multipart_overhead(tmp_path: Path) -> None:
    """文件恰好达到大小上限时，表单边界和参数不应导致误拒绝。"""
    image = make_png()
    app = create_app(Settings(work_dir=tmp_path, max_image_bytes=len(image)), FakeRunner())
    with TestClient(app) as client:
        response = client.post("/api/v1/detections/image", files={
            "file": ("sample.png", image, "image/png"),
        })
    assert response.status_code == 200


def test_image_capacity_is_reserved_before_receiving_upload(tmp_path: Path) -> None:
    """图片接收期间也占用容量，结束后下一张图片可以处理。"""
    async def run() -> None:
        app = create_app(Settings(work_dir=tmp_path, max_pending_inferences=1), FakeRunner())
        entered, release = asyncio.Event(), asyncio.Event()
        body = multipart(make_png())
        async with app.router.lifespan_context(app):
            first = asyncio.create_task(post_chunks(
                app, "/api/v1/detections/image", body, entered=entered, release=release,
            ))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                status, payload, consumed = await post_chunks(app, "/api/v1/detections/image", body)
                assert status == 429
                assert payload["error"]["code"] == "INFERENCE_BUSY"
                assert consumed == 0
            finally:
                release.set()
                await first
            status, _, _ = await post_chunks(app, "/api/v1/detections/image", body)
            assert status == 200

    asyncio.run(run())


def test_image_capacity_is_released_after_oversized_stream(tmp_path: Path) -> None:
    """解析期间超限失败会归还容量，不会让后续请求持续繁忙。"""
    async def run() -> None:
        app = create_app(Settings(work_dir=tmp_path, max_pending_inferences=1, max_image_bytes=256), FakeRunner())
        async with app.router.lifespan_context(app):
            status, _, _ = await post_chunks(app, "/api/v1/detections/image", multipart(b"x" * (70 * 1024)))
            assert status == 413
            status, _, _ = await post_chunks(app, "/api/v1/detections/image", multipart(make_png()))
            assert status == 200

    asyncio.run(run())
