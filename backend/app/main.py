"""FastAPI 入口；HTTP/WebSocket 只编排请求，推理由后台执行器完成。"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Form,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.middleware.body_limit import RequestBodyLimitMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from .catalog import EVALUATION_ASSETS, EXAMPLES, MODELS
from .config import Settings
from .errors import ApiError
from .inference import InferenceRunner, decode_image
from .schemas import DetectionOptions, FrameHeader, StreamOptions
from .videos import VideoManager

LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1")


def get_request_id(request: Request) -> str:
    """返回请求级关联 ID；不接受客户端自定义值，避免日志污染。"""
    request_id = getattr(request.state, "request_id", None)
    if request_id is None:
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
    return request_id


def get_runner(request: Request) -> InferenceRunner:
    """从应用状态读取唯一推理执行器。"""
    return request.app.state.runner


def get_settings(request: Request) -> Settings:
    """从应用状态读取统一容量和资源配置。"""
    return request.app.state.settings


def build_options(model_id: str, confidence: float, iou: float) -> DetectionOptions:
    """把 multipart 字段转成带范围校验的检测参数。"""
    try:
        if model_id not in MODELS:
            raise ApiError(404, "MODEL_NOT_FOUND", "模型不存在，请从列表中选择。")
        return DetectionOptions(model_id=model_id, confidence=confidence, iou=iou)
    except ValidationError as error:
        raise ApiError(422, "INVALID_OPTIONS", "检测参数无效，请检查模型和阈值范围。") from error


class UploadLimitsMiddleware:
    """解析表单前预留容量；原生 ASGI 限制器负责接收字节与中断清理。"""

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings
        self.images = 0
        self.image_app = RequestBodyLimitMiddleware(
            app, settings.max_image_bytes + settings.max_upload_overhead_bytes,
        )
        self.video_app = RequestBodyLimitMiddleware(
            app, settings.max_video_bytes + settings.max_upload_overhead_bytes,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """仅限制两个上传入口，响应、异常或断开时归还预留容量。"""
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in {
            "/api/v1/detections/image", "/api/v1/videos",
        }:
            await self.app(scope, receive, send)
            return
        is_video = scope["path"] == "/api/v1/videos"
        limit = self.settings.max_video_bytes if is_video else self.settings.max_image_bytes
        try:
            try:
                length = int(Headers(scope=scope).get("content-length", "0"))
            except ValueError as error:
                raise ApiError(400, "INVALID_REQUEST", "请求长度无效。") from error
            if length < 0:
                raise ApiError(400, "INVALID_REQUEST", "请求长度无效。")
            if length > limit + self.settings.max_upload_overhead_bytes:
                raise ApiError(413, "FILE_TOO_LARGE", "上传请求超过容量上限。")
            if is_video:
                manager: VideoManager = scope["app"].state.videos
                manager.ensure_capacity()
                manager.uploads += 1
            else:
                if self.images >= self.settings.max_pending_inferences:
                    raise ApiError(429, "INFERENCE_BUSY", "图片请求已满，请稍后重试。")
                self.images += 1
        except ApiError as error:
            request_id = get_request_id(Request(scope))
            await JSONResponse(
                error.payload(request_id), status_code=error.status,
                headers={"X-Request-ID": request_id},
            )(scope, receive, send)
            return
        try:
            await (self.video_app if is_video else self.image_app)(scope, receive, send)
        finally:
            if is_video:
                manager.uploads -= 1
            else:
                self.images -= 1


@router.get("/health")
async def health() -> dict[str, str]:
    """返回进程存活状态，不触发模型加载。"""
    return {"status": "ok", "service": "mask-detection-api"}


@router.get("/ready")
async def ready(request: Request) -> dict[str, str | bool]:
    """返回默认模型是否预热；未就绪状态供反向代理摘流。"""
    runner = get_runner(request)
    if not runner.ready:
        raise ApiError(503, "SERVICE_NOT_READY", "推理模型尚未就绪，请稍后重试。")
    return {"status": "ready", "ready": True, "device": runner.engine.device}


@router.get("/models")
async def models(request: Request) -> list[dict[str, str | bool]]:
    """列出模型白名单和文件状态，不暴露服务端磁盘路径。"""
    settings = get_settings(request)
    runner = get_runner(request)
    return [
        {
            "id": model_id,
            "name": metadata["name"],
            "format": metadata["format"],
            "description": metadata["description"],
            "available": (settings.asset_dir / "model" / metadata["filename"]).is_file(),
            "active": runner.engine.active_id == model_id,
            "device": runner.engine.device if runner.engine.active_id == model_id else "未加载",
        }
        for model_id, metadata in MODELS.items()
    ]


@router.get("/examples")
async def examples() -> list[dict[str, str]]:
    """列出内置示例图的稳定 ID。"""
    return [
        {"id": example_id, "name": name, "image_url": f"/api/v1/examples/{example_id}/image"}
        for example_id, (name, _) in EXAMPLES.items()
    ]


@router.get("/examples/{example_id}/image")
async def example_image(example_id: str, request: Request) -> FileResponse:
    """返回白名单示例图片；未知 ID 不触碰文件系统。"""
    if example_id not in EXAMPLES:
        raise ApiError(404, "EXAMPLE_NOT_FOUND", "示例图片不存在。")
    settings = get_settings(request)
    path = settings.asset_dir / "test_images" / EXAMPLES[example_id][1]
    if not path.is_file():
        raise ApiError(404, "EXAMPLE_NOT_FOUND", "示例图片暂不可用。")
    media_type = "image/png" if path.suffix == ".png" else "image/jpeg"
    return FileResponse(path, media_type=media_type)


@router.get("/evaluation")
async def evaluation(request: Request) -> dict:
    """返回历史评测表和白名单图片引用；不把历史数值伪装为本次实测。"""
    settings = get_settings(request)
    rows = [
        {
            "model": "自训高精度 YOLOv8s (.pt)",
            "engine": "PyTorch",
            "kaggle_map50": "86.82%",
            "naj_map50": "100.0%",
            "inference_ms": "4.8 ms",
        },
        {
            "model": "自训部署 YOLOv8s (.onnx)",
            "engine": "ONNX Runtime CUDA",
            "kaggle_map50": "86.45%",
            "naj_map50": "100.0%",
            "inference_ms": "7.6 ms",
        },
        {
            "model": "开源 YOLOv8s 基线",
            "engine": "PyTorch",
            "kaggle_map50": "6.24%",
            "naj_map50": "0.07%",
            "inference_ms": "4.7 ms",
        },
        {
            "model": "原仓库 YOLOv8n 基线",
            "engine": "PyTorch",
            "kaggle_map50": "IoU≥0.5 综合 F1 = 3.34%",
            "naj_map50": "IoU≥0.5 综合 F1 = 18.09%",
            "inference_ms": "4.2 ms",
        },
    ]
    per_class = [
        {"category": "已佩戴口罩", "boxes": 591, "precision": "91.76%", "recall": "95.09%", "map50": "96.77%", "map50_95": "68.78%"},
        {"category": "未佩戴口罩", "boxes": 208, "precision": "88.30%", "recall": "78.37%", "map50": "86.33%", "map50_95": "55.46%"},
        {"category": "佩戴不规范", "boxes": 26, "precision": "74.52%", "recall": "76.92%", "map50": "77.36%", "map50_95": "52.97%"},
        {"category": "全类别宏平均", "boxes": 825, "precision": "84.86%", "recall": "83.46%", "map50": "86.82%", "map50_95": "59.07%"},
    ]
    assets = []
    for asset_id, (name, filename) in EVALUATION_ASSETS.items():
        path = settings.asset_dir / "assets" / "metrics" / filename
        if path.is_file():
            assets.append({"id": asset_id, "name": name, "url": f"/api/v1/evaluation/assets/{asset_id}"})
    return {"source": "仓库历史评测记录（RTX 3060），未在本次启动中重新测量", "rows": rows, "per_class": per_class, "assets": assets}


@router.get("/evaluation/assets/{asset_id}")
async def evaluation_asset(asset_id: str, request: Request) -> FileResponse:
    """返回白名单评测图；只允许仓库内登记的资产。"""
    if asset_id not in EVALUATION_ASSETS:
        raise ApiError(404, "EVALUATION_ASSET_NOT_FOUND", "评测资源不存在。")
    settings = get_settings(request)
    path = settings.asset_dir / "assets" / "metrics" / EVALUATION_ASSETS[asset_id][1]
    if not path.is_file():
        raise ApiError(404, "EVALUATION_ASSET_NOT_FOUND", "评测资源暂不可用。")
    media_type = "image/svg+xml" if path.suffix == ".svg" else "image/png" if path.suffix == ".png" else "image/jpeg"
    return FileResponse(path, media_type=media_type)


@router.post("/detections/image")
async def detect_image(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form("unified-pt"),
    confidence: float = Form(0.4),
    iou: float = Form(0.45),
) -> dict:
    """解码一张图片并返回检测 JSON；图片只在请求内存中处理。"""
    settings = get_settings(request)
    runner = get_runner(request)
    options = build_options(model_id, confidence, iou)
    try:
        content = await file.read(settings.max_image_bytes + 1)
        rgb = await asyncio.to_thread(decode_image, content, settings)
        result = await runner.predict(rgb, options, get_request_id(request))
        return result.model_dump()
    finally:
        await file.close()


@router.api_route("/videos", methods=["POST"], status_code=202)
async def create_video(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form("unified-pt"),
    confidence: float = Form(0.4),
    iou: float = Form(0.45),
) -> dict:
    """分块写入受限视频上传；原始文件名不会成为服务端路径。"""
    manager: VideoManager = request.app.state.videos
    path = manager.directory / f"{uuid.uuid4().hex}.upload"
    submitted = False
    try:
        options = build_options(model_id, confidence, iou)
        extension = Path(file.filename or "").suffix.lower()
        formats = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".avi": "avi"}
        if extension not in formats:
            raise ApiError(415, "UNSUPPORTED_VIDEO", "请选择 MP4、MOV、AVI 或 M4V 视频。")
        size = 0
        with path.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > get_settings(request).max_video_bytes:
                    raise ApiError(413, "FILE_TOO_LARGE", "视频超过 100 MiB 容量上限。")
                await asyncio.to_thread(target.write, chunk)
        if size == 0:
            raise ApiError(422, "EMPTY_FILE", "视频文件为空。")
        job = manager.submit(path, formats[extension], options, get_request_id(request))
        submitted = True
        return job.public()
    finally:
        await file.close()
        if not submitted:
            path.unlink(missing_ok=True)


@router.get("/videos/{job_id}")
async def video_status(job_id: str, request: Request) -> dict:
    """同时返回对应帧的状态、预览和检测，避免轮询过程中框画面错位。"""
    return request.app.state.videos.get(job_id).public()


@router.get("/videos/{job_id}/preview")
async def video_preview(job_id: str, request: Request) -> Response:
    """返回最新原始预览；客户端叠框应使用状态中的原子快照。"""
    job = request.app.state.videos.get(job_id)
    if not job.preview:
        return Response(status_code=204)
    return Response(content=job.preview, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/videos/{job_id}")
async def cancel_video(job_id: str, request: Request) -> dict:
    """幂等请求取消；终态通过状态查询确认。"""
    return (await request.app.state.videos.cancel_job(job_id)).public()


async def stream_error(websocket: WebSocket, error: ApiError, request_id: str) -> None:
    """通过 WebSocket 返回统一错误，不泄露内部异常路径。"""
    await websocket.send_json({"type": "error", **error.payload(request_id)})


async def receive_stream_message(websocket: WebSocket, timeout: float, binary: bool = False):
    """限制空闲连接时长并检查消息类型，错误时终止协议防止帧头错位。"""
    message = await asyncio.wait_for(websocket.receive(), timeout)
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    value = message.get("bytes" if binary else "text")
    if value is None:
        raise ApiError(422, "INVALID_STREAM_MESSAGE", "实时流消息顺序或类型错误。")
    if not binary and len(value) > 2048:
        raise ApiError(413, "STREAM_MESSAGE_TOO_LARGE", "实时流配置或帧头过大。")
    return value


@router.websocket("/streams/detect")
async def detect_stream(websocket: WebSocket) -> None:
    """确认配置后，按帧头与 JPEG 二进制顺序返回绑定帧号的结果。"""
    await websocket.accept()
    request_id = uuid.uuid4().hex
    app = websocket.app
    settings: Settings = app.state.settings
    runner: InferenceRunner = app.state.runner
    async with app.state.stream_lock:
        if app.state.active_streams >= settings.max_streams:
            await websocket.close(code=1013, reason="stream capacity reached")
            return
        app.state.active_streams += 1
    try:
        stage = "config"
        configure = StreamOptions.model_validate_json(
            await receive_stream_message(websocket, settings.stream_timeout_seconds)
        )
        options = build_options(configure.model_id, configure.confidence, configure.iou)
        await websocket.send_json({"type": "configured", "request_id": request_id})
        stage = "frame"
        last_frame_id = -1
        while True:
            header = FrameHeader.model_validate_json(
                await receive_stream_message(websocket, settings.stream_timeout_seconds)
            )
            if header.frame_id <= last_frame_id:
                raise ApiError(422, "INVALID_FRAME_HEADER", "实时帧号必须严格递增。")
            last_frame_id = header.frame_id
            frame = await receive_stream_message(websocket, settings.stream_timeout_seconds, True)
            rgb = await asyncio.to_thread(decode_image, frame, settings)
            result = await runner.predict(rgb, options, request_id)
            await websocket.send_json({"type": "result", "frame_id": header.frame_id, **result.model_dump()})
    except WebSocketDisconnect:
        return
    except (ApiError, ValidationError, TimeoutError) as error:
        if isinstance(error, ValidationError):
            error = ApiError(
                422,
                "INVALID_STREAM_CONFIG" if stage == "config" else "INVALID_FRAME_HEADER",
                "实时流配置或帧头无效。",
            )
        elif isinstance(error, TimeoutError):
            error = ApiError(408, "STREAM_TIMEOUT", "实时流等待超时，请重新开始。")
        await stream_error(websocket, error, request_id)
    finally:
        async with app.state.stream_lock:
            app.state.active_streams -= 1
        if websocket.client_state.name != "DISCONNECTED":
            await websocket.close()


def create_app(settings: Settings | None = None, runner: InferenceRunner | None = None) -> FastAPI:
    """创建 API 应用；测试可以注入假的执行器而不加载真实权重。"""
    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = app_settings
        app_settings.work_dir.mkdir(parents=True, exist_ok=True)
        await app.state.runner.start()
        app.state.videos = VideoManager(app_settings, app.state.runner)
        await app.state.videos.start()
        try:
            yield
        finally:
            await app.state.videos.close()
            await app.state.runner.close()

    app = FastAPI(title="口罩合规检测 API", version="1.0.0", lifespan=lifespan)
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    # 上传准入先于请求解析；CORS 包在外层，提前拒绝也保留跨域响应头。
    app.add_middleware(UploadLimitsMiddleware, settings=app_settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, error: HTTPException) -> Response:
        """原生请求体限制沿用统一 413 契约，其他 HTTP 错误交给框架。"""
        if error.status_code == 413:
            api_error = ApiError(413, "FILE_TOO_LARGE", "上传请求超过容量上限。")
            return JSONResponse(status_code=413, content=api_error.payload(get_request_id(request)))
        return await http_exception_handler(request, error)

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, error: ApiError) -> JSONResponse:
        return JSONResponse(status_code=error.status, content=error.payload(get_request_id(request)))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, error: RequestValidationError) -> JSONResponse:
        del error
        api_error = ApiError(422, "INVALID_REQUEST", "请求参数无效，请检查输入内容。")
        return JSONResponse(status_code=422, content=api_error.payload(get_request_id(request)))

    app.include_router(router)
    app.state.settings = app_settings
    app.state.runner = runner or InferenceRunner(app_settings)
    app.state.stream_lock = asyncio.Lock()
    app.state.active_streams = 0
    return app


app = create_app()
