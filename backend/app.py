"""Local FastAPI service. Run from the repository root: uvicorn backend.app:app."""
from __future__ import annotations

import base64
import binascii
import functools
import logging
import mimetypes
import uuid
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .runtime import InferenceGateway, configure_threads
from mask_detection import ModelCatalog, ModelManager
from mask_detection.errors import (
    FontError, ImageCodecError, ImageValidationError, MaskDetectionError,
    ModelContractError, ModelLoadError, ParameterValidationError,
)

from .errors import APIError, error_body
from .evaluation import EvaluationRepository
from .schemas import BrowserInferenceTelemetry, FrameMessage, ModelSelection, PredictParameters, PredictionDTO
from .settings import LEGACY_APP, Settings

LOGGER = logging.getLogger(__name__)
SAMPLES = (
    ("demo_crowd_mixed", "demo_crowd_mixed.png", "多人街拍混合场景"),
    ("demo_incorrect_wear", "demo_incorrect_wear.png", "佩戴不规范场景"),
    ("demo_mask_man", "demo_mask_man.jpg", "已佩戴 · 男生"),
    ("demo_mask_woman", "demo_mask_woman.jpg", "已佩戴 · 女生"),
    ("demo_nomask_man", "demo_nomask_man.jpg", "未佩戴 · 男生"),
    ("demo_nomask_woman", "demo_nomask_woman.jpg", "未佩戴 · 女生"),
)


def core_error(exc: MaskDetectionError) -> tuple[str, int]:
    if isinstance(exc, (ModelContractError, ModelLoadError, FontError)):
        return "model_unavailable", 503
    if isinstance(exc, (ImageCodecError, ImageValidationError, ParameterValidationError)):
        return "invalid_image_or_parameters", 422
    return "inference_failed", 500


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        configure_threads(settings)
        catalog = ModelCatalog.load()
        profile = catalog.get(settings.model_id)
        manager = ModelManager(profile=profile, device=settings.device)
        # Failed contract / loading / font initialization aborts startup explicitly.
        await anyio.to_thread.run_sync(manager.load)
        application.state.gateway = InferenceGateway(manager, settings, catalog)
        application.state.evaluation = await anyio.to_thread.run_sync(EvaluationRepository, settings.data_dir)
        LOGGER.info("Model ready: format=%s device=%s sha256=%s", manager.info.model_format, manager.info.device, manager.info.sha256)
        yield

    application = FastAPI(
        title="口罩合规检测 API", version="0.2.0", lifespan=lifespan,
        description="本地模型目录、图片推理和实时媒体 HTTP / WebSocket 适配器。",
    )
    application.add_middleware(
        CORSMiddleware, allow_origins=list(settings.allowed_origins), allow_credentials=False,
        allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def request_identity(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @application.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        return JSONResponse(error_body(exc.code, exc.message, request.state.request_id), status_code=exc.status_code)

    @application.exception_handler(MaskDetectionError)
    async def core_error_handler(request: Request, exc: MaskDetectionError):
        code, status = core_error(exc)
        LOGGER.error("%s: %s", request.state.request_id, exc)
        return JSONResponse(error_body(code, str(exc), request.state.request_id), status_code=status)

    @application.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        details = [{"location": list(item["loc"]), "message": item["msg"], "type": item["type"]} for item in exc.errors()]
        return JSONResponse(
            error_body("invalid_request", "请求参数无效，请检查图片、置信度和 IoU（0–1）。", request.state.request_id, details),
            status_code=422,
        )

    def sample_path(sample_id: str):
        for key, filename, _ in SAMPLES:
            if key == sample_id:
                path = LEGACY_APP / "test_images" / filename
                if not path.is_file():
                    raise APIError("sample_unavailable", f"示例文件不存在：{filename}。", 503)
                return path
        raise APIError("sample_not_found", "没有找到该内置示例，请重新选择。", 404)

    @application.get("/api/v1/health")
    async def health(request: Request):
        gateway = request.app.state.gateway
        try:
            _, info, _ = await anyio.to_thread.run_sync(gateway.verified_snapshot)
        except MaskDetectionError as exc:
            return JSONResponse({"status": "unavailable", **error_body("model_unavailable", str(exc), request.state.request_id)}, status_code=503)
        return {"status": "ready", "model": info.to_dict(), "pending_predictions": gateway.pending}

    @application.get("/api/v1/model")
    async def model_info(request: Request):
        gateway = request.app.state.gateway
        _, info, profile = await anyio.to_thread.run_sync(gateway.verified_snapshot)
        return {
            **info.to_dict(), "classes": profile.to_dict()["classes"],
        }

    @application.get("/api/v1/models")
    async def models(request: Request):
        gateway = request.app.state.gateway
        return {
            "active_model_id": gateway.active_profile.model_id,
            "models": await anyio.to_thread.run_sync(gateway.model_options),
        }

    @application.get("/api/v1/models/{model_id}/weights")
    async def model_weights(model_id: str, request: Request):
        gateway = request.app.state.gateway
        try:
            profile = gateway.catalog.get(model_id)
        except ModelContractError as exc:
            raise APIError("model_not_found", f"没有找到模型 {model_id!r}。", 404) from exc
        if profile.model_format != "onnx":
            raise APIError("browser_model_unsupported", "浏览器本地推理只支持 ONNX 模型。", 409)
        profile.verify_weights()
        return FileResponse(
            profile.weights_path,
            media_type="application/octet-stream",
            filename=profile.weights_path.name,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @application.post("/api/v1/model/select")
    async def select_model(selection: ModelSelection, request: Request):
        gateway = request.app.state.gateway
        try:
            gateway.catalog.get(selection.model_id)
        except ModelContractError as exc:
            raise APIError("model_not_found", f"没有找到模型 {selection.model_id!r}。", 404) from exc
        info = await anyio.to_thread.run_sync(
            functools.partial(gateway.switch_model, selection.model_id),
            limiter=gateway.limiter,
        )
        return {
            "active_model_id": info.model_id,
            "model": {**info.to_dict(), "classes": gateway.active_profile.to_dict()["classes"]},
            "models": await anyio.to_thread.run_sync(gateway.model_options),
        }

    @application.post("/api/v1/telemetry/browser-inference", status_code=202)
    async def browser_inference_telemetry(event: BrowserInferenceTelemetry, request: Request):
        LOGGER.info(
            "browser_inference telemetry request_id=%s payload=%s",
            request.state.request_id,
            event.model_dump_json(exclude_none=True),
        )
        return {"accepted": True, "request_id": request.state.request_id}

    @application.get("/api/v1/samples")
    async def samples():
        return {"samples": [
            {"id": key, "filename": filename, "label": label, "image_url": f"/api/v1/samples/{key}/image"}
            for key, filename, label in SAMPLES
        ]}

    @application.get("/api/v1/samples/{sample_id}/image")
    async def sample_image(sample_id: str):
        path = sample_path(sample_id)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0])

    @application.post("/api/v1/samples/{sample_id}/predict", response_model=PredictionDTO)
    async def predict_sample(sample_id: str, parameters: PredictParameters, request: Request):
        data = await anyio.to_thread.run_sync(sample_path(sample_id).read_bytes)
        return await request.app.state.gateway.predict(data, parameters.conf, parameters.iou, request.state.request_id)

    @application.post("/api/v1/predict/file", response_model=PredictionDTO)
    async def predict_file(
        request: Request, file: UploadFile = File(...),
        conf: float = Form(0.40, ge=0, le=1, allow_inf_nan=False),
        iou: float = Form(0.45, ge=0, le=1, allow_inf_nan=False),
        include_original: bool = Form(True),
    ):
        try:
            data = await file.read(settings.max_upload_bytes + 1)
        finally:
            await file.close()
        return await request.app.state.gateway.predict(data, conf, iou, request.state.request_id, include_original)

    @application.get("/api/v1/evaluation")
    async def evaluation(request: Request):
        return request.app.state.evaluation.to_dict()

    @application.get("/api/v1/evaluation/sources/{name}")
    async def evaluation_source(name: str, request: Request):
        repository = request.app.state.evaluation
        if name not in repository.contents and name != "sources.json":
            raise APIError("source_not_found", "没有找到该评估来源。", 404)
        return FileResponse(repository.data_dir / name, filename=name)

    @application.get("/api/v1/evaluation/assets/{name}")
    async def evaluation_asset(name: str, request: Request):
        path = request.app.state.evaluation.asset_path(name)
        if path is None:
            raise APIError("asset_not_found", "没有找到该评估素材。", 404)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0])

    @application.websocket("/api/v1/stream")
    async def stream(websocket: WebSocket):
        origin = websocket.headers.get("origin")
        if origin and origin not in settings.allowed_origins:
            await websocket.close(code=1008, reason="Origin is not allowed")
            return
        gateway = websocket.app.state.gateway
        if gateway.websocket_count >= settings.max_websockets:
            await websocket.close(code=1013, reason="Too many active streams")
            return
        gateway.websocket_count += 1
        last_frame = -1
        try:
            await websocket.accept()
            await websocket.send_json({"type": "ready", "model": gateway.info.to_dict(), "max_frame_bytes": settings.max_frame_bytes})
            while True:
                request_id = uuid.uuid4().hex
                frame_id = None
                try:
                    payload = await websocket.receive_json()
                    message = FrameMessage.model_validate(payload)
                    frame_id = message.frame_id
                    if frame_id <= last_frame:
                        raise APIError("stale_frame", "帧编号必须严格递增，请重新启动检测。")
                    last_frame = frame_id
                    if len(message.image_base64) > ((settings.max_frame_bytes + 2) // 3) * 4:
                        raise APIError("image_too_large", "视频帧超过 5 MB 上限。", 413)
                    try:
                        data = base64.b64decode(message.image_base64, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise APIError("invalid_base64", "视频帧不是有效的 Base64 图片。") from exc
                    result = await gateway.predict(
                        data, message.conf, message.iou, request_id,
                        include_original=False, frame=True, include_annotation=False,
                    )
                    await websocket.send_json({"type": "result", "frame_id": frame_id, "result": PredictionDTO.model_validate(result).model_dump()})
                except (ValidationError, ValueError) as exc:
                    await websocket.send_json({"type": "error", "frame_id": frame_id, **error_body("invalid_request", "帧请求无效，请发送 JPG/PNG 帧、递增编号及 0–1 阈值。", request_id)})
                except APIError as exc:
                    await websocket.send_json({"type": "error", "frame_id": frame_id, **error_body(exc.code, exc.message, request_id)})
                except MaskDetectionError as exc:
                    code, _ = core_error(exc)
                    await websocket.send_json({"type": "error", "frame_id": frame_id, **error_body(code, str(exc), request_id)})
        except WebSocketDisconnect:
            pass
        finally:
            gateway.websocket_count -= 1

    if settings.frontend_dist.is_dir():
        application.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
    return application


app = create_app()
