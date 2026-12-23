from __future__ import annotations

from mask_detection.errors import (
    FontError, ImageCodecError, ImageValidationError, MaskDetectionError,
    ModelContractError, ModelLoadError, ParameterValidationError,
)


def core_error(exc: MaskDetectionError) -> tuple[str, int]:
    if isinstance(exc, (ModelContractError, ModelLoadError, FontError)):
        return "model_unavailable", 503
    if isinstance(exc, (ImageCodecError, ImageValidationError, ParameterValidationError)):
        return "invalid_image_or_parameters", 422
    return "inference_failed", 500


class APIError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def error_body(code: str, message: str, request_id: str, details: list | None = None) -> dict:
    error = {"code": code, "message": message}
    if details:
        error["details"] = details
    return {"error": error, "request_id": request_id}
