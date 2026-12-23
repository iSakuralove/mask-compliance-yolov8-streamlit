from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr

Threshold = Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)]


class PredictParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conf: Threshold = 0.40
    iou: Threshold = 0.45


class ModelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: StrictStr = Field(min_length=1, max_length=80)


class BrowserInferenceTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: StrictStr = Field(min_length=1, max_length=120)
    source: Literal["image", "camera", "video"]
    execution_provider: Literal["webgpu", "wasm"]
    success: StrictBool
    inference_ms: StrictFloat = Field(ge=0, allow_inf_nan=False)
    total_ms: StrictFloat = Field(ge=0, allow_inf_nan=False)
    image_width: StrictInt = Field(ge=1, le=20_000)
    image_height: StrictInt = Field(ge=1, le=20_000)
    error_code: StrictStr | None = Field(default=None, max_length=120)


class FrameMessage(PredictParameters):
    type: Literal["frame"]
    frame_id: Annotated[StrictInt, Field(ge=0, le=2**31 - 1)]
    image_base64: str = Field(min_length=1)


class DetectionDTO(BaseModel):
    class_id: Literal[0, 1, 2]
    class_name: Literal["with_mask", "without_mask", "mask_weared_incorrect"]
    label_zh: Literal["已佩戴口罩", "未佩戴口罩", "佩戴不规范"]
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    bbox: tuple[float, float, float, float]
    raw_class_id: int | None = None
    raw_class_name: str | None = None


class SummaryDTO(BaseModel):
    total: int = Field(ge=0)
    with_mask: int = Field(ge=0)
    without_mask: int = Field(ge=0)
    mask_weared_incorrect: int = Field(ge=0)


class TimingDTO(BaseModel):
    preprocess: float
    inference: float
    postprocess: float
    total: float


class EncodedImageDTO(BaseModel):
    mime_type: Literal["image/png"] = "image/png"
    data_url: str
    filename: str


class PredictionDTO(BaseModel):
    request_id: str
    model_id: str
    model_label: str
    engine: str
    image_width: int
    image_height: int
    bbox_format: Literal["xyxy"]
    bbox_coordinate_space: Literal["original_image_pixels"]
    detections: list[DetectionDTO]
    summary: SummaryDTO
    timing_ms: TimingDTO
    device: str
    counting_unit: Literal["detection_boxes"]
    contract_id: str
    parameters: dict[str, float | int]
    processing_ms: dict[str, float]
    annotation: EncodedImageDTO | None = None
    original: EncodedImageDTO | None
