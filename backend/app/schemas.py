"""检测数据契约：保留数值精度，文本排版交给前端。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DetectionOptions(BaseModel):
    """每次请求的独立参数，不改变全局模型配置。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    model_id: str = Field(default="unified-pt", max_length=40)
    confidence: float = Field(default=0.4, ge=0, le=1)
    iou: float = Field(default=0.45, ge=0, le=1)


class StreamOptions(DetectionOptions):
    """流配置必须显式声明消息类型。"""

    type: Literal["configure"]


class FrameHeader(BaseModel):
    """下一条二进制帧的对应关系，帧号在连接内严格递增。"""

    model_config = ConfigDict(extra="forbid")
    type: Literal["frame"]
    frame_id: int = Field(ge=0, le=2**31 - 1)


class Detection(BaseModel):
    class_id: int
    raw_label: str
    label: str
    group: Literal["compliant", "non_compliant", "incorrect", "unknown"]
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


class Summary(BaseModel):
    total: int = 0
    compliant: int = 0
    non_compliant: int = 0
    incorrect: int = 0
    unknown: int = 0


class DetectionResult(BaseModel):
    request_id: str
    model_id: str
    device: str
    width: int
    height: int
    detections: list[Detection]
    summary: Summary
    inference_ms: float
    service_ms: float
