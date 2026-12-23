"""Public API of the independent Phase 1 inference core."""

from .annotation_renderer import AnnotationRenderer
from .detection_result import Detection, DetectionResult, TimingMs
from .image_codec import ImageCodec
from .inference_service import InferenceService
from .model_contract import CLASS_NAMES, LABELS_ZH, ModelContract
from .model_catalog import ModelCatalog, ModelClass, ModelProfile
from .model_manager import ModelInfo, ModelManager

__all__ = [
    "AnnotationRenderer", "CLASS_NAMES", "Detection", "DetectionResult", "ImageCodec",
    "InferenceService", "LABELS_ZH", "ModelCatalog", "ModelClass", "ModelContract",
    "ModelInfo", "ModelManager", "ModelProfile", "TimingMs",
]
