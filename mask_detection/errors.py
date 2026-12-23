"""Framework-independent errors for the inference core."""


class MaskDetectionError(RuntimeError):
    """Base error that an application adapter can translate into a response."""


class ModelContractError(MaskDetectionError):
    """The configuration, model metadata, or runtime violates the frozen contract."""


class ModelIntegrityError(ModelContractError):
    """The weight file is missing, inaccessible, or has an unexpected fingerprint."""


class ModelLoadError(MaskDetectionError):
    """The verified model could not be loaded or initialized on the requested device."""


class DetectionValidationError(MaskDetectionError):
    """A model result contains invalid coordinates, scores, or image dimensions."""


class UnknownClassError(DetectionValidationError):
    """A detection has a class outside the three frozen classes."""


class ImageValidationError(MaskDetectionError):
    """An input array does not satisfy the uint8 HWC BGR interface."""


class ImageCodecError(MaskDetectionError):
    """An encoded image is invalid, too large, or cannot be decoded or encoded."""


class FontError(MaskDetectionError):
    """A usable font containing all required Chinese characters is unavailable."""


class InferenceError(MaskDetectionError):
    """The underlying predictor failed to produce one image result."""


class ParameterValidationError(MaskDetectionError):
    """A confidence or IoU threshold is not a finite number in [0, 1]."""
