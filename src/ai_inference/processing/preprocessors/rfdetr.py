import numpy as np
from pydantic import Field, model_validator

from ai_inference.processing.ops.image import convert_color, resize

from .batch import ResizeOptions


class Options(ResizeOptions):
    divisor: float = Field(default=255, gt=0, allow_inf_nan=False)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    @model_validator(mode="after")
    def validate_normalization(self):
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            mean = np.asarray(self.mean, np.float64) * self.divisor
            std = np.asarray(self.std, np.float64) * self.divisor
            valid = (
                np.isfinite(np.asarray(self.divisor, np.float32))
                and np.isfinite(mean.astype(np.float32)).all()
                and np.isfinite(std.astype(np.float32)).all()
                and (std.astype(np.float32) > 0).all()
            )
        if not valid:
            raise ValueError("normalization must be finite and representable with positive std")
        return self


def transform(image, batch, points):
    image, meta = resize(image, batch.height, batch.width)
    rgb = convert_color(image, batch.source_color, "RGB").astype(np.float32)
    options = batch.options
    mean = np.asarray([v * options.divisor for v in options.mean], np.float32)
    std = np.asarray([v * options.divisor for v in options.std], np.float32)
    pixels = (rgb - mean) / std
    if not np.isfinite(pixels).all():
        raise ValueError("normalization generated nonfinite pixels")
    return pixels.transpose(2, 0, 1), meta


def aipp(image, batch, points):
    image = convert_color(image, batch.source_color, "BGR")
    return resize(image, batch.height, batch.width)
