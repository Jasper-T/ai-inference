import numpy as np
from pydantic import Field

from ai_inference.processing.context import Geometry
from ai_inference.processing.ops.image import convert_color, letterbox

from .batch import ResizeOptions


class Options(ResizeOptions):
    pad_value: int = Field(default=114, ge=0, le=255, strict=True)
    scale_up: bool = Field(default=True, strict=True)


def transform(image, batch, points):
    image, meta = letterbox(
        image, batch.height, batch.width, batch.options.pad_value, scale_up=batch.options.scale_up
    )
    pixels = convert_color(image, batch.source_color, "RGB").astype(batch.image.dtype)
    geometry = Geometry(meta.original_shape, meta.scale, meta.padding, meta.gain)
    return (pixels / np.array(255, dtype=pixels.dtype)).transpose(2, 0, 1), geometry
