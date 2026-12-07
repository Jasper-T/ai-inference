import numpy as np
from pydantic import Field

from ai_inference.processing.context import Geometry
from ai_inference.processing.ops.face import align_face
from ai_inference.processing.ops.image import convert_color

from .batch import ImageOptions


class Options(ImageOptions):
    aligned_input: bool = Field(default=False, strict=True)


def transform(image, batch, points):
    meta = Geometry(image.shape[:2], restorable=False)
    if points is not None:
        image = align_face(image, points)
    elif image.shape[:2] != (112, 112):
        raise ValueError("already aligned SFace crop must be 112x112")
    rgb = convert_color(image, batch.source_color, "RGB")
    return rgb.astype(np.float32).transpose(2, 0, 1), meta
