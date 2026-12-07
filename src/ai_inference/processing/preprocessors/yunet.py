import numpy as np

from ai_inference.processing.ops.image import convert_color, resize


def transform(image, batch, points):
    image, meta = resize(image, batch.height, batch.width)
    bgr = convert_color(image, batch.source_color, "BGR")
    return bgr.astype(np.float32).transpose(2, 0, 1), meta
