import numpy as np

from ai_inference.processing.ops.image import convert_color, resize


def transform(image, batch, points):
    rgb = convert_color(image, batch.source_color, "RGB")
    pixels, meta = resize(rgb, batch.height, batch.width, pillow=True)
    return (pixels.astype(np.float32) / 255).transpose(2, 0, 1), meta
