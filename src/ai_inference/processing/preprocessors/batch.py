"""Pack model-specific per-image transforms into named batch tensors."""

from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from ai_inference.config import Section
from ai_inference.contracts.data import FaceInput, InferInput
from ai_inference.processing.ops.image import image_list


class ImageOptions(Section):
    source_color: Literal["BGR", "RGB"] = "BGR"


class ResizeOptions(ImageOptions):
    input_size: (
        tuple[
            Annotated[int, Field(gt=0, strict=True)],
            Annotated[int, Field(gt=0, strict=True)],
        ]
        | None
    ) = None


class ImageBatch:
    def __init__(self, config, transform, options, *, nhwc=False, sizes_name=None, face=False):
        images = [s for s in config.inputs if len(s.shape) == 4]
        if len(images) != 1:
            raise ValueError("expected one rank-four image input")
        self.image = images[0]
        self.options = options
        self.source_color = options.source_color
        self.transform = transform
        self.accepts_keypoints = face
        self.requires_keypoints = face and not options.aligned_input
        self.sizes = next((s for s in config.inputs if s.name == sizes_name), None)
        if len(config.inputs) != (2 if sizes_name else 1) or (
            sizes_name and (self.sizes is None or len(self.sizes.shape) != 2)
        ):
            raise ValueError("unexpected model input names")
        spatial = self.image.shape[1:3] if nhwc else self.image.shape[2:]
        target = getattr(options, "input_size", None)
        if target and any(dim is not None and dim != size for dim, size in zip(spatial, target)):
            raise ValueError(
                "processing.preprocess.input_size conflicts with the model image dimensions"
            )
        self.height, self.width = target or tuple(dim or 640 for dim in spatial)
        self.sample_shape = (self.height, self.width, 3) if nhwc else (3, self.height, self.width)

    def __call__(self, images):
        tensors, metadata = [], []
        for item in images if isinstance(images, list) else [images]:
            face = isinstance(item, FaceInput)
            image = item.image if face else item
            image_list(image)
            points = item.keypoints if face else None
            if face and not self.accepts_keypoints:
                raise ValueError("this model does not accept face keypoints")
            if self.requires_keypoints and points is None:
                raise TypeError("SFace requires FaceInput with keypoints")
            tensor, geometry = self.transform(image, self, points)
            tensors.append(tensor)
            metadata.append(geometry)
        pixels = (
            np.ascontiguousarray(np.stack(tensors))
            if tensors
            else np.empty((0, *self.sample_shape), self.image.dtype)
        )
        named = {self.image.name: pixels}
        if self.sizes is not None:
            sizes = [meta.original_shape[::-1] for meta in metadata]
            named[self.sizes.name] = np.asarray(sizes, dtype=self.sizes.dtype).reshape(-1, 2)
        return InferInput(named, tuple(metadata))
