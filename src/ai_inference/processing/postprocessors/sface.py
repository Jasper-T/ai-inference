"""SFace 2021dec: five-point similarity alignment, RGB raw float pixels."""

import numpy as np
from pydantic import Field

from ai_inference.config import Section
from ai_inference.contracts.data import FeaturePrediction
from ai_inference.contracts.validation import validate_tensors
from ai_inference.processing.context import Geometry

from .contracts import checked_outputs


class Options(Section):
    output_name: str = "fc1"
    dimensions: int = Field(default=128, gt=0, strict=True)


class Decoder:
    def __init__(self, config, options: Options):
        self.config = config
        self.options = options

    def __call__(self, outputs):
        validate_tensors(outputs.tensors, self.config.outputs, outputs.prepared.count)
        features = outputs.tensors[self.options.output_name]
        if not np.isfinite(features).all():
            raise ValueError("nonfinite SFace feature")
        norms = np.linalg.norm(features.astype(np.float64), axis=1)
        if (norms <= 0).any():
            raise ValueError("zero SFace feature")
        if any(not isinstance(meta, Geometry) for meta in outputs.prepared.metadata):
            raise ValueError("SFace requires Geometry metadata")
        return [
            FeaturePrediction((v / norm).astype(np.float32), meta.original_shape)
            for v, norm, meta in zip(features, norms, outputs.prepared.metadata)
        ]


def build(config, p):
    if (
        len(config.inputs) != 1
        or config.inputs[0].dtype != "float32"
        or config.inputs[0].shape[1:] != (3, 112, 112)
    ):
        raise ValueError("SFace requires float32 NCHW 112x112 input")
    checked_outputs(config, {p.output_name: ("float32", (p.dimensions,))})
    return Decoder(config, p)
