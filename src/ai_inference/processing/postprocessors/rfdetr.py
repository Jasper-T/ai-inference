"""RF-DETR reference: normalized cxcywh boxes + per-class sigmoid logits."""

import numpy as np
from pydantic import Field

from ai_inference.config import Section
from ai_inference.contracts.data import InferOutput, Prediction
from ai_inference.contracts.validation import validate_tensors
from ai_inference.processing.context import Geometry
from ai_inference.processing.ops.geometry import clip_boxes, cxcywh_to_xyxy, restore_boxes

from .contracts import checked_outputs, image_dimensions


class Options(Section):
    boxes_name: str = "dets"
    logits_name: str = "labels"
    num_classes: int = Field(default=91, gt=0, strict=True)
    threshold: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)
    clip_boxes: bool = True
    # Optional truncation for models whose output contract uses integer coordinates.
    integer_boxes: bool = False


class Decoder:
    def __init__(self, config, options: Options, width: int, height: int):
        self.config = config
        self.options = options
        self.width, self.height = width, height

    def __call__(self, outputs: InferOutput) -> list[Prediction]:
        prepared = outputs.prepared
        validate_tensors(outputs.tensors, self.config.outputs, prepared.count)
        boxes = outputs.tensors[self.options.boxes_name]
        logits = outputs.tensors[self.options.logits_name]
        if (
            boxes.shape[1] != logits.shape[1]
            or not np.isfinite(boxes).all()
            or not np.isfinite(logits).all()
        ):
            raise ValueError(
                "RF-DETR outputs contain inconsistent query counts or nonfinite values"
            )
        results = []
        for raw_boxes, raw_logits, meta in zip(boxes, logits, prepared.metadata):
            if not isinstance(meta, Geometry) or not meta.restorable:
                raise ValueError("metadata does not belong to RF-DETR preprocessing")
            # Stable sigmoid, including very large positive/negative logits.
            z = np.exp(-np.abs(raw_logits))
            probability = np.where(raw_logits >= 0, 1 / (1 + z), z / (1 + z))
            ids = probability.argmax(axis=-1)
            scores = probability.max(axis=-1)
            keep = scores >= self.options.threshold
            b = raw_boxes[keep]
            xyxy = cxcywh_to_xyxy(b, clamp_wh=True)
            xyxy = xyxy.astype(np.float64) * [self.width, self.height, self.width, self.height]
            xyxy = restore_boxes(xyxy, meta.scale, meta.padding)
            if self.options.clip_boxes:
                xyxy = clip_boxes(xyxy, meta.original_shape)
            if self.options.integer_boxes:
                xyxy = np.trunc(xyxy)
            selected = ids[keep].astype(np.int64)
            results.append(
                Prediction(
                    xyxy.astype(np.float32),
                    scores[keep].astype(np.float32),
                    selected,
                    meta.original_shape,
                )
            )
        return results


def build(config, p):
    if len(config.inputs) != 1 or p.boxes_name == p.logits_name:
        raise ValueError("RF-DETR requires one input and distinct output names")
    inp = config.inputs[0]
    aipp = inp.dtype == "uint8"
    h, w = image_dimensions(config, nhwc=aipp)
    if inp.dtype not in ("uint8", "float32") or inp.shape[1:] != ((h, w, 3) if aipp else (3, h, w)):
        raise ValueError("RF-DETR input must be float32 NCHW or AIPP uint8 NHWC")
    boxes = next((s for s in config.outputs if s.name == p.boxes_name), None)
    if boxes is None or len(boxes.shape) != 3:
        raise ValueError("RF-DETR boxes must be [N,Q,4]")
    q = boxes.shape[1]
    checked_outputs(
        config, {p.boxes_name: ("float32", (q, 4)), p.logits_name: ("float32", (q, p.num_classes))}
    )
    return Decoder(config, p, width=w, height=h)
