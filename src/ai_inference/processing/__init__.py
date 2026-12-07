"""Register the built-in model architectures and their processing implementations."""

from pydantic import Field

from ai_inference.config import Section

from .postprocessors import rfdetr, rtdetr, sface, yolo, yunet
from .preprocessors import rfdetr as rf_inputs
from .preprocessors import rtdetr as rt_inputs
from .preprocessors import sface as face_inputs
from .preprocessors import yolo as yolo_inputs
from .preprocessors import yunet as yunet_inputs
from .preprocessors.batch import ImageBatch, ResizeOptions
from .registry import ProcessingRegistry


class YoloOptions(Section):
    preprocess: yolo_inputs.Options = Field(default_factory=yolo_inputs.Options)
    postprocess: yolo.Options = Field(default_factory=yolo.Options)


class RTOptions(Section):
    preprocess: ResizeOptions = Field(default_factory=ResizeOptions)
    postprocess: rtdetr.Options = Field(default_factory=rtdetr.Options)


class RFOptions(Section):
    preprocess: rf_inputs.Options = Field(default_factory=rf_inputs.Options)
    postprocess: rfdetr.Options = Field(default_factory=rfdetr.Options)


class RFAIPPOptions(Section):
    preprocess: ResizeOptions = Field(default_factory=ResizeOptions)
    postprocess: rfdetr.Options = Field(default_factory=rfdetr.Options)


class YuNetOptions(Section):
    preprocess: ResizeOptions = Field(default_factory=ResizeOptions)
    postprocess: yunet.Options = Field(default_factory=yunet.Options)


class SFaceOptions(Section):
    preprocess: face_inputs.Options = Field(default_factory=face_inputs.Options)
    postprocess: sface.Options = Field(default_factory=sface.Options)


def pair(transform, decoder, *, nhwc=False, sizes_name=None, face=False):
    def build(config, options):
        post = decoder(config, options.postprocess)
        pre = ImageBatch(
            config, transform, options.preprocess, nhwc=nhwc, sizes_name=sizes_name, face=face
        )
        return pre, post

    return build


def rf_pair(config, options, *, aipp=False):
    if aipp and config.runtime.backend in ("tensorrt", "onnxruntime"):
        raise ValueError("the AIPP implementation requires a backend with static AIPP support")
    dtype = "uint8" if aipp else "float32"
    if config.inputs[0].dtype != dtype:
        raise ValueError(f"RF-DETR processing requires input dtype {dtype}")
    transform = rf_inputs.aipp if aipp else rf_inputs.transform
    return pair(transform, rfdetr.build, nhwc=aipp)(config, options)


ProcessingRegistry.register("yolo11", "cpu", YoloOptions, pair(yolo_inputs.transform, yolo.build))
ProcessingRegistry.register(
    "rtdetr",
    "cpu",
    RTOptions,
    pair(rt_inputs.transform, rtdetr.build, sizes_name="orig_target_sizes"),
)
ProcessingRegistry.register("rfdetr", "cpu", RFOptions, rf_pair)
ProcessingRegistry.register("rfdetr", "aipp", RFAIPPOptions, lambda c, o: rf_pair(c, o, aipp=True))
ProcessingRegistry.register("yunet", "cpu", YuNetOptions, pair(yunet_inputs.transform, yunet.build))
ProcessingRegistry.register(
    "sface", "cpu", SFaceOptions, pair(face_inputs.transform, sface.build, face=True)
)

__all__ = ["ProcessingRegistry"]
