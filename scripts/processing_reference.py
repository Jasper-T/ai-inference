"""Resolve reference settings for the built-in CPU implementations."""

from types import SimpleNamespace

from ai_inference.processing import ProcessingRegistry


def reference_settings(config, family):
    architecture = "yolo11" if family == "yolo" else family
    if config.model.architecture != architecture or config.processing["pipeline"] != "cpu":
        raise ValueError(
            f"reference comparison requires the built-in {architecture} CPU implementation"
        )
    _, options = ProcessingRegistry.settings(config)
    if family == "yolo" and (
        options.preprocess.pad_value != 114 or not options.preprocess.scale_up
    ):
        raise ValueError("YOLO reference comparison requires pad_value=114 and scale_up=true")
    image = next(s for s in config.inputs if len(s.shape) == 4)
    height, width = getattr(options.preprocess, "input_size", None) or tuple(
        d or 640 for d in image.shape[2:]
    )
    pre = SimpleNamespace(
        input_name=image.name,
        source_color=options.preprocess.source_color,
        height=height,
        width=width,
        sizes_name="orig_target_sizes",
    )
    return pre, options.postprocess
