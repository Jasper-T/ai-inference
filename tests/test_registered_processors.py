"""Default pipelines, model contracts and request isolation."""

import logging
from pathlib import Path

import numpy as np
import pytest
from model_contracts import load_synthetic_config

from ai_inference import (
    BaseEngine,
    Config,
    EngineRegistry,
    FaceInput,
    FeaturePrediction,
    InferInput,
    Model,
)
from ai_inference.processing.ops.face import TARGET_POINTS

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ["yolo11", "rfdetr", "rtdetr", "yunet", "sface", "rfdetr_om"]


def cfg(family):
    if family in ("rfdetr", "rfdetr_om"):
        return load_synthetic_config(ROOT / "tests/fixtures" / f"{family}_synthetic.yaml")
    return load_synthetic_config(ROOT / "configs" / f"{family}.yaml")


def outputs(config, n):
    tensors = {
        s.name: np.zeros((n, *(d or 1 for d in s.shape[1:])), dtype=s.dtype) for s in config.outputs
    }
    if "fc1" in tensors:
        tensors["fc1"][:] = 1
    elif "output0" in tensors:
        tensors["output0"][:, :4, 0] = [320, 320, 40, 20]
        tensors["output0"][:, 4, 0] = 0.9
    elif "dets" in tensors:
        tensors["dets"][:] = 0.5
        tensors["labels"][:] = -100
        tensors["labels"][:, 0, 0] = 100
    elif "scores" in tensors:
        tensors["scores"][:, 0] = 0.9
        tensors["boxes"][:, 0] = [1, 2, 3, 4]
    return tensors


class PipelineEngine(BaseEngine):
    def __init__(self, config):
        self.config, self.calls = config, []

    def _infer(self, tensors):
        self.calls.append(len(next(iter(tensors.values()))))
        return outputs(self.config, self.calls[-1])


EngineRegistry.register("pipeline_test", PipelineEngine)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("n", [0, 1, 5])
def test_default_pipeline_batch_contracts(family, n, monkeypatch, caplog):
    current = cfg(family)
    random = np.random.default_rng(42)
    images = [random.integers(0, 256, (31 + i, 47 + i, 3), np.uint8) for i in range(n)]
    if family == "sface":
        images = [FaceInput(image, TARGET_POINTS) for image in images]
    data = current.model_dump()
    data["runtime"].update(backend="pipeline_test", warmup=False)
    model = Model(Config.model_validate(data))
    caplog.set_level(logging.INFO)
    actual_prepared = model.preprocess(images)
    assert actual_prepared.count == n
    assert current.inputs is not None
    for spec in current.inputs:
        assert spec.shape is not None
        tensor = actual_prepared.tensors[spec.name]
        assert tensor.shape == (n, *spec.shape[1:])
        assert tensor.dtype == np.dtype(spec.dtype) and tensor.flags.c_contiguous
    assert [meta.original_shape for meta in actual_prepared.metadata] == [
        (31 + i, 47 + i) for i in range(n)
    ]
    actual_raw = model.infer(actual_prepared)
    actual = model.postprocess(actual_raw)
    assert len(actual) == n
    if n and family == "sface":
        for result in actual:
            assert isinstance(result, FeaturePrediction)
            np.testing.assert_allclose(np.linalg.norm(result.embedding), 1.0, atol=1e-7)
    assert callable(model.preprocessor)
    assert not hasattr(model, "adapter")
    assert not any(hasattr(r, "preprocess_time") for r in caplog.records)
    physical = current.runtime.batch.size
    assert model.engine.calls == [physical] * ((n + physical - 1) // physical)


def test_dynamic_pipeline_split_and_empty():
    data = cfg("rfdetr").model_dump()
    data["runtime"].update(backend="pipeline_test", warmup=False)
    data["runtime"]["batch"].update(mode="dynamic", size=2)
    for spec in data["inputs"] + data["outputs"]:
        spec["shape"] = (None, *spec["shape"][1:])
    model = Model(Config.model_validate(data))
    assert len(model.predict([np.zeros((13, 19, 3), np.uint8)] * 5)) == 5
    assert model.engine.calls == [2, 2, 1]
    assert model.predict([]) == []


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda d: d["model"].update(adapter="rfdetr"), "Extra inputs"),
        (
            lambda d: d.update(processing={"pipeline": "cpu", "preprocess": {"device": "cpu"}}),
            "Extra inputs",
        ),
        (
            lambda d: d.update(preprocess={"height": 560}, postprocess={"num_classes": 2}),
            "Extra inputs",
        ),
    ],
)
def test_removed_configuration_rejected(change, match):
    data = cfg("rfdetr").model_dump()
    change(data)
    with pytest.raises(ValueError, match=match):
        Config.model_validate(data)


def test_registered_alternative_selected_by_model(config, monkeypatch):
    from ai_inference import ProcessingRegistry
    from ai_inference.config import Section

    built = []

    class PostParameters(Section):
        threshold: float

    class Parameters(Section):
        postprocess: PostParameters

    def build(config, options):
        built.append(options.postprocess.threshold)
        return lambda images: InferInput({}, ()), lambda outputs: []

    ProcessingRegistry.register("rfdetr", "test_custom", Parameters, build)
    data = config.model_dump()
    data["runtime"].update(backend="pipeline_test", warmup=False)
    data["processing"] = {"pipeline": "test_custom", "postprocess": {"threshold": 0.7}}
    with Model(Config.model_validate(data)):
        assert built == [0.7]
    with pytest.raises(ValueError, match="duplicate"):
        ProcessingRegistry.register("rfdetr", "test_custom", Parameters, build)


def test_legacy_steps_rejected(config):
    data = config.model_dump()
    data.update(preprocess={"steps": []}, postprocess={"steps": []})
    with pytest.raises(ValueError, match="Extra inputs"):
        Config.model_validate(data)


def test_concurrent_preprocessing_preserves_geometry():
    from concurrent.futures import ThreadPoolExecutor

    from ai_inference import ProcessingRegistry

    pre, _ = ProcessingRegistry.create(cfg("rfdetr"))
    images = [np.zeros((31 + i, 47 + i, 3), np.uint8) for i in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pre, images))
    assert [r.metadata[0].original_shape for r in results] == [i.shape[:2] for i in images]


def test_symbolic_image_dimensions_and_empty_batch():
    from ai_inference import ProcessingRegistry

    data = cfg("yolo11").model_dump()
    data["inputs"][0]["shape"] = (1, 3, None, 640)
    data["processing"]["preprocess"]["input_size"] = [320, 640]
    pre, _ = ProcessingRegistry.create(Config.model_validate(data))
    assert pre([]).tensors["images"].shape == (0, 3, 320, 640)
    assert pre(np.zeros((33, 47, 3), np.uint8)).tensors["images"].shape == (1, 3, 320, 640)
    data["processing"]["preprocess"]["input_size"] = [320, 320]
    with pytest.raises(ValueError, match="input_size conflicts"):
        ProcessingRegistry.create(Config.model_validate(data))


@pytest.mark.parametrize(
    "processing,match",
    [
        (None, "processing"),
        ({}, "processing.pipeline"),
        ({"pipeline": ""}, "nonempty string"),
        ({"pipeline": "   "}, "nonempty string"),
        ({"pipeline": None}, "nonempty string"),
        ({"pipeline": 1}, "nonempty string"),
        ({"pipeline": "cuda"}, "unknown processing pipeline"),
        ({"implementation": "cpu"}, "processing.pipeline"),
        ({"pipeline": "cpu", "implementation": "cpu"}, "Extra inputs"),
        ({"pipeline": "cpu", "threshold": 0.4}, "Extra inputs"),
        ({"pipeline": "cpu", "preprocess": {"threshold": 0.4}}, "Extra inputs"),
        ({"pipeline": "cpu", "postprocess": {"source_color": "RGB"}}, "Extra inputs"),
        ({"pipeline": "cpu", "preprocess": None}, "preprocess"),
        ({"pipeline": "cpu", "postprocess": []}, "postprocess"),
    ],
)
def test_processing_selection_and_parameter_boundaries(config, monkeypatch, processing, match):
    data = config.model_dump()
    if processing is None:
        data.pop("processing")
    else:
        data["processing"] = processing

    def unexpected(*args):
        pytest.fail("invalid processing settings must fail before engine allocation")

    monkeypatch.setattr(EngineRegistry, "create", unexpected)
    with pytest.raises(ValueError, match=match):
        Model(Config.model_validate(data))


def test_pipeline_is_scoped_to_architecture(config):
    data = cfg("yolo11").model_dump()
    data["processing"] = {"pipeline": "aipp"}
    with pytest.raises(ValueError, match="unknown processing pipeline.*aipp.*yolo11"):
        Config.model_validate(data)


def test_yolo_preprocess_parameters_change_pixels_and_geometry():
    from ai_inference import ProcessingRegistry

    data = cfg("yolo11").model_dump()
    data["processing"] = {
        "pipeline": "cpu",
        "preprocess": {"pad_value": 37, "scale_up": False, "source_color": "RGB"},
        "postprocess": {"confidence_threshold": 0.9},
    }
    pre, post = ProcessingRegistry.create(Config.model_validate(data))
    image = np.full((3, 7, 3), [255, 128, 0], np.uint8)
    prepared = pre(image)
    meta = prepared.metadata[0]
    assert meta.gain == 1 and meta.scale == (1, 1)
    assert meta.padding == (316, 318)
    np.testing.assert_allclose(prepared.tensors["images"][0, :, 0, 0], 37 / 255)
    np.testing.assert_allclose(prepared.tensors["images"][0, :, 318, 316], [1, 128 / 255, 0])
    assert post.options.confidence_threshold == 0.9
    np.testing.assert_array_equal(image[0, 0], [255, 128, 0])


def test_rfdetr_custom_normalization():
    from ai_inference import ProcessingRegistry

    data = cfg("rfdetr").model_dump()
    data["processing"]["preprocess"] = {"divisor": 10, "mean": [1, 2, 3], "std": [2, 4, 8]}
    pre, _ = ProcessingRegistry.create(Config.model_validate(data))
    prepared = pre(np.full((3, 5, 3), [30, 40, 50], np.uint8))
    np.testing.assert_allclose(prepared.tensors["input"][0, :, 0, 0], [2, 0.5, 0])


@pytest.mark.parametrize(
    "architecture,params",
    [
        ("yolo11", {"pad_value": 256}),
        ("yolo11", {"scale_up": "false"}),
        ("yolo11", {"input_size": [640, 0]}),
        ("rfdetr", {"divisor": 0}),
        ("rfdetr", {"mean": [0, float("nan"), 0]}),
        ("rfdetr", {"std": [1, -1, 1]}),
        ("rfdetr", {"mean": [1e300, 0, 0]}),
    ],
)
def test_invalid_preprocess_values(architecture, params):
    data = cfg(architecture).model_dump()
    data["processing"]["preprocess"] = params
    with pytest.raises(ValueError):
        Config.model_validate(data)


def test_optional_parameter_sections_use_defaults():
    from ai_inference import ProcessingRegistry

    data = cfg("yolo11").model_dump()
    data["processing"] = {"pipeline": "cpu"}
    pre, post = ProcessingRegistry.create(Config.model_validate(data))
    result = pre(np.full((640, 640, 3), [0, 128, 255], np.uint8))
    np.testing.assert_allclose(result.tensors["images"][0, :, 0, 0], [1, 128 / 255, 0])
    assert post.options.confidence_threshold == 0.25


def test_aipp_rejects_host_normalization_options():
    data = cfg("rfdetr_om").model_dump()
    data["processing"]["preprocess"] = {"mean": [0, 0, 0]}
    with pytest.raises(ValueError, match="Extra inputs"):
        Config.model_validate(data)
