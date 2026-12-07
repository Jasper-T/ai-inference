"""Exercise the same registered processors used by Model."""

from types import SimpleNamespace

from ai_inference import ProcessingRegistry


def pipelines(config):
    pre, post = ProcessingRegistry.create(config)
    return SimpleNamespace(config=config, preprocess=pre, postprocess=post)
