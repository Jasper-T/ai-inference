"""Named processor pairs with per-pipeline option validation."""

from collections.abc import Callable
from dataclasses import dataclass

from ai_inference.config import Config, Section
from ai_inference.contracts.processors import Postprocessor, Preprocessor


@dataclass(frozen=True)
class PipelineEntry:
    options: type[Section]
    build: Callable[[Config, Section], tuple[Preprocessor, Postprocessor]]


class ProcessorRegistry:
    def __init__(self):
        self._pairs = {}

    def register(self, architecture, pipeline, options, build):
        if not isinstance(pipeline, str) or not pipeline.strip():
            raise ValueError("pipeline name must be a nonempty string")
        key = (architecture, pipeline)
        if key in self._pairs:
            raise ValueError(f"duplicate processing registration for {key}")
        self._pairs[key] = PipelineEntry(options, build)

    def settings(self, config):
        params = dict(config.processing)
        arch = config.model.architecture
        name = params.pop("pipeline", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("processing.pipeline is required and must be a nonempty string")
        if (arch, name) not in self._pairs:
            raise ValueError(f"unknown processing pipeline {name!r} for {arch!r}")
        entry = self._pairs[arch, name]
        return entry, entry.options.model_validate(params)

    def create(self, config):
        entry, options = self.settings(config)
        return entry.build(config, options)


ProcessingRegistry = ProcessorRegistry()
