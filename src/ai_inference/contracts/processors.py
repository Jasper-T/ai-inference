"""Backend-independent processing contracts; implementations may use any library.

Custom processor pairs may define their own per-image metadata. When replacing
only one processor, preserve the metadata contract of its counterpart. Tensor
values currently remain CPU NumPy arrays as required by the engine/batching API.
Processor implementation selection is independent of the inference provider.
"""

from typing import Protocol

from ai_inference.contracts.data import InferInput, InferOutput, ModelInput, Result


class Preprocessor(Protocol):
    def __call__(self, images: ModelInput, /) -> InferInput: ...


class Postprocessor(Protocol):
    def __call__(self, outputs: InferOutput, /) -> list[Result]: ...
