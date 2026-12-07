"""Request-local processing data and geometry, independent of model families."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Geometry:
    original_shape: tuple[int, int]
    scale: tuple[float, float] = (1.0, 1.0)
    padding: tuple[float, float] = (0.0, 0.0)
    gain: float | None = 1.0
    restorable: bool = True
