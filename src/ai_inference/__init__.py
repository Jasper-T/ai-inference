"""Public SDK exports; implementations are grouped by lifecycle responsibility."""

from ai_inference.config import Config
from ai_inference.contracts.data import (
    FaceInput,
    FeaturePrediction,
    InferInput,
    InferOutput,
    ModelInput,
    Prediction,
    Result,
)
from ai_inference.contracts.processors import Postprocessor, Preprocessor
from ai_inference.engines import BaseEngine, Engine, OMEngine, ONNXRuntimeEngine, TensorRTEngine
from ai_inference.engines.registry import EngineRegistry
from ai_inference.inference.batcher import BatchChunk, Batcher
from ai_inference.inference.predictor import DefaultPredictor, Predictor
from ai_inference.logging import LOG_FORMAT, log_context, log_event
from ai_inference.model import Model
from ai_inference.processing import ProcessingRegistry
from ai_inference.processing.context import Geometry
from ai_inference.visualization.plotter import Plotter

__version__ = "0.2.5"
__all__ = [
    "Model",
    "Config",
    "InferInput",
    "InferOutput",
    "Prediction",
    "FaceInput",
    "FeaturePrediction",
    "Result",
    "ModelInput",
    "EngineRegistry",
    "Engine",
    "BaseEngine",
    "ONNXRuntimeEngine",
    "OMEngine",
    "TensorRTEngine",
    "Preprocessor",
    "Postprocessor",
    "Plotter",
    "Predictor",
    "DefaultPredictor",
    "Batcher",
    "BatchChunk",
    "Geometry",
    "ProcessingRegistry",
    "LOG_FORMAT",
    "log_context",
    "log_event",
]
