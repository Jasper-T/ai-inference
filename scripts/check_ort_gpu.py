"""Verify actual CUDA and TensorRT execution with the development image."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper


def check_installation():
    from importlib import import_module

    import torch

    getattr(import_module("ultralytics"), "YOLO")
    for module in (
        "ai_inference",
        "cv2",
        "fastapi",
        "uvicorn",
        "grpc_tools.protoc",
        "grpc_health.v1.health",
        "grpc_reflection.v1alpha.reflection",
        "onnxsim",
        "onnxslim",
        "onnxscript",
        "tensorrt",
        "torchvision",
        "cuda.bindings.driver",
    ):
        import_module(module)
    required = {"TensorrtExecutionProvider", "CUDAExecutionProvider"}
    missing = required.difference(ort.get_available_providers())
    if missing or torch.version.cuda != "12.8":
        raise RuntimeError(f"Missing ORT providers: {missing}; PyTorch CUDA: {torch.version.cuda}")


def check_execution():
    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [4, 4])

    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "gpu_smoke",
        [tensor("x"), tensor("w")],
        [tensor("y")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    with tempfile.TemporaryDirectory() as directory:
        for provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = str(Path(directory) / provider)
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            session = ort.InferenceSession(
                model.SerializeToString(), sess_options=options, providers=[provider]
            )
            session.disable_fallback()
            (actual,) = session.run(None, {"x": x, "w": x})
            np.testing.assert_allclose(actual, x @ x)
            events = json.loads(Path(session.end_profiling()).read_text())
            if not any(event.get("args", {}).get("provider") == provider for event in events):
                raise RuntimeError(f"No profiled node executed on {provider}")
            print(f"{provider} OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imports-only", action="store_true", help="check the image without a GPU")
    if parser.parse_args().imports_only:
        check_installation()
    else:
        check_execution()
