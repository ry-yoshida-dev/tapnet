"""Export the way InferenceEngine's OnnxExporter does, and compare ONNX Runtime with PyTorch."""

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import onnxruntime
import torch
from torch import nn

OPSET_VERSION = 18


def export_graph(module: nn.Module, inputs: dict[str, torch.Tensor], path: Path) -> onnxruntime.InferenceSession:
    """Export with keyword inputs and one named Dim per axis name of the module's ``dynamic_axes``."""
    input_names: tuple[str, ...] = getattr(type(module), "input_names")
    output_names: tuple[str, ...] = getattr(type(module), "output_names")
    dynamic_axes: dict[str, dict[int, str]] = getattr(type(module), "dynamic_axes")
    assert tuple(inputs) == input_names
    assert not set(input_names) & set(output_names)
    dimensions = {name: torch.export.Dim(name) for axes in dynamic_axes.values() for name in axes.values()}
    dynamic_shapes = {
        name: {axis: dimensions[axis_name] for axis, axis_name in dynamic_axes[name].items()}
        if name in dynamic_axes
        else None
        for name in input_names
    }
    torch.onnx.export(
        module.eval(),
        kwargs=inputs,
        f=path,
        input_names=list(input_names),
        output_names=list(output_names),
        opset_version=OPSET_VERSION,
        dynamo=True,
        external_data=True,
        dynamic_shapes=dynamic_shapes,
    )
    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_session(session: onnxruntime.InferenceSession, inputs: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Run a session on torch inputs and return torch outputs."""
    # onnxruntime annotates its results only partially.
    outputs = cast(Sequence[object], session.run(None, {name: tensor.numpy() for name, tensor in inputs.items()}))
    assert all(isinstance(output, np.ndarray) for output in outputs)
    return [torch.from_numpy(np.asarray(output)) for output in outputs]


def assert_session_matches(
    module: nn.Module, session: onnxruntime.InferenceSession, inputs: dict[str, torch.Tensor], tolerance: float
) -> float:
    """Assert that ONNX Runtime reproduces PyTorch and return the largest absolute difference."""
    with torch.no_grad():
        expected: torch.Tensor | tuple[torch.Tensor, ...] = module(**inputs)
    expected_outputs = expected if isinstance(expected, tuple) else (expected,)
    output_names = [str(getattr(output, "name")) for output in cast(Sequence[object], session.get_outputs())]
    expected_names: tuple[str, ...] = getattr(type(module), "output_names")
    assert output_names == list(expected_names)
    largest = 0.0
    for name, actual, reference in zip(output_names, run_session(session, inputs), expected_outputs, strict=True):
        assert actual.shape == reference.shape, name
        largest = max(largest, float((actual - reference).abs().max()) if actual.numel() else 0.0)
        torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance, msg=name)
    return largest
