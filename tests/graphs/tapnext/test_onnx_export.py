from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import onnxruntime
import pytest
import torch

from tapnet.graphs.tapnext import TapNextCertainty, TapNextNetwork, TapNextStep

from ..onnx_export import export_graph
from .reference import SMALL_CONFIG, network_from_upstream, random_queries, small_upstream_model


def run_session(
    session: onnxruntime.InferenceSession, feed: dict[str, npt.NDArray[np.generic]]
) -> list[npt.NDArray[np.float32]]:
    outputs = cast(Sequence[object], session.run(None, feed))
    assert all(isinstance(output, np.ndarray) for output in outputs)
    return [np.asarray(output, dtype=np.float32) for output in outputs]


def export_step(step: TapNextStep, path: Path) -> None:
    export_graph(step, step.example_inputs(num_queries=5), path)


def assert_session_matches(
    step: TapNextStep, path: Path, num_queries: int, num_frames: int, atol: float = 2e-4
) -> None:
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    queries = random_queries(num_queries, num_frames, step.network.config.image_size)
    state = step.initial_state(num_queries).as_inputs()
    onnx_state = {name: tensor.numpy() for name, tensor in state.items()}
    for index in range(num_frames):
        frame = torch.rand(3, *step.frame_size) * 2 - 1
        frame_index = torch.tensor(index, dtype=torch.int64)
        with torch.no_grad():
            expected = step(frame, queries, frame_index, **state)
        actual = run_session(
            session,
            {"frame": frame.numpy(), "query_points": queries.numpy(), "frame_index": frame_index.numpy(), **onnx_state},
        )
        for name, expected_tensor, actual_array in zip(step.output_names, expected, actual, strict=True):
            print(f"{name} frame {index} max abs diff {np.abs(actual_array - expected_tensor.numpy()).max():.2e}")
            np.testing.assert_allclose(actual_array, expected_tensor.numpy(), atol=atol, rtol=1e-3, err_msg=name)
        state = dict(zip(step.input_names[3:], expected[3:], strict=True))
        onnx_state = dict(zip(step.input_names[3:], actual[3:], strict=True))


@pytest.mark.parametrize("scale", [1, 2])
def test_step_exports_with_dynamic_queries(tmp_path: Path, scale: int) -> None:
    network = network_from_upstream(small_upstream_model(), SMALL_CONFIG)
    step = TapNextStep(network, (64 * scale, 64 * scale)).eval()
    path = tmp_path / "step.onnx"
    export_step(step, path)
    assert_session_matches(step, path, num_queries=7, num_frames=3)
    assert_session_matches(step, path, num_queries=2, num_frames=2)


def test_certainty_exports(tmp_path: Path) -> None:
    certainty = TapNextCertainty()
    path = tmp_path / "certainty.onnx"
    tracks = torch.rand(5, 2) * 256
    logits = torch.randn(5, 512)
    export_graph(certainty, {"tracks": tracks, "track_logits": logits}, path)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    tracks = torch.rand(9, 2) * 256
    logits = torch.randn(9, 512)
    (actual,) = run_session(session, {"tracks": tracks.numpy(), "track_logits": logits.numpy()})
    np.testing.assert_allclose(actual, certainty(tracks, logits).numpy(), atol=1e-6)


@pytest.mark.slow
def test_bootstapnext_step_exports(tmp_path: Path) -> None:
    from tapnet.graphs.checkpoints import Checkpoint

    from ...hub import download_checkpoint

    step = TapNextStep(TapNextNetwork.from_checkpoint(download_checkpoint(Checkpoint.BOOTSTAPNEXT)))
    path = tmp_path / "step.onnx"
    export_step(step, path)
    # Twelve full-width layers accumulate float32 rounding differences between the two runtimes.
    assert_session_matches(step, path, num_queries=4, num_frames=2, atol=5e-3)
