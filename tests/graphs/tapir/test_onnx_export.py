from pathlib import Path

import pytest
import torch

from tapnet.graphs.tapir import CausalTapirGraphs, TapirConfig, TapirGraphs

from ..onnx_export import assert_session_matches, export_graph
from .reference import SMALL_RESOLUTION, random_queries, random_video, small_upstream_model

TOLERANCE = 2e-4


@pytest.fixture(scope="module")
def graphs() -> TapirGraphs:
    torch.set_num_threads(4)
    return TapirGraphs.from_model(
        small_upstream_model(), TapirConfig.for_video_size(SMALL_RESOLUTION, SMALL_RESOLUTION)
    )


def _level_inputs(graphs: TapirGraphs, frame_count: int, query_count: int) -> dict[str, torch.Tensor]:
    video = random_video(frame_count, SMALL_RESOLUTION, seed=frame_count)
    queries = random_queries(query_count, frame_count, SMALL_RESOLUTION, seed=query_count)
    with torch.no_grad():
        low, high = graphs.encoder(video)
        low_query, high_query = graphs.query_sampler(low, high, queries)
        tracks, occlusion, expected_distance = graphs.initial_estimator(low, low_query, queries)
    return {
        "video": video,
        "query_points": queries,
        "low_resolution_features": low,
        "high_resolution_features": high,
        "low_resolution_query_features": low_query,
        "high_resolution_query_features": high_query,
        "tracks": tracks,
        "occlusion_logits": occlusion,
        "expected_distance_logits": expected_distance,
    }


def _select(values: dict[str, torch.Tensor], names: tuple[str, ...]) -> dict[str, torch.Tensor]:
    return {name: values[name] for name in names}


def test_encoder_exports(graphs: TapirGraphs, tmp_path: Path) -> None:
    session = export_graph(graphs.encoder, {"frames": random_video(3, SMALL_RESOLUTION)}, tmp_path / "encoder.onnx")
    difference = assert_session_matches(
        graphs.encoder, session, {"frames": random_video(5, SMALL_RESOLUTION)}, TOLERANCE
    )
    print(f"encoder max abs diff {difference:.2e}")


@pytest.mark.parametrize("graph_name", ["query_sampler", "initial_estimator", "track_refiner"])
def test_level_graphs_export(graphs: TapirGraphs, tmp_path: Path, graph_name: str) -> None:
    module: torch.nn.Module = getattr(graphs, graph_name)
    names: tuple[str, ...] = getattr(type(module), "input_names")
    session = export_graph(module, _select(_level_inputs(graphs, 3, 4), names), tmp_path / f"{graph_name}.onnx")
    difference = assert_session_matches(module, session, _select(_level_inputs(graphs, 5, 7), names), TOLERANCE)
    print(f"{graph_name} max abs diff {difference:.2e}")


def test_causal_graphs_export(tmp_path: Path) -> None:
    torch.set_num_threads(4)
    graphs = CausalTapirGraphs.from_model(
        small_upstream_model(is_causal=True), TapirConfig.for_video_size(SMALL_RESOLUTION, SMALL_RESOLUTION)
    )
    video = random_video(3, SMALL_RESOLUTION)
    encoder_session = export_graph(
        graphs.query_encoder,
        {"frames": video[:2], "query_points": random_queries(4, 2, SMALL_RESOLUTION)},
        tmp_path / "query_encoder.onnx",
    )
    queries = random_queries(6, 3, SMALL_RESOLUTION, seed=9)
    difference = assert_session_matches(
        graphs.query_encoder, encoder_session, {"frames": video, "query_points": queries}, TOLERANCE
    )
    print(f"causal query encoder max abs diff {difference:.2e}")

    def step_inputs(query_count: int, frame: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            low, high = graphs.query_encoder(video[:1], random_queries(query_count, 1, SMALL_RESOLUTION))
        generator = torch.Generator().manual_seed(query_count)
        state = graphs.initial_state(query_count)
        return {
            "frame": frame,
            "low_resolution_query_features": low,
            "high_resolution_query_features": high,
            "input_history": torch.randn(state.input_history.shape, generator=generator),
            "hidden_history": torch.randn(state.hidden_history.shape, generator=generator),
        }

    step_session = export_graph(graphs.step, step_inputs(4, video[0]), tmp_path / "step.onnx")
    difference = assert_session_matches(graphs.step, step_session, step_inputs(7, video[1]), TOLERANCE)
    print(f"causal step max abs diff {difference:.2e}")
