"""Upstream runs and the caller recipes of the TAPIR graphs, shared by the tests."""

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as functional
from torch import nn

from tapnet.graphs.tapir import CausalTapirGraphs, TapirGraphs
from tapnet.torch import tapir_model

SMALL_RESOLUTION = (64, 64)


@dataclass(frozen=True)
class Tracks:
    tracks: torch.Tensor
    occlusion_logits: torch.Tensor
    expected_distance_logits: torch.Tensor


def small_upstream_model(
    is_causal: bool = False, pyramid_level: int = 1, is_extra_convolutions: bool = True
) -> tapir_model.TAPIR:
    torch.manual_seed(0)
    model = tapir_model.TAPIR(
        pyramid_level=pyramid_level,
        extra_convs=is_extra_convolutions,
        use_casual_conv=is_causal,
        initial_resolution=SMALL_RESOLUTION,
    )
    return model.eval()


def random_video(frame_count: int, size: tuple[int, int], seed: int = 1) -> torch.Tensor:
    """Smooth random frames (F, 3, H, W) in [-1, 1]."""
    generator = torch.Generator().manual_seed(seed)
    coarse = torch.rand(frame_count, 3, size[0] // 8, size[1] // 8, generator=generator) * 2 - 1
    return functional.interpolate(coarse, size=size, mode="bilinear", align_corners=False)


def random_queries(query_count: int, frame_count: int, size: tuple[int, int], seed: int = 2) -> torch.Tensor:
    """Queries (N, 3) [t, y, x] with integer frames spread over the video."""
    generator = torch.Generator().manual_seed(seed)
    times = (torch.arange(query_count) % frame_count).float()
    positions = torch.rand(query_count, 2, generator=generator) * torch.tensor(size, dtype=torch.float32)
    return torch.cat([times[:, None], positions], dim=1)


def run_upstream_offline(model: nn.Module, video: torch.Tensor, query_points: torch.Tensor) -> Tracks:
    with torch.no_grad():
        outputs = model(video.permute(0, 2, 3, 1)[None], query_points[None])
    return Tracks(outputs["tracks"][0], outputs["occlusion"][0], outputs["expected_dist"][0])


def run_graphs_offline(graphs: TapirGraphs, video: torch.Tensor, query_points: torch.Tensor) -> Tracks:
    """The offline caller recipe of tapnet/graphs/tapir/README.md."""
    with torch.no_grad():
        levels: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for resolution in graphs.config.level_resolutions:
            resized = (
                video
                if tuple(video.shape[2:]) == resolution
                else functional.interpolate(video, size=resolution, mode="bilinear", align_corners=False)
            )
            low, high = graphs.encoder(resized)
            low_query, high_query = graphs.query_sampler(low, high, query_points)
            levels.append((low, high, low_query, high_query))
        initial = graphs.initial_estimator(levels[0][0], levels[0][2], query_points)
        tracks = initial[0]
        refined: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for low, high, low_query, high_query in levels[1:]:
            result = graphs.track_refiner(low, high, low_query, high_query, tracks, initial[1], initial[2])
            tracks = result[0]
            refined.append(result)
    return Tracks(*(torch.stack([level[index] for level in refined]).mean(dim=0) for index in range(3)))


def run_upstream_causal(model: tapir_model.TAPIR, video: torch.Tensor, query_points: torch.Tensor) -> Tracks:
    """Upstream online tracking of torch_causal_tapir_demo.ipynb; queries lie on frame 0."""
    frames = video.permute(0, 2, 3, 1)[None]
    tracks: list[torch.Tensor] = []
    occlusions: list[torch.Tensor] = []
    distances: list[torch.Tensor] = []
    with torch.no_grad():
        grids = model.get_feature_grids(frames[:, 0:1], is_training=False)
        query_features = model.get_query_features(
            frames[:, 0:1], is_training=False, query_points=query_points[None], feature_grids=grids
        )
        # Upstream annotates the causal context as one dict, but it is one dict per refinement iteration.
        state = cast(
            "list[dict[str, torch.Tensor]]",
            model.construct_initial_causal_state(query_points.shape[0], len(query_features.resolutions) - 1),
        )
        for index in range(frames.shape[1]):
            frame = frames[:, index : index + 1]
            trajectories = model.estimate_trajectories(
                (frame.shape[-3], frame.shape[-2]),
                is_training=False,
                feature_grids=model.get_feature_grids(frame, is_training=False),
                query_features=query_features,
                query_points_in_video=None,
                query_chunk_size=64,
                causal_context=cast("dict[str, torch.Tensor]", state),
                get_causal_context=True,
            )
            state = trajectories["causal_context"]
            tracks.append(trajectories["tracks"][-1][0, :, 0])
            occlusions.append(trajectories["occlusion"][-1][0, :, 0])
            distances.append(trajectories["expected_dist"][-1][0, :, 0])
    return Tracks(torch.stack(tracks, dim=1), torch.stack(occlusions, dim=1), torch.stack(distances, dim=1))


def run_graphs_causal(graphs: CausalTapirGraphs, video: torch.Tensor, query_points: torch.Tensor) -> Tracks:
    """The streaming caller recipe of tapnet/graphs/tapir/README.md; queries lie on frame 0."""
    tracks: list[torch.Tensor] = []
    occlusions: list[torch.Tensor] = []
    distances: list[torch.Tensor] = []
    with torch.no_grad():
        low_query, high_query = graphs.query_encoder(video[0:1], query_points)
        state = graphs.initial_state(query_points.shape[0]).as_inputs()
        for index in range(video.shape[0]):
            outputs = graphs.step(video[index], low_query, high_query, **state)
            tracks.append(outputs[0])
            occlusions.append(outputs[1])
            distances.append(outputs[2])
            state = {"input_history": outputs[3], "hidden_history": outputs[4]}
    return Tracks(torch.stack(tracks, dim=1), torch.stack(occlusions, dim=1), torch.stack(distances, dim=1))


def max_differences(actual: Tracks, expected: Tracks) -> tuple[float, float, float]:
    return (
        float((actual.tracks - expected.tracks).abs().max()),
        float((actual.occlusion_logits - expected.occlusion_logits).abs().max()),
        float((actual.expected_distance_logits - expected.expected_distance_logits).abs().max()),
    )
