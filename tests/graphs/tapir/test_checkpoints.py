import pytest
import torch
import torch.nn.functional as functional

from tapnet.graphs.checkpoints import Checkpoint
from tapnet.graphs.tapir import CausalTapirGraphs, TapirConfig, TapirGraphs
from tapnet.torch import tapir_model

from ...hub import download_checkpoint
from .reference import (
    Tracks,
    max_differences,
    random_queries,
    run_graphs_causal,
    run_graphs_offline,
    run_upstream_causal,
    run_upstream_offline,
)


def moving_video(frame_count: int, size: tuple[int, int]) -> torch.Tensor:
    """Smooth random texture translated by a few pixels per frame, (F, 3, H, W) in [-1, 1]."""
    generator = torch.Generator().manual_seed(0)
    texture = functional.interpolate(
        torch.rand(1, 3, size[0] // 8 + 8, size[1] // 8 + 8, generator=generator) * 2 - 1,
        size=(size[0] + 64, size[1] + 64),
        mode="bicubic",
        align_corners=False,
    )[0].clamp(-1, 1)
    return torch.stack(
        [texture[:, 3 * index : 3 * index + size[0], 2 * index : 2 * index + size[1]] for index in range(frame_count)]
    )


def _assert_close(actual: Tracks, expected: Tracks, label: str) -> None:
    print(f"{label} max abs diff (tracks, occlusion, expected distance): {max_differences(actual, expected)}")
    torch.testing.assert_close(actual.tracks, expected.tracks, atol=1e-2, rtol=0)
    torch.testing.assert_close(actual.occlusion_logits, expected.occlusion_logits, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(actual.expected_distance_logits, expected.expected_distance_logits, atol=1e-3, rtol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("checkpoint", "pyramid_level", "is_extra_convolutions", "size"),
    [
        (Checkpoint.TAPIR, 0, False, (256, 256)),
        (Checkpoint.BOOTSTAPIR, 1, True, (256, 256)),
        (Checkpoint.BOOTSTAPIR, 1, True, (512, 512)),
    ],
)
def test_offline_checkpoint_matches_upstream(
    checkpoint: Checkpoint, pyramid_level: int, is_extra_convolutions: bool, size: tuple[int, int]
) -> None:
    torch.set_num_threads(4)
    path = download_checkpoint(checkpoint)
    video = moving_video(4, size)
    queries = random_queries(6, 4, size)

    upstream = tapir_model.TAPIR(pyramid_level=pyramid_level, extra_convs=is_extra_convolutions)
    upstream.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    expected = run_upstream_offline(upstream.eval(), video, queries)
    del upstream

    graphs = TapirGraphs.from_checkpoint(path, TapirConfig.for_video_size(size))
    _assert_close(run_graphs_offline(graphs, video, queries), expected, f"{checkpoint.name} {size}")


@pytest.mark.slow
def test_causal_checkpoint_matches_upstream() -> None:
    torch.set_num_threads(4)
    path = download_checkpoint(Checkpoint.CAUSAL_BOOTSTAPIR)
    size = (256, 256)
    video = moving_video(4, size)
    queries = random_queries(6, 1, size)

    upstream = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
    upstream.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    expected = run_upstream_causal(upstream.eval(), video, queries)
    del upstream

    graphs = CausalTapirGraphs.from_checkpoint(path)
    _assert_close(run_graphs_causal(graphs, video, queries), expected, "CAUSAL_BOOTSTAPIR")
