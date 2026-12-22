import gc

import pytest
import torch

from tapnet.graphs.checkpoints import Checkpoint
from tapnet.graphs.tapnext import TapNextGraphs, TapNextNetwork
from tapnet.tapnext import tapnext_torch

from ...hub import download_checkpoint
from .reference import random_queries, run_step, run_upstream


def smooth_video(frame_count: int, frame_size: int) -> torch.Tensor:
    """A slowly moving smooth pattern (T, H, W, 3) in [-1, 1], so that the tracker sees structure."""
    generator = torch.Generator().manual_seed(0)
    grid = torch.linspace(0, 6.28, frame_size)
    frames = [
        (torch.sin(grid[:, None] * 3 + shift) * torch.cos(grid[None, :] * 2 - shift))[..., None].expand(-1, -1, 3)
        for shift in torch.linspace(0, 0.5, frame_count)
    ]
    video = torch.stack(frames)
    return (video + 0.05 * torch.randn(video.shape, generator=generator)).clamp(-1, 1)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("checkpoint", "frame_size", "frame_count"),
    [(Checkpoint.BOOTSTAPNEXT, 256, 4), (Checkpoint.TAPNEXTPP, 256, 4), (Checkpoint.TAPNEXTPP_512, 512, 2)],
)
def test_checkpoint_matches_upstream(checkpoint: Checkpoint, frame_size: int, frame_count: int) -> None:
    torch.set_num_threads(4)
    path = download_checkpoint(checkpoint)
    video = smooth_video(frame_count, frame_size)
    queries = random_queries(4, frame_count, (256, 256))

    # One model in memory at a time: run upstream first, then the graphs.
    upstream = tapnext_torch.TAPNext(image_size=(256, 256))
    upstream.load_state_dict(TapNextNetwork.from_checkpoint(path).state_dict())
    expected = run_upstream(upstream.eval(), video, queries)
    del upstream
    gc.collect()

    graphs = TapNextGraphs.from_checkpoint(path, (frame_size, frame_size))
    actual = run_step(graphs.step, video, queries)
    print(
        f"{checkpoint.name}: max abs diff tracks {(actual[0] - expected[0]).abs().max():.2e},"
        + f" track logits {(actual[1] - expected[1]).abs().max():.2e},"
        + f" visible logits {(actual[2] - expected[2]).abs().max():.2e}"
    )
    torch.testing.assert_close(actual[0], expected[0], atol=1e-2, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(actual[2], expected[2], atol=1e-3, rtol=1e-3)
