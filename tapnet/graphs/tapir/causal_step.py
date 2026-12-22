from typing import ClassVar

import torch
from torch import nn

from tapnet.graphs.tapir.cost_volume_tracker import TapirCostVolumeTracker
from tapnet.graphs.tapir.feature_pyramid import FeaturePyramid
from tapnet.graphs.tapir.level_encoder import TapirLevelEncoder
from tapnet.graphs.tapir.refinement_iteration import CausalContext, TapirRefinementIteration


class CausalTapirStep(nn.Module):
    """
    Graph that tracks the queries of online (causal) BootsTAPIR on one frame, with the causal mixer state as explicit
    tensors (upstream ``online_model_predict``: ``get_feature_grids`` then ``estimate_trajectories`` with a causal
    context and no query-frame constraint).

    The predictions are those of the last refinement iteration of the last level, as upstream's online demos report.

    Parameters
    ----------
    level_encoder : TapirLevelEncoder
        Encoder of every level.
    tracker : TapirCostVolumeTracker
        Cost-volume head.
    iteration : TapirRefinementIteration
        Refinement iteration with the causal mixer.
    pyramid : FeaturePyramid
        Pyramid layout.
    video_size : tuple[int, int]
        ``(height, width)`` of the frame and of the pixel space of the tracks.
    iteration_count : int
        Refinement iterations per level.
    block_count : int
        Mixer blocks.
    """

    input_names: ClassVar[tuple[str, ...]] = (
        "frame",
        "low_resolution_query_features",
        "high_resolution_query_features",
        "input_history",
        "hidden_history",
    )
    output_names: ClassVar[tuple[str, ...]] = (
        "tracks",
        "occlusion_logits",
        "expected_distance_logits",
        "next_input_history",
        "next_hidden_history",
    )
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "low_resolution_query_features": {0: "query_count"},
        "high_resolution_query_features": {0: "query_count"},
        "input_history": {0: "query_count"},
        "hidden_history": {0: "query_count"},
    }

    def __init__(
        self,
        level_encoder: TapirLevelEncoder,
        tracker: TapirCostVolumeTracker,
        iteration: TapirRefinementIteration,
        pyramid: FeaturePyramid,
        video_size: tuple[int, int],
        iteration_count: int,
        block_count: int,
    ) -> None:
        if min(video_size) <= 0:
            raise ValueError(f"video_size must be positive. got {video_size}")
        if iteration_count < 1 or block_count < 1:
            raise ValueError(f"iteration_count and block_count must be positive. got {iteration_count}, {block_count}")
        super().__init__()
        self.level_encoder: TapirLevelEncoder = level_encoder
        self.tracker: TapirCostVolumeTracker = tracker
        self.iteration: TapirRefinementIteration = iteration
        self.pyramid: FeaturePyramid = pyramid
        self.video_size: tuple[int, int] = video_size
        self.iteration_count: int = iteration_count
        self.block_count: int = block_count

    def forward(
        self,
        frame: torch.Tensor,
        low_resolution_query_features: torch.Tensor,
        high_resolution_query_features: torch.Tensor,
        input_history: torch.Tensor,
        hidden_history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Track the queries on one frame.

        Parameters
        ----------
        frame : torch.Tensor
            ``(3, H, W)`` float32 RGB in ``[-1, 1]`` at ``video_size``.
        low_resolution_query_features : torch.Tensor
            ``(N, L, 256)`` from :class:`CausalTapirQueryEncoder`.
        high_resolution_query_features : torch.Tensor
            ``(N, L, 128)`` from :class:`CausalTapirQueryEncoder`.
        input_history : torch.Tensor
            ``(N, J, B, 2, 512)`` of :class:`CausalTapirState`, zeros before a query's first frame.
        hidden_history : torch.Tensor
            ``(N, J, B, 2, 2048)`` of :class:`CausalTapirState`.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ``tracks`` ``(N, 2)`` ``[x, y]`` in ``video_size`` pixels, ``occlusion_logits`` ``(N,)``,
            ``expected_distance_logits`` ``(N,)`` and the next histories.
        """
        levels = self.level_encoder(frame[None])
        initial_points, initial_occlusion, initial_expected_distance = self.tracker(
            levels[0][0], low_resolution_query_features[:, 0]
        )
        points = initial_points
        occlusion = initial_occlusion
        expected_distance = initial_expected_distance
        next_input_histories: list[torch.Tensor] = []
        next_hidden_histories: list[torch.Tensor] = []
        for level, (low_resolution_features, high_resolution_features) in enumerate(levels[1:], start=1):
            grids = self.pyramid.grids(low_resolution_features, high_resolution_features)
            queries = self.pyramid.queries(
                low_resolution_query_features[:, level], high_resolution_query_features[:, level]
            )
            occlusion = initial_occlusion
            expected_distance = initial_expected_distance
            mixer_features: torch.Tensor | None = None
            for index in range(self.iteration_count):
                state_index = (level - 1) * self.iteration_count + index
                context: CausalContext = {}
                for block in range(self.block_count):
                    context[f"block_{block}_causal_1"] = input_history[:, state_index, block]
                    context[f"block_{block}_causal_2"] = hidden_history[:, state_index, block]
                points, occlusion, expected_distance, mixer_features, next_context = self.iteration(
                    grids, queries, points, occlusion, expected_distance, mixer_features, context
                )
                next_input_histories.append(
                    torch.stack([next_context[f"block_{block}_causal_1"] for block in range(self.block_count)], dim=1)
                )
                next_hidden_histories.append(
                    torch.stack([next_context[f"block_{block}_causal_2"] for block in range(self.block_count)], dim=1)
                )
        initial_height, initial_width = self.tracker.initial_resolution
        scale = torch.tensor(
            [self.video_size[1] / initial_width, self.video_size[0] / initial_height],
            dtype=points.dtype,
            device=points.device,
        )
        return (
            (points * scale)[:, 0],
            occlusion[:, 0],
            expected_distance[:, 0],
            torch.stack(next_input_histories, dim=1),
            torch.stack(next_hidden_histories, dim=1),
        )
