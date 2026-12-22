from typing import ClassVar

import torch
from torch import nn

from tapnet.graphs.tapir.feature_pyramid import FeaturePyramid
from tapnet.graphs.tapir.refinement_iteration import TapirRefinementIteration


class TapirTrackRefiner(nn.Module):
    """
    Graph that refines tracks over a whole video on one refinement level (the PIPs stage of upstream
    ``TAPIR.estimate_trajectories`` for one resolution): ``iteration_count`` iterations, starting from the given
    tracks and logits.

    Parameters
    ----------
    iteration : TapirRefinementIteration
        Refinement iteration of the checkpoint.
    pyramid : FeaturePyramid
        Pyramid layout of the checkpoint.
    video_size : tuple[int, int]
        ``(height, width)`` of the pixel space of the tracks.
    iteration_count : int
        Iterations per level (upstream ``num_pips_iter``, 4).

    Raises
    ------
    ValueError
        If ``video_size`` is not positive or ``iteration_count`` is below 1.
    """

    input_names: ClassVar[tuple[str, ...]] = (
        "low_resolution_features",
        "high_resolution_features",
        "low_resolution_query_features",
        "high_resolution_query_features",
        "tracks",
        "occlusion_logits",
        "expected_distance_logits",
    )
    output_names: ClassVar[tuple[str, ...]] = (
        "refined_tracks",
        "refined_occlusion_logits",
        "refined_expected_distance_logits",
    )
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "low_resolution_features": {0: "frame_count"},
        "high_resolution_features": {0: "frame_count"},
        "low_resolution_query_features": {0: "query_count"},
        "high_resolution_query_features": {0: "query_count"},
        "tracks": {0: "query_count", 1: "frame_count"},
        "occlusion_logits": {0: "query_count", 1: "frame_count"},
        "expected_distance_logits": {0: "query_count", 1: "frame_count"},
    }

    def __init__(
        self,
        iteration: TapirRefinementIteration,
        pyramid: FeaturePyramid,
        video_size: tuple[int, int],
        iteration_count: int,
    ) -> None:
        if min(video_size) <= 0:
            raise ValueError(f"video_size must be positive. got {video_size}")
        if iteration_count < 1:
            raise ValueError(f"iteration_count must be at least 1. got {iteration_count}")
        super().__init__()
        self.iteration: TapirRefinementIteration = iteration
        self.pyramid: FeaturePyramid = pyramid
        self.video_size: tuple[int, int] = video_size
        self.iteration_count: int = iteration_count

    def forward(
        self,
        low_resolution_features: torch.Tensor,
        high_resolution_features: torch.Tensor,
        low_resolution_query_features: torch.Tensor,
        high_resolution_query_features: torch.Tensor,
        tracks: torch.Tensor,
        occlusion_logits: torch.Tensor,
        expected_distance_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Refine tracks on one level.

        Parameters
        ----------
        low_resolution_features : torch.Tensor
            ``(F, h / 8, w / 8, 256)`` features of the level.
        high_resolution_features : torch.Tensor
            ``(F, h / 4, w / 4, 128)`` features of the level.
        low_resolution_query_features : torch.Tensor
            ``(N, 256)`` query features of the level.
        high_resolution_query_features : torch.Tensor
            ``(N, 128)`` query features of the level.
        tracks : torch.Tensor
            ``(N, F, 2)`` ``[x, y]`` in ``video_size`` pixels: the previous level's refined tracks, or the initial
            tracks for the first level.
        occlusion_logits : torch.Tensor
            ``(N, F)`` initial occlusion logits (upstream restarts every level from the initial logits).
        expected_distance_logits : torch.Tensor
            ``(N, F)`` initial expected-distance logits.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``refined_tracks`` ``(N, F, 2)`` in ``video_size`` pixels, ``refined_occlusion_logits`` ``(N, F)`` and
            ``refined_expected_distance_logits`` ``(N, F)``.
        """
        grids = self.pyramid.grids(low_resolution_features, high_resolution_features)
        queries = self.pyramid.queries(low_resolution_query_features, high_resolution_query_features)
        to_initial = _scale(self.iteration.initial_resolution, self.video_size, tracks)
        points = tracks * to_initial
        occlusion = occlusion_logits
        expected_distance = expected_distance_logits
        mixer_features: torch.Tensor | None = None
        for _ in range(self.iteration_count):
            points, occlusion, expected_distance, mixer_features, _context = self.iteration(
                grids, queries, points, occlusion, expected_distance, mixer_features, None
            )
        return points * _scale(self.video_size, self.iteration.initial_resolution, tracks), occlusion, expected_distance


def _scale(target: tuple[int, int], source: tuple[int, int], like: torch.Tensor) -> torch.Tensor:
    return torch.tensor([target[1] / source[1], target[0] / source[0]], dtype=like.dtype, device=like.device)
