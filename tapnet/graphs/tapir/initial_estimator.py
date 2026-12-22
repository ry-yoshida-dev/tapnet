from typing import ClassVar

import torch
from torch import nn

from tapnet.graphs.tapir.cost_volume_tracker import TapirCostVolumeTracker


class TapirInitialEstimator(nn.Module):
    """
    Graph that estimates initial tracks over a whole video from a cost volume (the matching stage of upstream
    ``TAPIR.estimate_trajectories``), with each track pinned to its query on the query frame.

    Parameters
    ----------
    tracker : TapirCostVolumeTracker
        Cost-volume head of the checkpoint.
    video_size : tuple[int, int]
        ``(height, width)`` of the pixel space of queries and tracks.

    Raises
    ------
    ValueError
        If ``video_size`` is not positive.
    """

    input_names: ClassVar[tuple[str, ...]] = (
        "low_resolution_features",
        "low_resolution_query_features",
        "query_points",
    )
    output_names: ClassVar[tuple[str, ...]] = ("tracks", "occlusion_logits", "expected_distance_logits")
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "low_resolution_features": {0: "frame_count"},
        "low_resolution_query_features": {0: "query_count"},
        "query_points": {0: "query_count"},
    }

    def __init__(self, tracker: TapirCostVolumeTracker, video_size: tuple[int, int]) -> None:
        if min(video_size) <= 0:
            raise ValueError(f"video_size must be positive. got {video_size}")
        super().__init__()
        self.tracker: TapirCostVolumeTracker = tracker
        self.video_size: tuple[int, int] = video_size

    def forward(
        self,
        low_resolution_features: torch.Tensor,
        low_resolution_query_features: torch.Tensor,
        query_points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Estimate initial tracks.

        Parameters
        ----------
        low_resolution_features : torch.Tensor
            ``(F, h, w, 256)`` features of the initial level (frames resized to the initial resolution).
        low_resolution_query_features : torch.Tensor
            ``(N, 256)`` query features of the initial level.
        query_points : torch.Tensor
            ``(N, 3)`` float32 ``[t, y, x]`` in ``video_size`` pixels.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``tracks`` ``(N, F, 2)`` ``[x, y]`` in ``video_size`` pixels, ``occlusion_logits`` ``(N, F)`` and
            ``expected_distance_logits`` ``(N, F)``.
        """
        points, occlusion, expected_distance = self.tracker(low_resolution_features, low_resolution_query_features)
        initial_height, initial_width = self.tracker.initial_resolution
        video_height, video_width = self.video_size
        query_xy = torch.stack(
            [query_points[:, 2] * initial_width / video_width, query_points[:, 1] * initial_height / video_height],
            dim=-1,
        )
        frame_indices = torch.arange(points.shape[1], device=points.device, dtype=query_points.dtype)
        is_query_frame = torch.round(query_points[:, 0:1]) == frame_indices[None, :]
        points = torch.where(is_query_frame[:, :, None], query_xy[:, None, :], points)
        scale = torch.tensor(
            [video_width / initial_width, video_height / initial_height], dtype=points.dtype, device=points.device
        )
        return points * scale, occlusion, expected_distance
