from typing import ClassVar

import torch
import torch.nn.functional as functional
from torch import nn


class TapirQuerySampler(nn.Module):
    """
    Graph that samples the features of query points from the feature grids of one level (upstream
    ``TAPIR.get_query_features`` for one resolution).

    Upstream interpolates trilinearly in ``(t, y, x)``; for integer frame indices this equals bilinear sampling of
    the query's own frame, which is what this graph does (``t`` is rounded), with border padding.

    Parameters
    ----------
    video_size : tuple[int, int]
        ``(height, width)`` of the pixel space of ``query_points``.

    Raises
    ------
    ValueError
        If ``video_size`` is not positive.
    """

    input_names: ClassVar[tuple[str, ...]] = ("low_resolution_features", "high_resolution_features", "query_points")
    output_names: ClassVar[tuple[str, ...]] = ("low_resolution_query_features", "high_resolution_query_features")
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "low_resolution_features": {0: "frame_count"},
        "high_resolution_features": {0: "frame_count"},
        "query_points": {0: "query_count"},
    }

    def __init__(self, video_size: tuple[int, int]) -> None:
        if min(video_size) <= 0:
            raise ValueError(f"video_size must be positive. got {video_size}")
        super().__init__()
        self.video_size: tuple[int, int] = video_size

    def forward(
        self, low_resolution_features: torch.Tensor, high_resolution_features: torch.Tensor, query_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample query features.

        Parameters
        ----------
        low_resolution_features : torch.Tensor
            ``(F, h8, w8, 256)`` from :class:`TapirFeatureEncoder`.
        high_resolution_features : torch.Tensor
            ``(F, h4, w4, 128)`` from :class:`TapirFeatureEncoder`.
        query_points : torch.Tensor
            ``(N, 3)`` float32 ``[t, y, x]``: frame index in ``[0, F)`` and pixels of ``video_size``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``low_resolution_query_features`` ``(N, 256)`` and ``high_resolution_query_features`` ``(N, 128)``.

        Raises
        ------
        ValueError
            If ``query_points`` is not ``(N, 3)``.
        """
        if query_points.dim() != 2 or query_points.shape[1] != 3:
            raise ValueError(f"query_points must have shape (N, 3). got {tuple(query_points.shape)}")
        return (
            self._sample(low_resolution_features, query_points),
            self._sample(high_resolution_features, query_points),
        )

    def _sample(self, features: torch.Tensor, query_points: torch.Tensor) -> torch.Tensor:
        frame_count, height, width, _ = features.shape
        frame = torch.round(query_points[:, 0]).clamp(0, frame_count - 1)
        # Positions in feature pixels with border clamping, so that frames stacked along the rows cannot bleed into
        # each other: rows of frame t start at t * height.
        y = (query_points[:, 1] * height / self.video_size[0]).clamp(0.5, height - 0.5)
        x = (query_points[:, 2] * width / self.video_size[1]).clamp(0.5, width - 0.5)
        stacked = features.reshape(1, frame_count * height, width, -1).permute(0, 3, 1, 2)
        grid_y = 2 * (frame * height + y) / (frame_count * height) - 1
        grid_x = 2 * x / width - 1
        grid = torch.stack([grid_x, grid_y], dim=-1)[None, :, None, :]
        sampled = functional.grid_sample(stacked, grid, mode="bilinear", align_corners=False, padding_mode="border")
        return sampled[0, :, :, 0].transpose(0, 1)
