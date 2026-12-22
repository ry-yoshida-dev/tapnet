from typing import ClassVar

import torch
from torch import nn

from tapnet.graphs.tapir.level_encoder import TapirLevelEncoder
from tapnet.graphs.tapir.query_sampler import TapirQuerySampler


class CausalTapirQueryEncoder(nn.Module):
    """
    Graph that computes the query features of online TAPIR at every level from the frames the queries lie on
    (upstream ``online_model_init``: ``get_feature_grids`` then ``get_query_features``).

    Parameters
    ----------
    level_encoder : TapirLevelEncoder
        Encoder of every level.
    sampler : TapirQuerySampler
        Query sampler in ``video_size`` pixels.
    """

    input_names: ClassVar[tuple[str, ...]] = ("frames", "query_points")
    output_names: ClassVar[tuple[str, ...]] = ("low_resolution_query_features", "high_resolution_query_features")
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "frames": {0: "frame_count"},
        "query_points": {0: "query_count"},
    }

    def __init__(self, level_encoder: TapirLevelEncoder, sampler: TapirQuerySampler) -> None:
        super().__init__()
        self.level_encoder: TapirLevelEncoder = level_encoder
        self.sampler: TapirQuerySampler = sampler

    def forward(self, frames: torch.Tensor, query_points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute query features.

        Parameters
        ----------
        frames : torch.Tensor
            ``(F, 3, H, W)`` float32 RGB in ``[-1, 1]`` at ``video_size``; in streaming, the current frame (F = 1).
        query_points : torch.Tensor
            ``(N, 3)`` float32 ``[t, y, x]``: index into ``frames`` and pixels of ``video_size``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``low_resolution_query_features`` ``(N, L, 256)`` and ``high_resolution_query_features``
            ``(N, L, 128)``, one entry per level of ``TapirConfig.level_resolutions``.
        """
        low: list[torch.Tensor] = []
        high: list[torch.Tensor] = []
        for low_resolution_features, high_resolution_features in self.level_encoder(frames):
            low_query, high_query = self.sampler(low_resolution_features, high_resolution_features, query_points)
            low.append(low_query)
            high.append(high_query)
        return torch.stack(low, dim=1), torch.stack(high, dim=1)
