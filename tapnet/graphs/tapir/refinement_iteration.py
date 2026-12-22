import torch
import torch.nn.functional as functional
from torch import nn

HIGH_RESOLUTION_DIMENSION = 128
_NEIGHBORHOOD_RADIUS = 3

CausalContext = dict[str, torch.Tensor]


class TapirRefinementIteration(nn.Module):
    """
    One PIPs refinement iteration of TAPIR (upstream ``TAPIR.refine_pips``) for one video, on initial-resolution
    pixel positions.

    Parameters
    ----------
    mixer : nn.Module
        Upstream ``PIPSMLPMixer`` (``TAPIR.torch_pips_mixer``), causal or not.
    initial_resolution : tuple[int, int]
        ``(height, width)`` of the position space.
    """

    def __init__(self, mixer: nn.Module, initial_resolution: tuple[int, int]) -> None:
        super().__init__()
        self.mixer: nn.Module = mixer
        self.initial_resolution: tuple[int, int] = initial_resolution

    def forward(
        self,
        pyramid: list[torch.Tensor],
        queries: list[torch.Tensor],
        tracks: torch.Tensor,
        occlusion_logits: torch.Tensor,
        expected_distance_logits: torch.Tensor,
        mixer_features: torch.Tensor | None,
        causal_context: CausalContext | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, CausalContext]:
        """
        Refine tracks once.

        Parameters
        ----------
        pyramid : list[torch.Tensor]
            Feature grids ``(F, h, w, C)``: high-resolution, low-resolution, then average-pooled low-resolution ones.
        queries : list[torch.Tensor]
            Query features ``(N, C)`` matching ``pyramid``.
        tracks : torch.Tensor
            ``(N, F, 2)`` ``[x, y]`` in initial-resolution pixels.
        occlusion_logits : torch.Tensor
            ``(N, F)``.
        expected_distance_logits : torch.Tensor
            ``(N, F)``.
        mixer_features : torch.Tensor | None
            ``(N, F, 384)`` features of the previous iteration of this level, or ``None`` on its first iteration.
        causal_context : CausalContext | None
            Upstream causal context of this iteration (``block_{i}_causal_{1,2}`` of shape ``(N, 2, C)``), or
            ``None`` for offline tracking.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, CausalContext]
            Refined tracks, occlusion logits, expected-distance logits, mixer features and the next causal context
            (empty for offline tracking).
        """
        initial_height, initial_width = self.initial_resolution
        high_resolution_grid = pyramid[0]
        resized_height = high_resolution_grid.shape[1] * 4
        resized_width = high_resolution_grid.shape[2] * 4
        correlations: list[torch.Tensor] = []
        for level, (query, grid) in enumerate(zip(queries, pyramid, strict=True)):
            neighborhood = _sample_neighborhoods(grid, tracks, self.initial_resolution)
            if mixer_features is None:
                correlations.append(torch.einsum("nfsc,nc->nfs", neighborhood, query))
            else:
                last_query = (
                    mixer_features[..., :HIGH_RESOLUTION_DIMENSION]
                    if level == 0
                    else mixer_features[..., HIGH_RESOLUTION_DIMENSION:]
                )
                correlations.append(torch.einsum("nfsc,nfc->nfs", neighborhood, last_query))
        frame_count = tracks.shape[1]
        features = (
            torch.cat([queries[0], queries[1]], dim=-1)[:, None, :].expand(-1, frame_count, -1)
            if mixer_features is None
            else mixer_features
        )
        mixer_input = torch.cat(
            [
                torch.zeros_like(tracks),
                occlusion_logits[..., None],
                expected_distance_logits[..., None],
                features,
                torch.cat(correlations, dim=-1),
            ],
            dim=-1,
        )
        result, next_context = self.mixer(mixer_input.float(), causal_context, causal_context is not None)
        scale = torch.tensor(
            [initial_width / resized_width, initial_height / resized_height], dtype=tracks.dtype, device=tracks.device
        )
        return (
            result[..., :2] * scale + tracks,
            result[..., 2] + occlusion_logits,
            result[..., 3] + expected_distance_logits,
            result[..., 4:] + features,
            next_context,
        )


def _sample_neighborhoods(
    grid: torch.Tensor, tracks: torch.Tensor, initial_resolution: tuple[int, int]
) -> torch.Tensor:
    # Upstream map_coordinates_2d with a 7x7 window of feature pixels around each track, zero padding. Upstream
    # normalizes both axes by the grid height, which is kept for identical results on non-square grids.
    _, height, width, _ = grid.shape
    initial_height, initial_width = initial_resolution
    scale = torch.tensor([width / initial_width, height / initial_height], dtype=tracks.dtype, device=tracks.device)
    centers_yx = torch.flip(tracks * scale, dims=(-1,))
    offsets = torch.arange(-_NEIGHBORHOOD_RADIUS, _NEIGHBORHOOD_RADIUS + 1, device=tracks.device, dtype=tracks.dtype)
    offset_y, offset_x = torch.meshgrid(offsets, offsets, indexing="ij")
    window = torch.stack([offset_y, offset_x], dim=-1).reshape(-1, 2)
    positions_yx = centers_yx[:, :, None, :] + window
    normalized_xy = torch.flip(2 * (positions_yx / height) - 1, dims=(-1,)).float()
    sampled = functional.grid_sample(
        grid.permute(0, 3, 1, 2),
        normalized_xy.permute(1, 0, 2, 3),
        mode="bilinear",
        align_corners=False,
        padding_mode="zeros",
    )
    return sampled.permute(2, 0, 3, 1)
