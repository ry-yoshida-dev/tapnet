import torch
import torch.nn.functional as functional
from torch import nn

_SOFT_ARGMAX_RADIUS = 5.0


class TapirCostVolumeTracker(nn.Module):
    """
    Initial TAPIR tracks from a cost volume (upstream ``TAPIR.tracks_from_cost_volume`` for one video), without the
    query-frame constraint. Positions are pixels of the initial resolution.

    Parameters
    ----------
    cost_volume_modules : nn.Module
        Upstream ``TAPIR.torch_cost_volume_track_mods`` (``hid1`` to ``hid4`` and ``occ_out``).
    initial_resolution : tuple[int, int]
        ``(height, width)`` of the initialization.
    softmax_temperature : float
        Temperature of the heatmap softmax (upstream 20).
    """

    def __init__(
        self, cost_volume_modules: nn.Module, initial_resolution: tuple[int, int], softmax_temperature: float
    ) -> None:
        super().__init__()
        self.hidden_1: nn.Module = cost_volume_modules.get_submodule("hid1")
        self.hidden_2: nn.Module = cost_volume_modules.get_submodule("hid2")
        self.hidden_3: nn.Module = cost_volume_modules.get_submodule("hid3")
        self.hidden_4: nn.Module = cost_volume_modules.get_submodule("hid4")
        self.occlusion_output: nn.Module = cost_volume_modules.get_submodule("occ_out")
        self.initial_resolution: tuple[int, int] = initial_resolution
        self.softmax_temperature: float = softmax_temperature

    def forward(
        self, low_resolution_features: torch.Tensor, low_resolution_query_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Estimate initial tracks.

        Parameters
        ----------
        low_resolution_features : torch.Tensor
            ``(F, h, w, 256)`` features at the initial resolution.
        low_resolution_query_features : torch.Tensor
            ``(N, 256)`` query features of the initial level.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Tracks ``(N, F, 2)`` as ``[x, y]`` in initial-resolution pixels, occlusion logits ``(N, F)`` and
            expected-distance logits ``(N, F)``.
        """
        frame_count, height, width, _ = low_resolution_features.shape
        query_count = low_resolution_query_features.shape[0]
        cost_volume = torch.einsum("nc,thwc->tnhw", low_resolution_query_features, low_resolution_features)
        cost_volume = cost_volume.reshape(frame_count * query_count, 1, height, width)
        occlusion = functional.relu(self.hidden_1(cost_volume))
        heatmap_logits: torch.Tensor = self.hidden_2(occlusion)
        heatmap_logits = heatmap_logits.reshape(frame_count, query_count, height * width).transpose(0, 1)
        heatmaps = functional.softmax(heatmap_logits * self.softmax_temperature, dim=-1)
        points = self._soft_argmax(heatmaps, height, width)
        scale = torch.tensor(
            [self.initial_resolution[1] / width, self.initial_resolution[0] / height],
            dtype=points.dtype,
            device=points.device,
        )
        points = points * scale

        occlusion = functional.relu(self.hidden_3(functional.pad(occlusion, (0, 2, 0, 2))))
        occlusion = functional.relu(self.hidden_4(torch.mean(occlusion, dim=(-1, -2))))
        logits: torch.Tensor = self.occlusion_output(occlusion)
        logits = logits.reshape(frame_count, query_count, 2).transpose(0, 1)
        return points, logits[..., 0], logits[..., 1]

    @staticmethod
    def _soft_argmax(heatmaps: torch.Tensor, height: int, width: int) -> torch.Tensor:
        # Upstream soft_argmax_heatmap_batched: a softmax-weighted mean of the cell centers within a radius of the
        # argmax, in feature pixels with centers at +0.5.
        rows, columns = torch.meshgrid(
            torch.arange(height, device=heatmaps.device, dtype=heatmaps.dtype),
            torch.arange(width, device=heatmaps.device, dtype=heatmaps.dtype),
            indexing="ij",
        )
        centers = torch.stack([columns + 0.5, rows + 0.5], dim=-1).reshape(height * width, 2)
        argmax_centers = centers[torch.argmax(heatmaps, dim=-1)]
        squared_distance = torch.sum(torch.square(centers - argmax_centers[:, :, None, :]), dim=-1)
        weights = heatmaps * (squared_distance < _SOFT_ARGMAX_RADIUS**2).to(heatmaps.dtype)
        weighted_sum = torch.einsum("nfk,kc->nfc", weights, centers)
        return weighted_sum / torch.clamp(torch.sum(weights, dim=-1, keepdim=True), min=1e-12)
