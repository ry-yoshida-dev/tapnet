from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional


class TapNextCertainty(nn.Module):
    """
    Stateless graph for the certainty of TAPNext positions: the coordinate-head probability mass near the track.

    Reproduces upstream ``tapnet.tapnext.tapnext_torch_utils.tracker_certainty`` without ``vmap``, including its
    indexing: the probability of window cell ``(i, j)`` (y bin ``i``, x bin ``j``) is counted when
    ``(y_window[j] - y) ** 2 + (x_window[i] - x) ** 2 <= radius ** 2``. Works on any leading shape, so it can run
    per frame or on a whole track.

    Inputs (:attr:`input_names`): ``tracks`` ``(..., 2)`` ``[y, x]`` and ``track_logits``
    ``(..., 2 * num_coordinate_bins)`` from :class:`~tapnet.graphs.tapnext.TapNextStep`. Output
    (:attr:`output_names`): ``certainty`` ``(...)`` in ``[0, 1]``.

    Parameters
    ----------
    radius : int
        Radius in pixels of the coordinate space within which probability counts; upstream evaluates with 8.
    window_radius : int
        Half size of the per-axis window of bins gathered around the track; upstream always uses 8, whatever
        ``radius`` is.
    """

    input_names: ClassVar[tuple[str, ...]] = ("tracks", "track_logits")
    output_names: ClassVar[tuple[str, ...]] = ("certainty",)
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "tracks": {0: "query_count"},
        "track_logits": {0: "query_count"},
    }

    def __init__(self, radius: int = 8, window_radius: int = 8) -> None:
        super().__init__()
        if radius <= 0 or window_radius <= 0:
            raise ValueError(f"radius ({radius}) and window_radius ({window_radius}) must be positive.")
        self.radius: int = radius
        self.window_radius: int = window_radius

    def forward(self, tracks: torch.Tensor, track_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute the certainty of each position.

        Parameters
        ----------
        tracks : torch.Tensor
            Positions ``(..., 2)`` as ``[y, x]``.
        track_logits : torch.Tensor
            Coordinate logits ``(..., 2 * num_coordinate_bins)``, y bins then x bins.

        Returns
        -------
        torch.Tensor
            Certainty of shape ``tracks.shape[:-1]``.
        """
        leading_shape = tracks.shape[:-1]
        points = tracks.reshape(-1, 2)
        logits_y, logits_x = track_logits.reshape(points.shape[0], -1).chunk(2, dim=-1)
        probabilities_y, window_y = self._window(points[:, 0:1], functional.softmax(logits_y, dim=-1))
        probabilities_x, window_x = self._window(points[:, 1:2], functional.softmax(logits_x, dim=-1))
        probabilities = probabilities_y[:, :, None] * probabilities_x[:, None, :]
        squared_distance = torch.square(window_y[:, None, :] - points[:, 0:1, None]) + torch.square(
            window_x[:, :, None] - points[:, 1:2, None]
        )
        is_inside = squared_distance <= self.radius**2 + 1e-8
        certainty = (probabilities * is_inside.to(probabilities.dtype)).sum(dim=(1, 2))
        return certainty.reshape(leading_shape)

    def _window(self, coordinate: torch.Tensor, probabilities: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_bins = probabilities.shape[1]
        start = torch.floor(coordinate - self.window_radius - 0.5).to(torch.int64).clamp(min=0)
        indices = start + torch.arange(2 * self.window_radius + 1, device=probabilities.device)
        # Windows running past the last bin are shifted back inside, as upstream does to match JAX.
        shift = (indices.max(dim=1, keepdim=True).values - num_bins + 1).clamp(min=0)
        indices = indices - shift
        return probabilities.gather(1, indices), indices.to(probabilities.dtype) + 0.5
