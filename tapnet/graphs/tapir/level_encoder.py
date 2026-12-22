import torch
import torch.nn.functional as functional
from torch import nn

from tapnet.graphs.tapir.feature_encoder import TapirFeatureEncoder


class TapirLevelEncoder(nn.Module):
    """
    Encodes frames at every feature level of a configuration, resizing them as upstream
    ``TAPIR.get_feature_grids`` does (bilinear, ``align_corners=False``, no antialiasing) and encoding each run of
    equal consecutive resolutions once.

    Parameters
    ----------
    encoder : TapirFeatureEncoder
        Per-level encoder.
    level_resolutions : tuple[tuple[int, int], ...]
        ``(height, width)`` of every level, the initialization first.
    """

    def __init__(self, encoder: TapirFeatureEncoder, level_resolutions: tuple[tuple[int, int], ...]) -> None:
        super().__init__()
        self.encoder: TapirFeatureEncoder = encoder
        self.level_resolutions: tuple[tuple[int, int], ...] = level_resolutions

    def forward(self, frames: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Encode frames at every level.

        Parameters
        ----------
        frames : torch.Tensor
            ``(F, 3, H, W)`` float32 RGB in ``[-1, 1]``.

        Returns
        -------
        list[tuple[torch.Tensor, torch.Tensor]]
            Low- and high-resolution feature grids of every level.
        """
        levels: list[tuple[torch.Tensor, torch.Tensor]] = []
        previous: tuple[int, int] | None = None
        for resolution in self.level_resolutions:
            if resolution != previous:
                resized = (
                    frames
                    if tuple(frames.shape[2:]) == resolution
                    else functional.interpolate(frames, size=resolution, mode="bilinear", align_corners=False)
                )
                levels.append(self.encoder(resized))
            else:
                levels.append(levels[-1])
            previous = resolution
        return levels
