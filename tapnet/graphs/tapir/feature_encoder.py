from typing import ClassVar

import torch
from torch import nn

LOW_RESOLUTION_STRIDE = 8
HIGH_RESOLUTION_STRIDE = 4


class TapirFeatureEncoder(nn.Module):
    """
    Graph that turns frames of one feature level into L2-normalized TAPIR feature grids (upstream
    ``TAPIR.get_feature_grids`` for one resolution).

    Frames are independent, so the caller may encode a long video in chunks.

    Parameters
    ----------
    backbone : nn.Module
        Upstream ResNet (``TAPIR.resnet_torch``) returning a dict with ``resnet_unit_1`` and ``resnet_unit_3``.
    extra_convolutions : nn.Module | None
        Upstream ``ExtraConvs`` applied to the low-resolution features (BootsTAPIR), or ``None`` (TAPIR).
    """

    input_names: ClassVar[tuple[str, ...]] = ("frames",)
    output_names: ClassVar[tuple[str, ...]] = ("low_resolution_features", "high_resolution_features")
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {"frames": {0: "frame_count"}}

    def __init__(self, backbone: nn.Module, extra_convolutions: nn.Module | None) -> None:
        super().__init__()
        self.backbone: nn.Module = backbone
        self.extra_convolutions: nn.Module | None = extra_convolutions

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode frames.

        Parameters
        ----------
        frames : torch.Tensor
            ``(F, 3, h, w)`` float32 RGB in ``[-1, 1]`` at the level's resolution; ``h`` and ``w`` multiples of 8.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``low_resolution_features`` ``(F, h / 8, w / 8, 256)`` and ``high_resolution_features``
            ``(F, h / 4, w / 4, 128)``, channels last, unit L2 norm over channels.

        Raises
        ------
        ValueError
            If ``frames`` is not ``(F, 3, h, w)`` with ``h`` and ``w`` multiples of 8.
        """
        if frames.dim() != 4 or frames.shape[1] != 3:
            raise ValueError(f"frames must have shape (F, 3, h, w). got {tuple(frames.shape)}")
        if frames.shape[2] % LOW_RESOLUTION_STRIDE != 0 or frames.shape[3] % LOW_RESOLUTION_STRIDE != 0:
            raise ValueError(f"frame height and width must be multiples of 8. got {tuple(frames.shape)}")
        units: dict[str, torch.Tensor] = self.backbone(frames)
        low_resolution: torch.Tensor = units["resnet_unit_3"].permute(0, 2, 3, 1)
        high_resolution: torch.Tensor = units["resnet_unit_1"].permute(0, 2, 3, 1)
        if self.extra_convolutions is not None:
            low_resolution = self.extra_convolutions(low_resolution)
        return _normalize(low_resolution), _normalize(high_resolution)


def _normalize(features: torch.Tensor) -> torch.Tensor:
    squared_norm = torch.sum(torch.square(features), dim=-1, keepdim=True)
    return features / torch.sqrt(torch.clamp(squared_norm, min=1e-12))
