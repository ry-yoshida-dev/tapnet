from pathlib import Path
from typing import cast

import torch
from torch import nn

from tapnet.torch import tapir_model

_MIXER_BASE_INPUT = 4 + 128 + 256
_NEIGHBORHOOD_SIZE = 49


class TapirModelLoading:
    """Builds upstream ``TAPIR`` models whose architecture matches a checkpoint."""

    @staticmethod
    def read_state_dict(path: Path) -> dict[str, torch.Tensor]:
        """
        Read a checkpoint.

        Parameters
        ----------
        path : Path
            State dict of upstream ``TAPIR``.

        Returns
        -------
        dict[str, torch.Tensor]
            The tensors by name.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file holds no state dict.
        """
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        loaded: object = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise ValueError(f"checkpoint {path} does not hold a state dict")
        return {
            str(name): tensor
            for name, tensor in cast("dict[object, object]", loaded).items()
            if isinstance(tensor, torch.Tensor)
        }

    @staticmethod
    def build(state_dict: dict[str, torch.Tensor], is_causal: bool) -> nn.Module:
        """
        Build and load the upstream model, inferring the pyramid level and the extra convolutions from the weights.

        Parameters
        ----------
        state_dict : dict[str, torch.Tensor]
            Checkpoint tensors.
        is_causal : bool
            Whether the mixer uses causal convolutions (online checkpoints); the weights cannot tell.

        Returns
        -------
        nn.Module
            Upstream ``TAPIR`` in evaluation mode.

        Raises
        ------
        ValueError
            If the mixer input width does not match any pyramid level.
        """
        mixer_input = state_dict["torch_pips_mixer.linear.weight"].shape[1]
        pyramid_level, remainder = divmod(mixer_input - _MIXER_BASE_INPUT, _NEIGHBORHOOD_SIZE)
        pyramid_level -= 2
        if remainder != 0 or pyramid_level < 0:
            raise ValueError(f"unexpected mixer input width {mixer_input}")
        is_extra_convolutions = any(name.startswith("extra_convs.") for name in state_dict)
        model: nn.Module = tapir_model.TAPIR(
            pyramid_level=pyramid_level, extra_convs=is_extra_convolutions, use_casual_conv=is_causal
        )
        model.load_state_dict(state_dict)
        return model.eval()
