import torch
from torch import nn


class TemporalConvolution(nn.Module):
    """
    Causal depthwise convolution over time, applied one time step at a time.

    Parameters
    ----------
    width : int
        Number of channels.
    temporal_width : int
        Kernel size over time; the state keeps the last ``temporal_width - 1`` inputs.
    """

    def __init__(self, width: int, temporal_width: int) -> None:
        super().__init__()
        if temporal_width < 2:
            raise ValueError(f"temporal_width must be at least 2, got {temporal_width}.")
        self.w: nn.Parameter = nn.Parameter(torch.zeros(temporal_width, width))
        self.b: nn.Parameter = nn.Parameter(torch.zeros(width))

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Convolve one time step.

        Parameters
        ----------
        x : torch.Tensor
            Current input of shape ``(tokens, width)``.
        state : torch.Tensor
            Previous inputs of shape ``(tokens, temporal_width - 1, width)``, oldest first; zeros before the
            first step.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Output of shape ``(tokens, width)`` and the next state.
        """
        window = torch.cat([state, x.unsqueeze(1)], dim=1)
        y = (window * self.w.unsqueeze(0)).sum(1) + self.b
        return y, window[:, 1:]
