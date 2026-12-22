import torch
from torch import nn
from torch.nn import functional

from tapnet.graphs.tapnext.layers.gated_projection import GatedProjection


class GatedMlpBlock(nn.Module):
    """
    Feed-forward block with a GELU-gated hidden layer, as in Griffin.

    Parameters
    ----------
    width : int
        Model width.
    expanded_width : int
        Hidden width.
    """

    def __init__(self, width: int, expanded_width: int) -> None:
        super().__init__()
        self.ffw_up: GatedProjection = GatedProjection(width, expanded_width)
        self.ffw_down: nn.Linear = nn.Linear(expanded_width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(tokens, width)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(tokens, width)``.
        """
        gate, value = self.ffw_up(x)
        output: torch.Tensor = self.ffw_down(functional.gelu(gate, approximate="tanh") * value)
        return output
