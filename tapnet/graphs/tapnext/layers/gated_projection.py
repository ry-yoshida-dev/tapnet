import torch
from torch import nn


class GatedProjection(nn.Module):
    """
    Two parallel up-projections, stacked on a leading axis of size 2 (value to gate, value to multiply).

    Parameters
    ----------
    width : int
        Input size.
    expanded_width : int
        Output size of each projection.
    """

    def __init__(self, width: int, expanded_width: int) -> None:
        super().__init__()
        self.w: nn.Parameter = nn.Parameter(torch.zeros(2, width, expanded_width))
        self.b: nn.Parameter = nn.Parameter(torch.zeros(2, 1, 1, expanded_width))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Project the last axis twice.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(tokens, width)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The two projections, each of shape ``(tokens, expanded_width)``.
        """
        bias = self.b.reshape(2, 1, -1)
        projected = torch.einsum("td,cdD->ctD", x, self.w) + bias
        return projected[0], projected[1]
