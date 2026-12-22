import torch
from torch import nn


class BlockDiagonalLinear(nn.Module):
    """
    Linear layer whose weight is block-diagonal, one block per head.

    Parameters
    ----------
    width : int
        Input and output size.
    num_blocks : int
        Number of diagonal blocks; must divide ``width``.
    """

    def __init__(self, width: int, num_blocks: int) -> None:
        super().__init__()
        if num_blocks <= 0 or width % num_blocks != 0:
            raise ValueError(f"num_blocks ({num_blocks}) must be positive and divide width ({width}).")
        self.num_blocks: int = num_blocks
        block_width = width // num_blocks
        self.w: nn.Parameter = nn.Parameter(torch.zeros(num_blocks, block_width, block_width))
        self.b: nn.Parameter = nn.Parameter(torch.zeros(num_blocks, block_width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the layer to the last axis.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(..., width)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(..., width)``.
        """
        blocks = x.reshape(*x.shape[:-1], self.num_blocks, -1)
        y = torch.einsum("...hi,hij->...hj", blocks, self.w) + self.b
        return y.reshape(x.shape)
