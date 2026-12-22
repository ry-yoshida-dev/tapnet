import torch
from torch import nn


class RMSNorm(nn.Module):
    """
    Root-mean-square normalization with a zero-centered scale, as in Griffin.

    Parameters
    ----------
    width : int
        Size of the normalized (last) axis.
    eps : float
        Added to the mean square before the reciprocal square root.
    """

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        if width <= 0:
            raise ValueError(f"width must be positive, got {width}.")
        self.eps: float = eps
        self.scale: nn.Parameter = nn.Parameter(torch.zeros(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize the last axis.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(..., width)``.

        Returns
        -------
        torch.Tensor
            Normalized input of the same shape.
        """
        variance = torch.mean(torch.square(x), dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * (self.scale + 1)
