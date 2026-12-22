import torch
from torch import nn
from torch.nn import functional

from tapnet.graphs.tapnext.layers.block_diagonal_linear import BlockDiagonalLinear


class RealGatedLinearRecurrentUnit(nn.Module):
    """
    Real-Gated Linear Recurrent Unit (RG-LRU) of Griffin, applied one time step at a time.

    Parameters
    ----------
    width : int
        Number of channels.
    num_heads : int
        Number of blocks of the gate projections.
    """

    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        self.a_param: nn.Parameter = nn.Parameter(torch.zeros(width))
        self.input_gate: BlockDiagonalLinear = BlockDiagonalLinear(width, num_heads)
        self.a_gate: BlockDiagonalLinear = BlockDiagonalLinear(width, num_heads)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor, is_reset: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Advance the recurrence by one time step.

        Parameters
        ----------
        x : torch.Tensor
            Current input of shape ``(tokens, width)``.
        state : torch.Tensor
            Previous hidden state of shape ``(tokens, width)`` in ``float32``; zeros before the first step.
        is_reset : torch.Tensor
            0-d boolean, true on the first step of a sequence, where the input is not normalized.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Output of shape ``(tokens, width)`` in the dtype of ``x`` and the next ``float32`` state.
        """
        gate_x = torch.sigmoid(self.input_gate(x))
        gate_a = torch.sigmoid(self.a_gate(x))
        log_a = -8.0 * gate_a * functional.softplus(self.a_param)
        a = torch.exp(log_a)
        multiplier = torch.sqrt(1 - torch.exp(2 * log_a))
        multiplier = torch.where(is_reset, torch.ones_like(multiplier), multiplier)
        normalized_x = x * gate_x * multiplier.to(x.dtype)
        next_state = a.to(torch.float32) * state + normalized_x.to(torch.float32)
        return next_state.to(x.dtype), next_state
