import torch
from torch import nn
from torch.nn import functional

from tapnet.graphs.tapnext.layers.real_gated_linear_recurrent_unit import RealGatedLinearRecurrentUnit
from tapnet.graphs.tapnext.layers.temporal_convolution import TemporalConvolution


class RecurrentBlock(nn.Module):
    """
    Griffin recurrent block: a gated branch and a temporal convolution followed by an RG-LRU.

    Parameters
    ----------
    width : int
        Model width.
    num_heads : int
        Number of blocks of the RG-LRU gates.
    lru_width : int
        Width of the recurrence.
    temporal_width : int
        Kernel size of the temporal convolution.
    """

    def __init__(self, width: int, num_heads: int, lru_width: int, temporal_width: int) -> None:
        super().__init__()
        self.linear_y: nn.Linear = nn.Linear(width, lru_width)
        self.linear_x: nn.Linear = nn.Linear(width, lru_width)
        self.linear_out: nn.Linear = nn.Linear(lru_width, width)
        self.conv_1d: TemporalConvolution = TemporalConvolution(lru_width, temporal_width)
        self.rg_lru: RealGatedLinearRecurrentUnit = RealGatedLinearRecurrentUnit(lru_width, num_heads)

    def forward(
        self,
        x: torch.Tensor,
        recurrent_state: torch.Tensor,
        convolution_state: torch.Tensor,
        is_reset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Process one time step.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(tokens, width)``.
        recurrent_state : torch.Tensor
            RG-LRU state of shape ``(tokens, lru_width)``.
        convolution_state : torch.Tensor
            Temporal convolution state of shape ``(tokens, temporal_width - 1, lru_width)``.
        is_reset : torch.Tensor
            0-d boolean, true on the first step.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Output of shape ``(tokens, width)``, next RG-LRU state and next convolution state.
        """
        gate = functional.gelu(self.linear_y(x), approximate="tanh")
        projected: torch.Tensor = self.linear_x(x)
        convolved, next_convolution_state = self.conv_1d(projected, convolution_state)
        recurrent, next_recurrent_state = self.rg_lru(convolved, recurrent_state, is_reset)
        output: torch.Tensor = self.linear_out(recurrent * gate)
        return output, next_recurrent_state, next_convolution_state
