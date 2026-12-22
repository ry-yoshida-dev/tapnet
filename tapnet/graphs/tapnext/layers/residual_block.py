import torch
from torch import nn

from tapnet.graphs.tapnext.layers.gated_mlp_block import GatedMlpBlock
from tapnet.graphs.tapnext.layers.recurrent_block import RecurrentBlock
from tapnet.graphs.tapnext.layers.rms_norm import RMSNorm


class ResidualBlock(nn.Module):
    """
    Griffin residual block: a pre-normalized recurrent block and a pre-normalized gated MLP.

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
        self.temporal_pre_norm: RMSNorm = RMSNorm(width)
        self.recurrent_block: RecurrentBlock = RecurrentBlock(width, num_heads, lru_width, temporal_width)
        self.channel_pre_norm: RMSNorm = RMSNorm(width)
        self.mlp_block: GatedMlpBlock = GatedMlpBlock(width, width * 4)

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
        recurrent, next_recurrent_state, next_convolution_state = self.recurrent_block(
            self.temporal_pre_norm(x), recurrent_state, convolution_state, is_reset
        )
        residual = recurrent + x
        output: torch.Tensor = self.mlp_block(self.channel_pre_norm(residual)) + residual
        return output, next_recurrent_state, next_convolution_state
