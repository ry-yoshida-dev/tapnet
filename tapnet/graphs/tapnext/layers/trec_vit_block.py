import torch
from torch import nn

from tapnet.graphs.tapnext.layers.encoder_block import EncoderBlock
from tapnet.graphs.tapnext.layers.residual_block import ResidualBlock


class TRecViTBlock(nn.Module):
    """
    TRecViT block (https://arxiv.org/abs/2412.14294): a recurrence over time per token, then attention over the
    tokens of the frame.

    Parameters
    ----------
    width : int
        Model width.
    num_heads : int
        Number of attention heads and of RG-LRU gate blocks.
    lru_width : int
        Width of the recurrence.
    temporal_width : int
        Kernel size of the temporal convolution.
    """

    def __init__(self, width: int, num_heads: int, lru_width: int, temporal_width: int) -> None:
        super().__init__()
        self.ssm_block: ResidualBlock = ResidualBlock(width, num_heads, lru_width, temporal_width)
        self.vit_block: EncoderBlock = EncoderBlock(width, num_heads, width * 4)

    def forward(
        self,
        x: torch.Tensor,
        recurrent_state: torch.Tensor,
        convolution_state: torch.Tensor,
        is_reset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Process the tokens of one frame.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape ``(tokens, width)``.
        recurrent_state : torch.Tensor
            RG-LRU state of shape ``(tokens, lru_width)``.
        convolution_state : torch.Tensor
            Temporal convolution state of shape ``(tokens, temporal_width - 1, lru_width)``.
        is_reset : torch.Tensor
            0-d boolean, true on the first frame.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Tokens of shape ``(tokens, width)``, next RG-LRU state and next convolution state.
        """
        recurrent, next_recurrent_state, next_convolution_state = self.ssm_block(
            x, recurrent_state, convolution_state, is_reset
        )
        output: torch.Tensor = self.vit_block(recurrent)
        return output, next_recurrent_state, next_convolution_state
