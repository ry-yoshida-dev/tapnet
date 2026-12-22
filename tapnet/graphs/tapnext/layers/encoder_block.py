import torch
from torch import nn

from tapnet.graphs.tapnext.layers.multi_head_self_attention import MultiHeadSelfAttention


class EncoderBlock(nn.Module):
    """
    Vision Transformer encoder block with the parameter layout of ``torchvision``'s ``EncoderBlock``.

    Parameters
    ----------
    width : int
        Model width.
    num_heads : int
        Number of attention heads.
    mlp_width : int
        Hidden width of the MLP.
    """

    def __init__(self, width: int, num_heads: int, mlp_width: int) -> None:
        super().__init__()
        self.ln_1: nn.LayerNorm = nn.LayerNorm(width, eps=1e-6)
        self.self_attention: MultiHeadSelfAttention = MultiHeadSelfAttention(width, num_heads)
        self.ln_2: nn.LayerNorm = nn.LayerNorm(width, eps=1e-6)
        # Indices 0 and 3 hold the weights, as in torchvision (index 2 was a dropout).
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(width, mlp_width), nn.GELU(), nn.Identity(), nn.Linear(mlp_width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the block to the tokens of one frame.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape ``(tokens, width)``.

        Returns
        -------
        torch.Tensor
            Tokens of shape ``(tokens, width)``.
        """
        attended = self.self_attention(self.ln_1(x)) + x
        output: torch.Tensor = self.mlp(self.ln_2(attended)) + attended
        return output
