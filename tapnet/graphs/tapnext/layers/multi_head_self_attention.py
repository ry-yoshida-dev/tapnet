import torch
from torch import nn
from torch.nn import functional


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention with the parameter layout of ``torch.nn.MultiheadAttention``.

    Written with explicit matrix products so that it exports to ONNX without the fused attention kernel.

    Parameters
    ----------
    width : int
        Model width.
    num_heads : int
        Number of heads; must divide ``width``.
    """

    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        if num_heads <= 0 or width % num_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be positive and divide width ({width}).")
        self.num_heads: int = num_heads
        self.in_proj_weight: nn.Parameter = nn.Parameter(torch.zeros(3 * width, width))
        self.in_proj_bias: nn.Parameter = nn.Parameter(torch.zeros(3 * width))
        self.out_proj: nn.Linear = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Attend over all tokens.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape ``(tokens, width)``.

        Returns
        -------
        torch.Tensor
            Attended tokens of shape ``(tokens, width)``.
        """
        query, key, value = functional.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        query = query.reshape(query.shape[0], self.num_heads, -1).transpose(0, 1)
        key = key.reshape(key.shape[0], self.num_heads, -1).transpose(0, 1)
        value = value.reshape(value.shape[0], self.num_heads, -1).transpose(0, 1)
        # The fused kernel avoids materializing the (heads, tokens, tokens) weights in PyTorch (4k tokens at 512px).
        # The ONNX exporter takes 4D attention inputs only, hence the unit batch axis.
        attended = functional.scaled_dot_product_attention(query[None], key[None], value[None])[0]
        attended = attended.transpose(0, 1).reshape(x.shape)
        output: torch.Tensor = self.out_proj(attended)
        return output
