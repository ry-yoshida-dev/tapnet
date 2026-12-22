import math
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from tapnet.graphs.tapnext.config import TapNextConfig
from tapnet.graphs.tapnext.layers import TRecViTBlock

_SOFT_ARGMAX_RADIUS = 20
_SOFTMAX_TEMPERATURE = 0.5
_HEAD_WIDTH = 256
_LIGHTNING_PREFIX = "tapnext."


class TapNextNetwork(nn.Module):
    """
    Weights and per-frame building blocks of TAPNext, BootsTAPNext and TAPNext++.

    Parameter and buffer names equal those of upstream ``tapnet.tapnext.tapnext_torch.TAPNext``, so its checkpoints
    load unchanged. The network itself has no ``forward``; run it through
    :class:`~tapnet.graphs.tapnext.TapNextStep`.

    Parameters
    ----------
    config : TapNextConfig
        Architecture.
    """

    def __init__(self, config: TapNextConfig) -> None:
        super().__init__()
        self.config: TapNextConfig = config
        width = config.width
        rows, columns = config.patch_grid_size
        self.lin_proj: nn.Conv2d = nn.Conv2d(3, width, kernel_size=config.patch_size, stride=config.patch_size)
        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                TRecViTBlock(width, config.num_heads, config.lru_width, config.temporal_width)
                for _ in range(config.depth)
            ]
        )
        self.encoder_norm: nn.LayerNorm = nn.LayerNorm(width)
        self.mask_token: nn.Parameter = nn.Parameter(torch.zeros(1, 1, 1, width))
        self.unknown_token: nn.Parameter = nn.Parameter(torch.zeros(1, 1, width))
        self.point_query_token: nn.Parameter = nn.Parameter(torch.zeros(1, 1, 1, width))
        self.image_pos_emb: nn.Parameter = nn.Parameter(torch.zeros(1, rows * columns, width))
        self.query_pos_embed: torch.Tensor
        self.register_buffer("query_pos_embed", _sine_cosine_embedding(config.image_size, width))
        self.visible_head: nn.Sequential = _head(width, 1)
        self.coordinate_head: nn.Sequential = _head(width, 2 * config.num_coordinate_bins)

    @classmethod
    def from_checkpoint(cls, path: Path, config: TapNextConfig | None = None) -> "TapNextNetwork":
        """
        Load an upstream PyTorch checkpoint onto the CPU, in evaluation mode.

        Accepts a plain state dict (``bootstapnext.pth``), a ``{"state_dict": ...}`` wrapper and the ``tapnext.``
        key prefix of PyTorch Lightning (``tapnextpp_ckpt.pt``, ``tapnextpp_512.ckpt``).

        Parameters
        ----------
        path : Path
            Checkpoint file.
        config : TapNextConfig | None
            Architecture; the default matches every released checkpoint.

        Returns
        -------
        TapNextNetwork
            The loaded network.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file does not hold a state dict.
        """
        if not path.is_file():
            raise FileNotFoundError(f"No checkpoint at {path}.")
        loaded: object = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict) and "state_dict" in loaded:
            loaded = cast(dict[str, object], loaded)["state_dict"]
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} does not hold a state dict.")
        state_dict = {
            str(key).removeprefix(_LIGHTNING_PREFIX): value
            for key, value in cast(dict[str, object], loaded).items()
            if isinstance(value, torch.Tensor)
        }
        network = cls(config or TapNextConfig())
        network.load_state_dict(state_dict)
        return network.eval()

    def block(self, index: int) -> TRecViTBlock:
        """
        Return one TRecViT block.

        Parameters
        ----------
        index : int
            Block index in ``[0, depth)``.

        Returns
        -------
        TRecViTBlock
            The block.
        """
        return cast(TRecViTBlock, self.blocks[index])

    def video_position_embedding(self, rows: int, columns: int) -> torch.Tensor:
        """
        Return the image position embedding for a patch grid, bicubically resized when it differs from training.

        Parameters
        ----------
        rows : int
            Patch rows of the frame.
        columns : int
            Patch columns of the frame.

        Returns
        -------
        torch.Tensor
            Embedding of shape ``(rows * columns, width)``.

        Raises
        ------
        ValueError
            If the embedding must be resized but its training grid is not square.
        """
        num_native_tokens = self.image_pos_emb.shape[1]
        if rows * columns == num_native_tokens:
            return self.image_pos_emb[0]
        native_size = math.isqrt(num_native_tokens)
        if native_size * native_size != num_native_tokens:
            raise ValueError(f"Cannot resize a non-square position embedding of {num_native_tokens} tokens.")
        grid = self.image_pos_emb.reshape(1, native_size, native_size, -1).permute(0, 3, 1, 2)
        resized = functional.interpolate(grid.float(), size=(rows, columns), mode="bicubic", align_corners=False)
        return resized.permute(0, 2, 3, 1).reshape(rows * columns, -1).to(self.image_pos_emb.dtype)

    def embed_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """
        Turn a frame into patch tokens, row-major.

        Parameters
        ----------
        frame : torch.Tensor
            Frame of shape ``(3, height, width)`` in ``[-1, 1]``.

        Returns
        -------
        torch.Tensor
            Tokens of shape ``(rows * columns, width)``.
        """
        patches: torch.Tensor = self.lin_proj(frame.unsqueeze(0))
        rows, columns = patches.shape[2], patches.shape[3]
        tokens = patches.flatten(2)[0].transpose(0, 1)
        return tokens + self.video_position_embedding(rows, columns)

    def embed_queries(self, query_points: torch.Tensor, frame_index: torch.Tensor) -> torch.Tensor:
        """
        Build the query tokens of one frame.

        A query gets its point token (learned token plus the sine-cosine embedding of its position) on its own
        frame, the unknown token on earlier frames and the mask token on later frames.

        Parameters
        ----------
        query_points : torch.Tensor
            Queries of shape ``(queries, 3)`` as ``[t, y, x]``: absolute frame index and pixel position in
            ``image_size`` space.
        frame_index : torch.Tensor
            0-d integer index of the current frame.

        Returns
        -------
        torch.Tensor
            Tokens of shape ``(queries, width)``.
        """
        height, width = self.config.image_size
        embedding = self.query_pos_embed.reshape(1, height, width, -1).permute(0, 3, 2, 1)
        size = torch.tensor(self.config.image_size, dtype=query_points.dtype, device=query_points.device)
        grid = (query_points[:, 1:] / size * 2 - 1).reshape(1, 1, -1, 2)
        sampled = functional.grid_sample(embedding, grid, align_corners=False)[0, :, 0].transpose(0, 1)
        point_tokens = self.point_query_token.reshape(1, -1) + sampled
        relative_time = query_points[:, :1] - frame_index.to(query_points.dtype)
        tokens = torch.where(relative_time == 0, point_tokens, self.mask_token.reshape(1, -1))
        return torch.where(relative_time > 0, self.unknown_token.reshape(1, -1), tokens)

    def predict(self, query_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decode positions and visibility from normalized query tokens.

        Parameters
        ----------
        query_tokens : torch.Tensor
            Tokens of shape ``(queries, width)`` after the encoder norm.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Tracks ``(queries, 2)`` as ``[y, x]``, coordinate logits ``(queries, 2 * num_coordinate_bins)`` (y bins
            then x bins) and visibility logits ``(queries,)``.
        """
        track_logits: torch.Tensor = self.coordinate_head(query_tokens.float())
        logits_y, logits_x = track_logits.chunk(2, dim=-1)
        index = torch.arange(logits_y.shape[-1], device=track_logits.device, dtype=track_logits.dtype)
        tracks = torch.stack([_windowed_soft_argmax(logits_y, index), _windowed_soft_argmax(logits_x, index)], dim=-1)
        visible_logits: torch.Tensor = self.visible_head(query_tokens)
        return tracks + 0.5, track_logits, visible_logits[:, 0]


def _windowed_soft_argmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    argmax = logits.argmax(dim=-1, keepdim=True).to(index.dtype)
    mask = (torch.abs(argmax - index) <= _SOFT_ARGMAX_RADIUS).to(logits.dtype)
    probabilities = functional.softmax(logits * _SOFTMAX_TEMPERATURE, dim=-1) * mask
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    return torch.sum(probabilities * index, dim=-1)


def _head(width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, _HEAD_WIDTH),
        nn.LayerNorm(_HEAD_WIDTH),
        nn.GELU(),
        nn.Linear(_HEAD_WIDTH, _HEAD_WIDTH),
        nn.LayerNorm(_HEAD_WIDTH),
        nn.GELU(),
        nn.Linear(_HEAD_WIDTH, outputs),
    )


def _sine_cosine_embedding(image_size: tuple[int, int], width: int, temperature: float = 10_000.0) -> torch.Tensor:
    # Computed in float64 with NumPy, then cast, exactly as upstream (MoCo v3 layout).
    y, x = np.mgrid[: image_size[0], : image_size[1]]
    omega = 1.0 / (temperature ** (np.arange(width // 4) / (width // 4 - 1)))
    y_angles = np.einsum("m,d->md", y.flatten(), omega)
    x_angles = np.einsum("m,d->md", x.flatten(), omega)
    embedding = np.concatenate([np.sin(x_angles), np.cos(x_angles), np.sin(y_angles), np.cos(y_angles)], axis=1)
    return torch.from_numpy(embedding.astype(np.float32))[None]
