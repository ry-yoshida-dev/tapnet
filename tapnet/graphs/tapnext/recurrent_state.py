from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TapNextRecurrentState:
    """
    Recurrent state of every TRecViT block, carried from one frame to the next, tokens first.

    Video tokens (one per patch, row-major) and query tokens (one per query, in query order) are kept apart so that
    the query axis can grow or shrink. All four tensors are zeros before the first frame.

    Parameters
    ----------
    video_recurrent_state : torch.Tensor
        RG-LRU states of the video tokens, ``(patches, depth, lru_width)``, ``float32``.
    video_convolution_state : torch.Tensor
        Last ``temporal_width - 1`` temporal convolution inputs of the video tokens,
        ``(patches, depth, temporal_width - 1, lru_width)``, oldest first.
    query_recurrent_state : torch.Tensor
        RG-LRU states of the query tokens, ``(queries, depth, lru_width)``, ``float32``.
    query_convolution_state : torch.Tensor
        Temporal convolution inputs of the query tokens, ``(queries, depth, temporal_width - 1, lru_width)``.
    """

    video_recurrent_state: torch.Tensor
    video_convolution_state: torch.Tensor
    query_recurrent_state: torch.Tensor
    query_convolution_state: torch.Tensor

    def __post_init__(self) -> None:
        if self.video_recurrent_state.ndim != 3 or self.query_recurrent_state.ndim != 3:
            raise ValueError("Recurrent states must have shape (tokens, depth, lru_width).")
        if self.video_convolution_state.ndim != 4 or self.query_convolution_state.ndim != 4:
            raise ValueError("Convolution states must have shape (tokens, depth, temporal_width - 1, lru_width).")
        if self.query_recurrent_state.shape[0] != self.query_convolution_state.shape[0]:
            raise ValueError("Query recurrent and convolution states must have the same number of queries.")

    @classmethod
    def zeros(
        cls,
        num_patches: int,
        num_queries: int,
        depth: int,
        temporal_width: int,
        lru_width: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> "TapNextRecurrentState":
        """
        Create the state before the first frame.

        Parameters
        ----------
        num_patches : int
            Number of video tokens.
        num_queries : int
            Number of queries.
        depth : int
            Number of TRecViT blocks.
        temporal_width : int
            Kernel size of the temporal convolution.
        lru_width : int
            Width of the recurrence.
        device : torch.device | None
            Device of the tensors.
        dtype : torch.dtype
            Dtype of the convolution states; the RG-LRU states are always ``float32``.

        Returns
        -------
        TapNextRecurrentState
            All-zero state.
        """
        if num_patches <= 0 or num_queries < 0:
            raise ValueError(f"Invalid token counts: {num_patches} patches, {num_queries} queries.")
        history = temporal_width - 1
        return cls(
            video_recurrent_state=torch.zeros(num_patches, depth, lru_width, device=device),
            video_convolution_state=torch.zeros(num_patches, depth, history, lru_width, device=device, dtype=dtype),
            query_recurrent_state=torch.zeros(num_queries, depth, lru_width, device=device),
            query_convolution_state=torch.zeros(num_queries, depth, history, lru_width, device=device, dtype=dtype),
        )

    @property
    def num_queries(self) -> int:
        """Number of query tokens."""
        return self.query_recurrent_state.shape[0]

    def as_inputs(self) -> dict[str, torch.Tensor]:
        """
        Return the tensors keyed by the input names of :class:`~tapnet.graphs.tapnext.TapNextStep`.

        Returns
        -------
        dict[str, torch.Tensor]
            The four state tensors.
        """
        return {
            "video_recurrent_state": self.video_recurrent_state,
            "video_convolution_state": self.video_convolution_state,
            "query_recurrent_state": self.query_recurrent_state,
            "query_convolution_state": self.query_convolution_state,
        }
