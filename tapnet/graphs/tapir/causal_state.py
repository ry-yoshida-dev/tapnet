from dataclasses import dataclass
from typing import Self

import torch

HISTORY_LENGTH = 2


@dataclass(frozen=True)
class CausalTapirState:
    """
    Causal state of the online TAPIR refinement mixer, carried from one frame to the next, queries first.

    Each refinement iteration ``j`` (``level * iteration_count + iteration``) of each mixer block ``b`` keeps the
    inputs of its two causal depthwise convolutions over the last two frames: upstream's
    ``causal_context[j][f"block_{b}_causal_1"]`` is ``input_history[:, j, b]`` and ``..._causal_2`` is
    ``hidden_history[:, j, b]``. Queries are independent, so a query added mid-stream starts from zeros (upstream
    ``TAPIR.update_query_features``), and rows may be dropped or reordered freely.

    Parameters
    ----------
    input_history : torch.Tensor
        ``(N, J, B, 2, hidden)`` float32, ``hidden`` = 512.
    hidden_history : torch.Tensor
        ``(N, J, B, 2, 4 * hidden)`` float32.

    Raises
    ------
    ValueError
        If the tensors are not 5D or disagree on ``N``, ``J``, ``B`` or the history length.
    """

    input_history: torch.Tensor
    hidden_history: torch.Tensor

    def __post_init__(self) -> None:
        if self.input_history.dim() != 5 or self.hidden_history.dim() != 5:
            raise ValueError("histories must have shape (N, J, B, 2, C)")
        if self.input_history.shape[:4] != self.hidden_history.shape[:4]:
            raise ValueError(
                f"histories disagree: {tuple(self.input_history.shape)} and {tuple(self.hidden_history.shape)}"
            )

    @classmethod
    def zeros(
        cls,
        query_count: int,
        iteration_count: int,
        block_count: int,
        hidden_dimension: int,
        device: torch.device | None = None,
    ) -> Self:
        """
        Create the state of queries that have seen no frame.

        Parameters
        ----------
        query_count : int
            Number of queries.
        iteration_count : int
            Refinement iterations over all levels (``J``).
        block_count : int
            Mixer blocks (``B``, 12).
        hidden_dimension : int
            Mixer width (512).
        device : torch.device | None
            Device of the tensors.

        Returns
        -------
        Self
            All-zero state.

        Raises
        ------
        ValueError
            If a count is negative.
        """
        if min(query_count, iteration_count, block_count, hidden_dimension) < 0:
            raise ValueError("counts must not be negative")
        shape = (query_count, iteration_count, block_count, HISTORY_LENGTH)
        return cls(
            torch.zeros(*shape, hidden_dimension, device=device),
            torch.zeros(*shape, 4 * hidden_dimension, device=device),
        )

    @property
    def query_count(self) -> int:
        """Number of queries."""
        return self.input_history.shape[0]

    def as_inputs(self) -> dict[str, torch.Tensor]:
        """
        Return the tensors keyed by the input names of :class:`~tapnet.graphs.tapir.CausalTapirStep`.

        Returns
        -------
        dict[str, torch.Tensor]
            ``input_history`` and ``hidden_history``.
        """
        return {"input_history": self.input_history, "hidden_history": self.hidden_history}
