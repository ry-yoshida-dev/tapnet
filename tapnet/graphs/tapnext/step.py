from typing import ClassVar

import torch
from torch import nn

from tapnet.graphs.conventions import (
    CoordinateOrder,
    FrameValueRange,
    PixelConvention,
    TrackingConventions,
)
from tapnet.graphs.tapnext.network import TapNextNetwork
from tapnet.graphs.tapnext.recurrent_state import TapNextRecurrentState


class TapNextStep(nn.Module):
    """
    Stateless per-frame TAPNext graph: one frame and the recurrent state in, predictions and the next state out.

    Reproduces upstream online tracking (``TAPNext.forward`` called with one frame at a time) exactly, with all
    state as explicit tensors and no batch axis. The number of queries is dynamic; the frame size is fixed per
    instance.

    Inputs, in ``forward`` order (:attr:`input_names`):

    - ``frame``: ``(3, H, W)`` ``float32`` RGB in ``[-1, 1]``, ``(H, W) == frame_size``.
    - ``query_points``: ``(Q, 3)`` ``float32`` ``[t, y, x]``; ``t`` is the absolute frame index of the query and
      ``y, x`` are pixels of the ``config.image_size`` space (pixel centers at ``+0.5``).
    - ``frame_index``: 0-d ``int64``, index of ``frame`` in the stream, starting at 0.
    - the four tensors of :class:`TapNextRecurrentState`, zeros on frame 0.

    Outputs (:attr:`output_names`):

    - ``tracks``: ``(Q, 2)`` ``float32`` ``[y, x]`` in ``[0, num_coordinate_bins]`` pixels.
    - ``track_logits``: ``(Q, 2 * num_coordinate_bins)`` ``float32``, y bins then x bins.
    - ``visible_logits``: ``(Q,)``; visible when ``> 0``.
    - ``next_*``: the state for the next frame, same shapes as the inputs.

    Parameters
    ----------
    network : TapNextNetwork
        Loaded network.
    frame_size : tuple[int, int] | None
        ``(height, width)`` of the frames; a multiple of the patch size. Defaults to the training size. TAPNext++
        512 takes ``(512, 512)``, which resizes the image position embedding bicubically.
    """

    input_names: ClassVar[tuple[str, ...]] = (
        "frame",
        "query_points",
        "frame_index",
        "video_recurrent_state",
        "video_convolution_state",
        "query_recurrent_state",
        "query_convolution_state",
    )
    output_names: ClassVar[tuple[str, ...]] = (
        "tracks",
        "track_logits",
        "visible_logits",
        "next_video_recurrent_state",
        "next_video_convolution_state",
        "next_query_recurrent_state",
        "next_query_convolution_state",
    )
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "query_points": {0: "query_count"},
        "query_recurrent_state": {0: "query_count"},
        "query_convolution_state": {0: "query_count"},
    }

    def __init__(self, network: TapNextNetwork, frame_size: tuple[int, int] | None = None) -> None:
        super().__init__()
        config = network.config
        size = frame_size or config.image_size
        if any(side <= 0 or side % patch != 0 for side, patch in zip(size, config.patch_size, strict=True)):
            raise ValueError(f"frame_size {size} must be a positive multiple of the patch size {config.patch_size}.")
        self.network: TapNextNetwork = network
        self.frame_size: tuple[int, int] = size

    @property
    def num_patches(self) -> int:
        """Number of video tokens per frame."""
        patch_height, patch_width = self.network.config.patch_size
        return (self.frame_size[0] // patch_height) * (self.frame_size[1] // patch_width)

    @property
    def conventions(self) -> TrackingConventions:
        """Frame size, coordinate space and orders of the inputs and outputs."""
        return TrackingConventions(
            frame_size=self.frame_size,
            coordinate_space_size=self.network.config.image_size,
            query_order=CoordinateOrder.TYX,
            track_order=CoordinateOrder.YX,
            pixel_convention=PixelConvention.CENTER_AT_HALF,
            frame_value_range=FrameValueRange.MINUS_ONE_TO_ONE,
        )

    def initial_state(self, num_queries: int, device: torch.device | None = None) -> TapNextRecurrentState:
        """
        Create the all-zero state for frame 0.

        Parameters
        ----------
        num_queries : int
            Number of queries.
        device : torch.device | None
            Device of the tensors.

        Returns
        -------
        TapNextRecurrentState
            Zero state.
        """
        config = self.network.config
        return TapNextRecurrentState.zeros(
            self.num_patches, num_queries, config.depth, config.temporal_width, config.lru_width, device
        )

    def example_inputs(self, num_queries: int) -> dict[str, torch.Tensor]:
        """
        Build example inputs for export, keyed by :attr:`input_names`.

        Parameters
        ----------
        num_queries : int
            Number of queries; use at least 2 so that the query axis stays dynamic.

        Returns
        -------
        dict[str, torch.Tensor]
            Inputs on the network's device.
        """
        device = self.network.image_pos_emb.device
        height, width = self.network.config.image_size
        query_points = torch.rand(num_queries, 3, device=device) * torch.tensor(
            [0.0, float(height), float(width)], device=device
        )
        return {
            "frame": torch.rand(3, *self.frame_size, device=device) * 2 - 1,
            "query_points": query_points,
            "frame_index": torch.tensor(0, dtype=torch.int64, device=device),
            **self.initial_state(num_queries, device).as_inputs(),
        }

    def forward(
        self,
        frame: torch.Tensor,
        query_points: torch.Tensor,
        frame_index: torch.Tensor,
        video_recurrent_state: torch.Tensor,
        video_convolution_state: torch.Tensor,
        query_recurrent_state: torch.Tensor,
        query_convolution_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Track the queries on one frame.

        Parameters
        ----------
        frame : torch.Tensor
            ``(3, H, W)`` frame in ``[-1, 1]``.
        query_points : torch.Tensor
            ``(Q, 3)`` queries as ``[t, y, x]``.
        frame_index : torch.Tensor
            0-d ``int64`` index of the frame.
        video_recurrent_state : torch.Tensor
            ``(patches, depth, lru_width)``.
        video_convolution_state : torch.Tensor
            ``(patches, depth, temporal_width - 1, lru_width)``.
        query_recurrent_state : torch.Tensor
            ``(Q, depth, lru_width)``.
        query_convolution_state : torch.Tensor
            ``(Q, depth, temporal_width - 1, lru_width)``.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Tensors in :attr:`output_names` order.
        """
        network = self.network
        video_tokens = network.embed_frame(frame)
        num_patches = video_tokens.shape[0]
        x = torch.cat([video_tokens, network.embed_queries(query_points, frame_index)], dim=0)
        recurrent_state = torch.cat([video_recurrent_state, query_recurrent_state], dim=0)
        convolution_state = torch.cat([video_convolution_state, query_convolution_state], dim=0)
        is_reset = frame_index == 0
        next_recurrent_states: list[torch.Tensor] = []
        next_convolution_states: list[torch.Tensor] = []
        for index in range(network.config.depth):
            x, next_recurrent, next_convolution = network.block(index)(
                x, recurrent_state[:, index], convolution_state[:, index], is_reset
            )
            next_recurrent_states.append(next_recurrent)
            next_convolution_states.append(next_convolution)
        x = network.encoder_norm(x)
        tracks, track_logits, visible_logits = network.predict(x[num_patches:])
        next_recurrent_state = torch.stack(next_recurrent_states, dim=1)
        next_convolution_state = torch.stack(next_convolution_states, dim=1)
        return (
            tracks,
            track_logits,
            visible_logits,
            next_recurrent_state[:num_patches],
            next_convolution_state[:num_patches],
            next_recurrent_state[num_patches:],
            next_convolution_state[num_patches:],
        )
