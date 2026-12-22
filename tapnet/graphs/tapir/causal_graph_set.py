from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import torch
from torch import nn

from tapnet.graphs.conventions import CoordinateOrder, FrameValueRange, PixelConvention, TrackingConventions
from tapnet.graphs.tapir.causal_query_encoder import CausalTapirQueryEncoder
from tapnet.graphs.tapir.causal_state import CausalTapirState
from tapnet.graphs.tapir.causal_step import CausalTapirStep
from tapnet.graphs.tapir.config import TapirConfig
from tapnet.graphs.tapir.cost_volume_tracker import TapirCostVolumeTracker
from tapnet.graphs.tapir.feature_encoder import TapirFeatureEncoder
from tapnet.graphs.tapir.feature_pyramid import FeaturePyramid
from tapnet.graphs.tapir.level_encoder import TapirLevelEncoder
from tapnet.graphs.tapir.model_loading import TapirModelLoading
from tapnet.graphs.tapir.query_sampler import TapirQuerySampler
from tapnet.graphs.tapir.refinement_iteration import TapirRefinementIteration
from tapnet.graphs.tapir.visibility_rule import TapirVisibilityRule


@dataclass(frozen=True)
class CausalTapirGraphs:
    """
    The online graphs of the causal BootsTAPIR checkpoint, sharing its weights.

    Parameters
    ----------
    config : TapirConfig
        Resolutions.
    query_encoder : CausalTapirQueryEncoder
        Frames and queries to query features of every level.
    step : CausalTapirStep
        Per-frame tracking with explicit causal state.
    visibility_rule : TapirVisibilityRule
        Logits to visibility flags.
    """

    config: TapirConfig
    query_encoder: CausalTapirQueryEncoder
    step: CausalTapirStep
    visibility_rule: TapirVisibilityRule = field(default_factory=TapirVisibilityRule)

    @classmethod
    def from_checkpoint(cls, path: Path, config: TapirConfig | None = None) -> Self:
        """
        Load ``causal_bootstapir_checkpoint.pt`` of the Hugging Face repository ``google/tapnet``.

        Parameters
        ----------
        path : Path
            State dict of upstream ``TAPIR`` trained with causal convolutions.
        config : TapirConfig | None
            Resolutions; defaults to ``TapirConfig.for_video_size((256, 256))``.

        Returns
        -------
        Self
            Graphs in evaluation mode on the CPU.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file is not a TAPIR state dict.
        """
        state_dict = TapirModelLoading.read_state_dict(path)
        return cls.from_model(TapirModelLoading.build(state_dict, is_causal=True), config)

    @classmethod
    def from_model(cls, model: nn.Module, config: TapirConfig | None = None) -> Self:
        """
        Build graphs that share the submodules of an upstream ``TAPIR`` built with ``use_casual_conv=True``.

        Parameters
        ----------
        model : nn.Module
            Upstream causal ``tapnet.torch.tapir_model.TAPIR``.
        config : TapirConfig | None
            Resolutions; defaults to ``TapirConfig.for_video_size((256, 256))``.

        Returns
        -------
        Self
            Graphs whose parameters are the model's own.

        Raises
        ------
        ValueError
            If the model does not use causal convolutions.
        """
        attributes = vars(model)
        if not bool(attributes["use_casual_conv"]):
            raise ValueError("model must be built with use_casual_conv=True")
        resolved = config or TapirConfig.for_video_size((256, 256))
        extra_convolutions: nn.Module | None = dict(model.named_children()).get("extra_convs")
        level_encoder = TapirLevelEncoder(
            TapirFeatureEncoder(model.get_submodule("resnet_torch"), extra_convolutions), resolved.level_resolutions
        )
        mixer = model.get_submodule("torch_pips_mixer")
        tracker = TapirCostVolumeTracker(
            model.get_submodule("torch_cost_volume_track_mods"),
            resolved.initial_resolution,
            float(attributes["softmax_temperature"]),
        )
        return cls(
            config=resolved,
            query_encoder=CausalTapirQueryEncoder(level_encoder, TapirQuerySampler(resolved.video_size)).eval(),
            step=CausalTapirStep(
                level_encoder,
                tracker,
                TapirRefinementIteration(mixer, resolved.initial_resolution),
                FeaturePyramid(int(attributes["pyramid_level"])),
                resolved.video_size,
                resolved.iteration_count,
                int(vars(mixer)["num_blocks"]),
            ).eval(),
        )

    @property
    def conventions(self) -> TrackingConventions:
        """Frame size, coordinate space and component orders of the graphs' inputs and outputs."""
        return TrackingConventions(
            frame_size=self.config.video_size,
            coordinate_space_size=self.config.video_size,
            query_order=CoordinateOrder.TYX,
            track_order=CoordinateOrder.XY,
            pixel_convention=PixelConvention.CENTER_AT_HALF,
            frame_value_range=FrameValueRange.MINUS_ONE_TO_ONE,
        )

    def initial_state(self, query_count: int, device: torch.device | None = None) -> CausalTapirState:
        """
        Create the causal state of queries that have seen no frame.

        Parameters
        ----------
        query_count : int
            Number of queries.
        device : torch.device | None
            Device of the tensors.

        Returns
        -------
        CausalTapirState
            All-zero state with ``J = refinement levels * iteration_count``.
        """
        mixer = self.step.iteration.mixer
        return CausalTapirState.zeros(
            query_count,
            self.config.refinement_level_count * self.config.iteration_count,
            self.step.block_count,
            int(vars(mixer)["hidden_dim"]),
            device,
        )

    def to(self, device: torch.device) -> Self:
        """
        Move the graphs to a device.

        Parameters
        ----------
        device : torch.device
            Target device.

        Returns
        -------
        Self
            These graphs, moved in place.
        """
        self.query_encoder.to(device)
        self.step.to(device)
        return self
