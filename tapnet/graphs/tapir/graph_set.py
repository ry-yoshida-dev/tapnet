from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import torch
from torch import nn

from tapnet.graphs.conventions import CoordinateOrder, FrameValueRange, PixelConvention, TrackingConventions
from tapnet.graphs.tapir.config import TapirConfig
from tapnet.graphs.tapir.cost_volume_tracker import TapirCostVolumeTracker
from tapnet.graphs.tapir.feature_encoder import TapirFeatureEncoder
from tapnet.graphs.tapir.feature_pyramid import FeaturePyramid
from tapnet.graphs.tapir.initial_estimator import TapirInitialEstimator
from tapnet.graphs.tapir.model_loading import TapirModelLoading
from tapnet.graphs.tapir.query_sampler import TapirQuerySampler
from tapnet.graphs.tapir.refinement_iteration import TapirRefinementIteration
from tapnet.graphs.tapir.track_refiner import TapirTrackRefiner
from tapnet.graphs.tapir.visibility_rule import TapirVisibilityRule


@dataclass(frozen=True)
class TapirGraphs:
    """
    The offline graphs of one TAPIR or BootsTAPIR checkpoint, sharing its weights.

    Parameters
    ----------
    config : TapirConfig
        Resolutions.
    encoder : TapirFeatureEncoder
        Frames of one level to feature grids.
    query_sampler : TapirQuerySampler
        Feature grids of one level and queries to query features.
    initial_estimator : TapirInitialEstimator
        Initial-level features to initial tracks.
    track_refiner : TapirTrackRefiner
        Refinement on one level.
    visibility_rule : TapirVisibilityRule
        Logits to visibility flags.
    """

    config: TapirConfig
    encoder: TapirFeatureEncoder
    query_sampler: TapirQuerySampler
    initial_estimator: TapirInitialEstimator
    track_refiner: TapirTrackRefiner
    visibility_rule: TapirVisibilityRule = field(default_factory=TapirVisibilityRule)

    @classmethod
    def from_checkpoint(cls, path: Path, config: TapirConfig | None = None, is_causal: bool = False) -> Self:
        """
        Load an upstream PyTorch checkpoint: ``bootstapir_checkpoint_v2.pt`` or ``tapir_checkpoint_panning.pt`` of
        the Hugging Face repository ``google/tapnet`` (``causal_bootstapir_checkpoint.pt`` with ``is_causal``).

        Parameters
        ----------
        path : Path
            State dict of upstream ``TAPIR``; the pyramid level and extra convolutions are inferred from it.
        config : TapirConfig | None
            Resolutions; defaults to ``TapirConfig.for_video_size((256, 256))``.
        is_causal : bool
            Whether the checkpoint's mixer uses causal convolutions.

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
        return cls.from_model(TapirModelLoading.build(state_dict, is_causal), config)

    @classmethod
    def from_model(cls, model: nn.Module, config: TapirConfig | None = None) -> Self:
        """
        Build graphs that share the submodules of an upstream ``TAPIR`` model.

        Parameters
        ----------
        model : nn.Module
            Upstream ``tapnet.torch.tapir_model.TAPIR``.
        config : TapirConfig | None
            Resolutions; defaults to ``TapirConfig.for_video_size((256, 256))``.

        Returns
        -------
        Self
            Graphs whose parameters are the model's own.
        """
        resolved = config or TapirConfig.for_video_size((256, 256))
        attributes = vars(model)
        pyramid_level = int(attributes["pyramid_level"])
        softmax_temperature = float(attributes["softmax_temperature"])
        extra_convolutions: nn.Module | None = dict(model.named_children()).get("extra_convs")
        tracker = TapirCostVolumeTracker(
            model.get_submodule("torch_cost_volume_track_mods"), resolved.initial_resolution, softmax_temperature
        )
        iteration = TapirRefinementIteration(model.get_submodule("torch_pips_mixer"), resolved.initial_resolution)
        return cls(
            config=resolved,
            encoder=TapirFeatureEncoder(model.get_submodule("resnet_torch"), extra_convolutions).eval(),
            query_sampler=TapirQuerySampler(resolved.video_size).eval(),
            initial_estimator=TapirInitialEstimator(tracker, resolved.video_size).eval(),
            track_refiner=TapirTrackRefiner(
                iteration, FeaturePyramid(pyramid_level), resolved.video_size, resolved.iteration_count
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
        for graph in (self.encoder, self.query_sampler, self.initial_estimator, self.track_refiner):
            graph.to(device)
        return self
