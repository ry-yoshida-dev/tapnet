from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import torch

from tapnet.graphs.conventions import TrackingConventions
from tapnet.graphs.tapnext.certainty import TapNextCertainty
from tapnet.graphs.tapnext.config import TapNextConfig
from tapnet.graphs.tapnext.network import TapNextNetwork
from tapnet.graphs.tapnext.step import TapNextStep
from tapnet.graphs.tapnext.visibility_rule import TapNextVisibilityRule


@dataclass(frozen=True)
class TapNextGraphs:
    """
    The graphs of one TAPNext, BootsTAPNext or TAPNext++ checkpoint.

    Parameters
    ----------
    step : TapNextStep
        Per-frame tracking step with explicit recurrent state.
    certainty : TapNextCertainty
        Optional post-processing graph for the certainty-weighted visibility rule.
    visibility_rule : TapNextVisibilityRule
        Thresholds that turn the outputs into visibility flags.
    """

    step: TapNextStep
    certainty: TapNextCertainty
    visibility_rule: TapNextVisibilityRule = field(default_factory=TapNextVisibilityRule)

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        frame_size: tuple[int, int] | None = None,
        config: TapNextConfig | None = None,
        certainty_radius: int = 8,
    ) -> Self:
        """
        Load an upstream PyTorch checkpoint: ``bootstapnext.pth``, ``tapnextpp_ckpt.pt`` or ``tapnextpp_512.ckpt``
        of the Hugging Face repository ``google/tapnet``.

        Parameters
        ----------
        path : Path
            Checkpoint file.
        frame_size : tuple[int, int] | None
            ``(height, width)`` the caller resizes frames to; defaults to the training size (256, 256). Use
            ``(512, 512)`` for ``tapnextpp_512.ckpt``.
        config : TapNextConfig | None
            Architecture; the default matches every released checkpoint.
        certainty_radius : int
            Radius in coordinate-space pixels of the certainty graph (upstream evaluates with 8).

        Returns
        -------
        Self
            Graphs in evaluation mode on the CPU.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file holds no state dict or ``frame_size`` is not a multiple of the patch size.
        """
        network = TapNextNetwork.from_checkpoint(path, config)
        return cls(TapNextStep(network, frame_size).eval(), TapNextCertainty(certainty_radius).eval())

    @property
    def conventions(self) -> TrackingConventions:
        """Frame size, coordinate space and component orders of the step's inputs and outputs."""
        return self.step.conventions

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
        self.step.to(device)
        self.certainty.to(device)
        return self
