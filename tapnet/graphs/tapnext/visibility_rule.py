from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TapNextVisibilityRule:
    """
    Upstream rules that turn TAPNext outputs into visibility flags.

    Parameters
    ----------
    logit_threshold : float
        A point is visible when its visibility logit exceeds this (upstream default rule).
    certainty_threshold : float
        Threshold of ``sigmoid(visible_logits) * certainty`` for the stricter rule of the upstream evaluation
        colab (``use_certainty=True``).
    """

    logit_threshold: float = 0.0
    certainty_threshold: float = 0.5

    def is_visible(self, visible_logits: torch.Tensor) -> torch.Tensor:
        """
        Apply the default rule.

        Parameters
        ----------
        visible_logits : torch.Tensor
            Visibility logits.

        Returns
        -------
        torch.Tensor
            Boolean flags of the same shape.
        """
        return visible_logits > self.logit_threshold

    def is_visible_and_certain(self, visible_logits: torch.Tensor, certainty: torch.Tensor) -> torch.Tensor:
        """
        Apply the certainty-weighted rule.

        Parameters
        ----------
        visible_logits : torch.Tensor
            Visibility logits.
        certainty : torch.Tensor
            Output of :class:`~tapnet.graphs.tapnext.TapNextCertainty`, same shape.

        Returns
        -------
        torch.Tensor
            Boolean flags of the same shape.
        """
        return torch.sigmoid(visible_logits) * certainty > self.certainty_threshold
