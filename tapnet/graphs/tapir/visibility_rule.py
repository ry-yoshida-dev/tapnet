from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TapirVisibilityRule:
    """
    Upstream rule that turns TAPIR logits into visibility flags:
    ``(1 - sigmoid(occlusion)) * (1 - sigmoid(expected_distance)) > threshold``.

    Parameters
    ----------
    threshold : float
        Threshold of the visibility probability (upstream 0.5).
    """

    threshold: float = 0.5

    def probability(self, occlusion_logits: torch.Tensor, expected_distance_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute the visibility probability.

        Parameters
        ----------
        occlusion_logits : torch.Tensor
            Occlusion logits; higher means more likely occluded.
        expected_distance_logits : torch.Tensor
            Expected-distance logits of the same shape; higher means more likely far from the truth.

        Returns
        -------
        torch.Tensor
            Probabilities in ``[0, 1]``.
        """
        return (1 - torch.sigmoid(occlusion_logits)) * (1 - torch.sigmoid(expected_distance_logits))

    def is_visible(self, occlusion_logits: torch.Tensor, expected_distance_logits: torch.Tensor) -> torch.Tensor:
        """
        Apply the rule.

        Parameters
        ----------
        occlusion_logits : torch.Tensor
            Occlusion logits.
        expected_distance_logits : torch.Tensor
            Expected-distance logits of the same shape.

        Returns
        -------
        torch.Tensor
            Boolean flags.
        """
        return self.probability(occlusion_logits, expected_distance_logits) > self.threshold
