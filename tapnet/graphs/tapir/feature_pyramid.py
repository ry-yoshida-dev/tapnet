import torch
import torch.nn.functional as functional


class FeaturePyramid:
    """
    Feature grids of one refinement level, as upstream ``TAPIR.estimate_trajectories`` builds them: the
    high-resolution grid, the low-resolution grid, then ``pyramid_level`` low-resolution grids each average-pooled
    by 2.

    Parameters
    ----------
    pyramid_level : int
        Number of pooled grids (0 for TAPIR, 1 for BootsTAPIR).

    Raises
    ------
    ValueError
        If ``pyramid_level`` is negative.
    """

    def __init__(self, pyramid_level: int) -> None:
        if pyramid_level < 0:
            raise ValueError(f"pyramid_level must not be negative. got {pyramid_level}")
        self.pyramid_level: int = pyramid_level

    def grids(
        self, low_resolution_features: torch.Tensor, high_resolution_features: torch.Tensor
    ) -> list[torch.Tensor]:
        """
        Build the grids.

        Parameters
        ----------
        low_resolution_features : torch.Tensor
            ``(F, h, w, 256)``.
        high_resolution_features : torch.Tensor
            ``(F, 2h, 2w, 128)``.

        Returns
        -------
        list[torch.Tensor]
            ``2 + pyramid_level`` grids ``(F, h', w', C)``.
        """
        grids = [high_resolution_features, low_resolution_features]
        for _ in range(self.pyramid_level):
            grids.append(functional.avg_pool3d(grids[-1][None], kernel_size=(2, 2, 1), stride=(2, 2, 1))[0])
        return grids

    def queries(
        self, low_resolution_query_features: torch.Tensor, high_resolution_query_features: torch.Tensor
    ) -> list[torch.Tensor]:
        """
        Pair query features with :meth:`grids`.

        Parameters
        ----------
        low_resolution_query_features : torch.Tensor
            ``(N, 256)``.
        high_resolution_query_features : torch.Tensor
            ``(N, 128)``.

        Returns
        -------
        list[torch.Tensor]
            ``2 + pyramid_level`` query features; pooled grids reuse the low-resolution ones.
        """
        return [high_resolution_query_features] + [low_resolution_query_features] * (1 + self.pyramid_level)
