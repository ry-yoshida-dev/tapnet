import math
from dataclasses import dataclass
from typing import Self

_RESOLUTION_MULTIPLE = 8


@dataclass(frozen=True)
class TapirConfig:
    """
    Resolutions a TAPIR graph set runs at.

    Parameters
    ----------
    video_size : tuple[int, int]
        ``(height, width)`` the caller resizes frames to. Query points and tracks are pixels of this size.
    initial_resolution : tuple[int, int]
        ``(height, width)`` of the cost-volume initialization; 256x256 for every released checkpoint.
    refinement_resolutions : tuple[tuple[int, int], ...]
        ``(height, width)`` of each refinement level, in order. Use :meth:`for_video_size` for the upstream default.
    iteration_count : int
        Refinement iterations per level (upstream ``num_pips_iter``).

    Raises
    ------
    ValueError
        If a resolution is not a positive multiple of 8, there is no refinement level, or ``iteration_count`` is
        below 1.
    """

    video_size: tuple[int, int] = (256, 256)
    initial_resolution: tuple[int, int] = (256, 256)
    refinement_resolutions: tuple[tuple[int, int], ...] = ((256, 256),)
    iteration_count: int = 4

    def __post_init__(self) -> None:
        for resolution in (self.initial_resolution, *self.refinement_resolutions):
            if min(resolution) <= 0 or any(side % _RESOLUTION_MULTIPLE != 0 for side in resolution):
                raise ValueError(f"resolutions must be positive multiples of 8. got {resolution}")
        if min(self.video_size) <= 0:
            raise ValueError(f"video_size must be positive. got {self.video_size}")
        if not self.refinement_resolutions:
            raise ValueError("at least one refinement resolution is required")
        if self.iteration_count < 1:
            raise ValueError(f"iteration_count must be at least 1. got {self.iteration_count}")

    @classmethod
    def for_video_size(
        cls, video_size: tuple[int, int], initial_resolution: tuple[int, int] = (256, 256), iteration_count: int = 4
    ) -> Self:
        """
        Use upstream's default refinement levels (``utils.generate_default_resolutions``): logarithmically spaced
        from ``initial_resolution`` to ``video_size``, each rounded down to a multiple of 8.

        Parameters
        ----------
        video_size : tuple[int, int]
            ``(height, width)`` of the frames given to the graphs.
        initial_resolution : tuple[int, int]
            ``(height, width)`` of the initialization.
        iteration_count : int
            Refinement iterations per level.

        Returns
        -------
        Self
            The configuration; a 256x256 video has one level (256x256), a 512x512 video two (256x256, 512x512).
        """
        return cls(
            video_size, initial_resolution, _default_resolutions(video_size, initial_resolution), iteration_count
        )

    @property
    def level_resolutions(self) -> tuple[tuple[int, int], ...]:
        """
        Resolution of every feature level: the initialization first, then each refinement level. Query features
        are stacked in this order.
        """
        return (self.initial_resolution, *self.refinement_resolutions)

    @property
    def level_count(self) -> int:
        """Number of feature levels, ``1 + len(refinement_resolutions)``."""
        return len(self.level_resolutions)

    @property
    def refinement_level_count(self) -> int:
        """Number of refinement levels."""
        return len(self.refinement_resolutions)


def _default_resolutions(full_size: tuple[int, int], train_size: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    if full_size == train_size:
        return (train_size,)
    level_count = math.ceil(max(math.log2(full / train) for full, train in zip(full_size, train_size, strict=True))) + 1
    if level_count <= 1:
        return (train_size,)
    height, width = full_size
    train_height, train_width = train_size
    return tuple(
        (
            round((train_height * (height / train_height) ** (index / (level_count - 1))) // 8) * 8,
            round((train_width * (width / train_width) ** (index / (level_count - 1))) // 8) * 8,
        )
        for index in range(level_count)
    )
