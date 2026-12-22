from dataclasses import dataclass


@dataclass(frozen=True)
class TapNextConfig:
    """
    Architecture of a TAPNext network. The defaults match BootsTAPNext and TAPNext++.

    Parameters
    ----------
    image_size : tuple[int, int]
        ``(height, width)`` the network was trained at. Query points are expressed in this pixel space, and the
        learned image position embedding has one entry per patch of this size.
    width : int
        Token width.
    patch_size : tuple[int, int]
        ``(height, width)`` of a patch.
    num_heads : int
        Number of attention heads and of RG-LRU gate blocks.
    lru_width : int
        Width of the recurrence.
    depth : int
        Number of TRecViT blocks.
    temporal_width : int
        Kernel size of the temporal convolution in each recurrent block.
    num_coordinate_bins : int
        Number of classification bins per axis of the coordinate head; tracks are expressed in
        ``[0, num_coordinate_bins]``, which equals ``image_size`` for the released checkpoints.
    """

    image_size: tuple[int, int] = (256, 256)
    width: int = 768
    patch_size: tuple[int, int] = (8, 8)
    num_heads: int = 12
    lru_width: int = 768
    depth: int = 12
    temporal_width: int = 4
    num_coordinate_bins: int = 256

    def __post_init__(self) -> None:
        if any(size % patch != 0 for size, patch in zip(self.image_size, self.patch_size, strict=True)):
            raise ValueError(f"image_size {self.image_size} must be a multiple of patch_size {self.patch_size}.")
        if self.width % 4 != 0:
            raise ValueError(f"width must be a multiple of 4 for the sine-cosine embedding, got {self.width}.")
        if self.width % self.num_heads != 0 or self.lru_width % self.num_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must divide width ({self.width}) and lru_width ({self.lru_width})."
            )
        if self.depth <= 0 or self.temporal_width < 2 or self.num_coordinate_bins <= 0:
            raise ValueError(
                f"depth ({self.depth}) and num_coordinate_bins ({self.num_coordinate_bins}) must be positive and "
                + f"temporal_width ({self.temporal_width}) at least 2."
            )

    @property
    def patch_grid_size(self) -> tuple[int, int]:
        """``(rows, columns)`` of patches at ``image_size``."""
        return (self.image_size[0] // self.patch_size[0], self.image_size[1] // self.patch_size[1])
