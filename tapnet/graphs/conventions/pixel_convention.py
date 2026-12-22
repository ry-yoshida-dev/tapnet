from enum import Enum


class PixelConvention(Enum):
    """How continuous pixel coordinates relate to the pixel grid."""

    CENTER_AT_HALF = "center_at_half"
    """
    Pixel ``i`` covers ``[i, i + 1)`` and its center is ``i + 0.5``, so the image spans ``[0, size]``. Sampling a
    feature map at a coordinate ``c`` matches ``grid_sample`` with ``align_corners=False`` and the normalized
    coordinate ``2 * c / size - 1``. Scaling between resolutions is a plain multiplication by the size ratio.
    """
