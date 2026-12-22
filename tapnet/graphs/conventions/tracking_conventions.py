from dataclasses import dataclass

from tapnet.graphs.conventions.coordinate_order import CoordinateOrder
from tapnet.graphs.conventions.frame_value_range import FrameValueRange
from tapnet.graphs.conventions.pixel_convention import PixelConvention


@dataclass(frozen=True)
class TrackingConventions:
    """
    Conventions of the tensors a model's graphs take and return.

    Parameters
    ----------
    frame_size : tuple[int, int]
        ``(height, width)`` the caller resizes frames to before feeding them.
    coordinate_space_size : tuple[int, int]
        ``(height, width)`` of the pixel space query points and tracks are expressed in.
    query_order : CoordinateOrder
        Component order of query points.
    track_order : CoordinateOrder
        Component order of predicted tracks.
    pixel_convention : PixelConvention
        Relation between coordinates and pixels.
    frame_value_range : FrameValueRange
        Value range of the frames.
    """

    frame_size: tuple[int, int]
    coordinate_space_size: tuple[int, int]
    query_order: CoordinateOrder
    track_order: CoordinateOrder
    pixel_convention: PixelConvention
    frame_value_range: FrameValueRange

    def __post_init__(self) -> None:
        if min(self.frame_size) <= 0 or min(self.coordinate_space_size) <= 0:
            raise ValueError(f"Sizes must be positive, got {self.frame_size} and {self.coordinate_space_size}.")
