from enum import Enum


class CoordinateOrder(Enum):
    """Order of the components in the last axis of a point tensor."""

    XY = "xy"
    """Column (x) first, then row (y)."""
    YX = "yx"
    """Row (y) first, then column (x)."""
    TYX = "tyx"
    """Frame index (t), then row (y), then column (x)."""
