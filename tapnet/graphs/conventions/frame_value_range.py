from enum import Enum


class FrameValueRange(Enum):
    """Value range of the RGB frames a graph takes."""

    MINUS_ONE_TO_ONE = "minus_one_to_one"
    """``float32`` RGB scaled from ``[0, 255]`` by ``value / 255 * 2 - 1``."""

    def normalize(self, value: float) -> float:
        """
        Map an 8-bit channel value to this range.

        Parameters
        ----------
        value : float
            Channel value in ``[0, 255]``.

        Returns
        -------
        float
            The value in this range.
        """
        match self:
            case FrameValueRange.MINUS_ONE_TO_ONE:
                return value / 255.0 * 2.0 - 1.0
