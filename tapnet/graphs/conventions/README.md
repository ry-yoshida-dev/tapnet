# conventions

## Overview

Typed constants that describe the tensors a model's graphs take and return, so that a caller converts frames and coordinates without reading model code. Each graph set exposes them as its `conventions` property.

## Components

| Component | Responsibility |
|---|---|
| [tracking_conventions.py](tracking_conventions.py) | `TrackingConventions`: frame size, coordinate space and the conventions below for one model |
| [coordinate_order.py](coordinate_order.py) | `CoordinateOrder`: component order of points (`XY`, `YX`, `TYX`) |
| [pixel_convention.py](pixel_convention.py) | `PixelConvention`: relation between continuous coordinates and pixels |
| [frame_value_range.py](frame_value_range.py) | `FrameValueRange`: value range of input frames |
