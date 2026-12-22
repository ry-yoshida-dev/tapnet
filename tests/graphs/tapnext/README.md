# tapnext

## Overview

Tests of the TAPNext graphs against upstream `tapnet.tapnext.tapnext_torch.TAPNext`.

## Components

| Component | Responsibility |
|---|---|
| [reference.py](reference.py) | Small random models and upstream and graph runs over a video |
| [test_step.py](test_step.py) | Step versus upstream online tracking, state shapes and conventions |
| [test_certainty.py](test_certainty.py) | Certainty versus upstream and the visibility rule |
| [test_checkpoints.py](test_checkpoints.py) | Step versus upstream with the released checkpoints (slow) |
| [test_onnx_export.py](test_onnx_export.py) | ONNX export of the step and the certainty and comparison with ONNX Runtime |
