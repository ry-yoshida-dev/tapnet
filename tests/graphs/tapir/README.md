# tapir

## Overview

Tests of the TAPIR graphs against upstream `tapnet.torch.tapir_model.TAPIR`.

## Components

| Component | Responsibility |
|---|---|
| [reference.py](reference.py) | Upstream runs and the offline and online caller recipes of the graphs |
| [test_equivalence.py](test_equivalence.py) | Graphs versus upstream on small random models, configuration defaults |
| [test_checkpoints.py](test_checkpoints.py) | Graphs versus upstream with the released checkpoints (slow) |
| [test_onnx_export.py](test_onnx_export.py) | ONNX export of every graph and comparison with ONNX Runtime |
