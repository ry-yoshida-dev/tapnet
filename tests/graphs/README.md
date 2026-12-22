# graphs

## Overview

Tests of `tapnet.graphs`: numerical equivalence with the upstream PyTorch models on small random weights, the same with the released checkpoints (slow), and ONNX export of every graph with dynamic axes, compared against ONNX Runtime.

## Components

| Component | Responsibility |
|---|---|
| [tapir/](tapir/README.md) | TAPIR, BootsTAPIR and online BootsTAPIR graphs |
| [tapnext/](tapnext/README.md) | TAPNext and TAPNext++ graphs |
| [onnx_export.py](onnx_export.py) | Export as InferenceEngine's `OnnxExporter` does and comparison with ONNX Runtime |
