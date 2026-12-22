# graphs

## Overview

Stateless PyTorch modules ("graphs") for running the PyTorch point trackers of this repository one video at a time, without a batch axis, and exporting them to ONNX with `torch.onnx.export(dynamo=True)` with a dynamic number of frames and queries. Every graph class exposes the class variables `input_names`, `output_names` and `dynamic_axes` (input name to `{axis: name}`) in the form InferenceEngine's `OnnxExporter` takes, and all recurrent state is an explicit input and output. Upstream PyTorch checkpoints load unchanged through each model's frozen-dataclass loader (`from_checkpoint`).

| Model | Loader | Graphs | Mode | Checkpoints (`google/tapnet`) |
|---|---|---|---|---|
| TAPIR, BootsTAPIR | `TapirGraphs` | encoder, query sampler, initial estimator, track refiner | offline | `tapir_checkpoint_panning.pt`, `bootstapir_checkpoint_v2.pt` |
| Online BootsTAPIR | `CausalTapirGraphs` | query encoder, per-frame step | streaming | `causal_bootstapir_checkpoint.pt` |
| BootsTAPNext, TAPNext++ | `TapNextGraphs` | per-frame step, certainty | streaming (offline by stepping) | `bootstapnext.pth`, `tapnextpp_ckpt.pt`, `tapnextpp_512.ckpt` |

## Components

| Component | Responsibility |
|---|---|
| [tapir/](tapir/README.md) | TAPIR, BootsTAPIR and online BootsTAPIR graphs and the caller recipes |
| [tapnext/](tapnext/README.md) | TAPNext, BootsTAPNext and TAPNext++ graphs and the caller recipe |
| [conventions/](conventions/README.md) | Typed descriptions of frame value ranges, coordinate orders and pixel conventions |
| [checkpoints/](checkpoints/README.md) | Names and URLs of the released checkpoints |
