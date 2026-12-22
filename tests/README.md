# tests

## Overview

Tests of the code this fork adds (`tapnet.graphs`). Run `uv run pytest`; tests marked `slow` download the released checkpoints into the Hugging Face cache and run only with `--run-slow`. Run them one file at a time on machines with little memory.

## Components

| Component | Responsibility |
|---|---|
| [graphs/](graphs/README.md) | Equivalence with the upstream models, real checkpoints and ONNX export |
| [conftest.py](conftest.py) | `--run-slow` option and seeding |
| [hub.py](hub.py) | Checkpoint download through `huggingface_hub`, telemetry disabled |
