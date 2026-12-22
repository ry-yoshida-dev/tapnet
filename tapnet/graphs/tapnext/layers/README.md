# layers

## Overview

Typed re-implementations of the TAPNext building blocks, applied to one frame at a time with explicit recurrent state. Parameter names match upstream `tapnet.tapnext` (`tapnext_lru_modules` and torchvision's `EncoderBlock`), so upstream state dicts load unchanged.

## Components

| Component | Responsibility |
|---|---|
| [trec_vit_block.py](trec_vit_block.py) | `TRecViTBlock`: recurrence over time per token, then attention over the tokens of a frame |
| [residual_block.py](residual_block.py) | `ResidualBlock`: pre-normalized recurrent block and gated MLP (Griffin) |
| [recurrent_block.py](recurrent_block.py) | `RecurrentBlock`: gated branch, temporal convolution and RG-LRU |
| [real_gated_linear_recurrent_unit.py](real_gated_linear_recurrent_unit.py) | `RealGatedLinearRecurrentUnit`: one RG-LRU step |
| [temporal_convolution.py](temporal_convolution.py) | `TemporalConvolution`: one step of the causal depthwise convolution over time |
| [block_diagonal_linear.py](block_diagonal_linear.py) | `BlockDiagonalLinear`: per-head linear layer of the RG-LRU gates |
| [gated_mlp_block.py](gated_mlp_block.py) | `GatedMlpBlock`: GELU-gated feed-forward block |
| [gated_projection.py](gated_projection.py) | `GatedProjection`: the two stacked up-projections of the gated MLP |
| [rms_norm.py](rms_norm.py) | `RMSNorm`: root-mean-square normalization |
| [encoder_block.py](encoder_block.py) | `EncoderBlock`: Vision Transformer encoder block |
| [multi_head_self_attention.py](multi_head_self_attention.py) | `MultiHeadSelfAttention`: self-attention over the tokens of a frame |
