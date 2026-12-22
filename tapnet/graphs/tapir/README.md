# tapir

## Overview

Stateless graphs of TAPIR and BootsTAPIR (offline, whole video) and of online (causal) BootsTAPIR (streaming), built on the submodules of an upstream `tapnet.torch.tapir_model.TAPIR`, so the released checkpoints load unchanged. Queries are `[t, y, x]` and tracks `[x, y]`, in pixels of `TapirConfig.video_size` with pixel centers at +0.5; frames are RGB in [-1, 1]. All tensors are float32. Constants of the released checkpoints: initial resolution 256x256, 4 refinement iterations per level, mixer of 12 blocks and width 512; TAPIR has pyramid level 0 and no extra convolutions, BootsTAPIR pyramid level 1 and 5 extra convolution blocks (both inferred from the weights).

`TapirConfig.for_video_size(size)` reproduces upstream's default levels: the initialization at 256x256, then refinement levels logarithmically spaced up to the video size (one level, 256x256, for a 256x256 video; two, 256x256 and 512x512, for 512x512). `level_resolutions` lists every level, initialization first.

| Graph | Inputs | Outputs | Dynamic axes |
|---|---|---|---|
| `TapirFeatureEncoder` | `frames` (F, 3, h, w) at one level's resolution | `low_resolution_features` (F, h/8, w/8, 256), `high_resolution_features` (F, h/4, w/4, 128) | F |
| `TapirQuerySampler` | the two feature grids of one level, `query_points` (N, 3) | `low_resolution_query_features` (N, 256), `high_resolution_query_features` (N, 128) | F, N |
| `TapirInitialEstimator` | `low_resolution_features` and `low_resolution_query_features` of level 0, `query_points` (N, 3) | `tracks` (N, F, 2), `occlusion_logits` (N, F), `expected_distance_logits` (N, F) | F, N |
| `TapirTrackRefiner` | the two feature grids and two query features of one refinement level, `tracks`, `occlusion_logits`, `expected_distance_logits` | `refined_tracks`, `refined_occlusion_logits`, `refined_expected_distance_logits` | F, N |
| `CausalTapirQueryEncoder` | `frames` (F, 3, H, W) at `video_size`, `query_points` (N, 3) | `low_resolution_query_features` (N, L, 256), `high_resolution_query_features` (N, L, 128) | F, N |
| `CausalTapirStep` | `frame` (3, H, W), the two stacked query features, `input_history` (N, J, 12, 2, 512), `hidden_history` (N, J, 12, 2, 2048) | `tracks` (N, 2), `occlusion_logits` (N,), `expected_distance_logits` (N,), `next_input_history`, `next_hidden_history` | N |

L = `config.level_count`, J = `config.refinement_level_count * config.iteration_count` (4 at 256x256). Frame height and width stay static in an export; the level graphs are resolution-agnostic in PyTorch but need one export per level resolution.

## Components

| Component | Responsibility |
|---|---|
| [graph_set.py](graph_set.py) | `TapirGraphs`: offline graphs of a checkpoint (`from_checkpoint`, `from_model`) and their conventions |
| [causal_graph_set.py](causal_graph_set.py) | `CausalTapirGraphs`: online graphs of the causal checkpoint and the zero state |
| [config.py](config.py) | `TapirConfig`: video size and feature levels |
| [feature_encoder.py](feature_encoder.py) | `TapirFeatureEncoder`: frames of one level to normalized feature grids |
| [query_sampler.py](query_sampler.py) | `TapirQuerySampler`: query features from the grids of one level |
| [initial_estimator.py](initial_estimator.py) | `TapirInitialEstimator`: cost-volume tracks pinned to the queries |
| [track_refiner.py](track_refiner.py) | `TapirTrackRefiner`: PIPs refinement on one level |
| [causal_query_encoder.py](causal_query_encoder.py) | `CausalTapirQueryEncoder`: query features of every level from the query frames |
| [causal_step.py](causal_step.py) | `CausalTapirStep`: one frame of online tracking with explicit causal state |
| [causal_state.py](causal_state.py) | `CausalTapirState`: histories of the causal mixer convolutions |
| [visibility_rule.py](visibility_rule.py) | `TapirVisibilityRule`: logits to visibility |
| [cost_volume_tracker.py](cost_volume_tracker.py) | `TapirCostVolumeTracker`: cost volume, heatmap soft-argmax and occlusion head |
| [refinement_iteration.py](refinement_iteration.py) | `TapirRefinementIteration`: one PIPs iteration, causal or not |
| [feature_pyramid.py](feature_pyramid.py) | `FeaturePyramid`: grids and query features of a refinement level |
| [level_encoder.py](level_encoder.py) | `TapirLevelEncoder`: resizing and encoding at every level |
| [model_loading.py](model_loading.py) | `TapirModelLoading`: upstream model matching a checkpoint |

## Examples

```python
from pathlib import Path
from huggingface_hub import hf_hub_download
from tapnet.graphs.tapir import TapirConfig, TapirGraphs

graphs = TapirGraphs.from_checkpoint(
    Path(hf_hub_download("google/tapnet", "bootstapir_checkpoint_v2.pt")), TapirConfig.for_video_size((512, 512))
)
```

Common pre- and post-processing (upstream colabs): resize the RGB video from `(H0, W0)` to `video_size` (`media.resize_video`, 256x256 in the colabs; larger sizes add refinement levels), scale by `value / 255 * 2 - 1`, and scale query `y, x` by `video_size / (H0, W0)` and output `x, y` back by the inverse. Visibility is `(1 - sigmoid(occlusion_logits)) * (1 - sigmoid(expected_distance_logits)) > 0.5` (`TapirVisibilityRule`).

**Offline** (`TAPIR.forward`, checkpoints `bootstapir_checkpoint_v2.pt`, `tapir_checkpoint_panning.pt`); every graph treats queries independently, so queries may be processed in chunks:

1. For each resolution of `config.level_resolutions` (reuse the previous level when it repeats): resize the frames with `F.interpolate(mode="bilinear", align_corners=False)` (no antialiasing) unless they already have that size, run `encoder` (frames are independent, so chunk them freely) and `query_sampler(low, high, query_points)`. Query frames `t` are integers; TAPIR tracks in both directions, so queries may lie on any frame.
2. `tracks, occlusion, expected_distance = initial_estimator(level_0_low, level_0_low_query, query_points)`; each track equals its query on the query frame.
3. For each refinement level `k = 1 … L - 1` in order: `refined_k = track_refiner(level_k features and query features, tracks, occlusion, expected_distance)` with the initial logits every time and `tracks` replaced by `refined_k`'s tracks.
4. The result is the mean of `refined_k` over the refinement levels (tracks and both logits).

**Online** (`causal_bootstapir_checkpoint.pt`, upstream `pytorch_live_demo.py` and `torch_causal_tapir_demo.ipynb`):

1. When queries appear on the current frame, `query_encoder(frame[None], query_points)` with `t = 0` gives their features; append them, and `graphs.initial_state(n)` rows (zeros), to the query features and the state (upstream `update_query_features`). Rows of finished queries may be dropped.
2. For each frame: `tracks, occlusion, expected_distance, input_history, hidden_history = step(frame, low_query, high_query, input_history, hidden_history)`. Outputs are those of the last refinement iteration (as upstream's online demos report), not a mean over levels, and tracks are not pinned to the query on its frame.
3. A query is only tracked from the frame it was added on; report earlier frames as not visible. (Upstream's colab can also take query features from future frames and track every query from frame 0; pass those frames to `query_encoder` to reproduce it.)
