# tapnext

## Overview

Stateless per-frame graphs of TAPNext (BootsTAPNext) and TAPNext++, which track points online by propagating a recurrent (RG-LRU and temporal convolution) state through a TRecViT network. `TapNextStep` reproduces upstream `TAPNext.forward` called one frame at a time (upstream's online mode, used by all its evaluation colabs) with the whole state as explicit tensors, so no parallel scan is involved. All tensors are float32 except `frame_index` (0-d int64). Constants of the released checkpoints: training size 256x256, patch 8x8, width 768, 12 blocks, 12 heads, LRU width 768, temporal width 4, 256 coordinate bins per axis.

| Graph | Inputs | Outputs | Dynamic axes |
|---|---|---|---|
| `TapNextStep` | `frame` (3, H, W) RGB in [-1, 1] at `frame_size`; `query_points` (Q, 3) `[t, y, x]`; `frame_index` (); `video_recurrent_state` (P, 12, 768); `video_convolution_state` (P, 12, 3, 768); `query_recurrent_state` (Q, 12, 768); `query_convolution_state` (Q, 12, 3, 768) | `tracks` (Q, 2) `[y, x]`; `track_logits` (Q, 512), y bins then x bins; `visible_logits` (Q,); `next_` + each state input | Q |
| `TapNextCertainty` | `tracks` (Q, 2), `track_logits` (Q, 512) | `certainty` (Q,) in [0, 1] | Q |

P = (H / 8)(W / 8) video tokens: 1024 at 256x256, 4096 at 512x512. Coordinates (`query_points[:, 1:]` and `tracks`) are pixels of the 256x256 training space with pixel centers at +0.5, whatever `frame_size` is. Frame height and width stay static in an export.

## Components

| Component | Responsibility |
|---|---|
| [graph_set.py](graph_set.py) | `TapNextGraphs`: the graphs of a checkpoint (`from_checkpoint`) and its conventions |
| [step.py](step.py) | `TapNextStep`: one frame and the state in, predictions and the next state out |
| [certainty.py](certainty.py) | `TapNextCertainty`: probability mass of the coordinate head near the track |
| [visibility_rule.py](visibility_rule.py) | `TapNextVisibilityRule`: upstream thresholds for visibility |
| [recurrent_state.py](recurrent_state.py) | `TapNextRecurrentState`: the four state tensors, with the zero state |
| [network.py](network.py) | `TapNextNetwork`: weights (upstream parameter names), embeddings and prediction heads |
| [config.py](config.py) | `TapNextConfig`: architecture |
| [layers/](layers/README.md) | Recurrent and attention building blocks |

## Examples

```python
from pathlib import Path
from huggingface_hub import hf_hub_download
from tapnet.graphs.tapnext import TapNextGraphs

graphs = TapNextGraphs.from_checkpoint(Path(hf_hub_download("google/tapnet", "tapnextpp_512.ckpt")), frame_size=(512, 512))
```

Caller recipe (upstream `TAPNextPP.track_frame` and the TAPNext colabs):

1. **Frames**: RGB, resized to `frame_size` (256x256; 512x512 for `tapnextpp_512.ckpt`) with `F.interpolate(mode="bilinear", align_corners=False)`, scaled by `value / 255 * 2 - 1`, as `(3, H, W)`.
2. **Queries**: `[t, y, x]` with `t` the absolute frame index (integer) and `y, x` scaled from the original `(H0, W0)` by `256 / H0`, `256 / W0`. Outputs `[y, x]` scale back by `H0 / 256`, `W0 / 256`.
3. **Stream**: start from `graphs.step.initial_state(Q)` (all zeros) and call the step with `frame_index = 0, 1, 2, …`, feeding each `next_*` state to the next call. `frame_index == 0` resets the recurrence (upstream's first call); the state must start at zero on that frame.
4. **Queries on later frames**: all queries are known from the start. Before its frame a query gets the "unknown" token, on its frame the point token (learned token plus the sine-cosine embedding of its position) and after it the "mask" token, so the step tracks it from frame `t` on; outputs on frames before `t` carry no meaning. Upstream cannot add queries to a running state. Appending rows of zero state for a new query is possible but is not equivalent to upstream (which would have fed it unknown tokens since frame 0).
5. **Visibility**: `visible_logits > 0` (upstream default). The stricter colab rule is `sigmoid(visible_logits) * certainty > 0.5` with `certainty = TapNextCertainty(radius=8)(tracks, track_logits)`; `TapNextVisibilityRule` holds both.
6. **Offline and backward tracking**: run the stream over the whole video. For a query on frame `t > 0`, upstream's strided evaluation tracks frames before `t` by running the stream on the reversed video with the query at `T - 1 - t`, flipping the result back and taking it for frames `< t`.
