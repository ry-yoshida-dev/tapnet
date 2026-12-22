# checkpoints

## Overview

The released PyTorch checkpoints the graphs load, as Hugging Face Hub files of `google/tapnet` with their Google Cloud Storage mirrors. Nothing here downloads; pass `hub_url` or `repository_id` and `filename` to the downloader of your choice.

## Components

| Component | Responsibility |
|---|---|
| [checkpoint.py](checkpoint.py) | `Checkpoint`: enumeration of the checkpoints |
| [hub_file.py](hub_file.py) | `HubFile`: repository, file name and mirror URL of one checkpoint |

## Examples

```python
from huggingface_hub import hf_hub_download
from tapnet.graphs.checkpoints import Checkpoint

file = Checkpoint.BOOTSTAPIR.value
path = hf_hub_download(file.repository_id, file.filename)
```
