import os
from pathlib import Path

from tapnet.graphs.checkpoints import Checkpoint


def download_checkpoint(checkpoint: Checkpoint) -> Path:
    """Download a checkpoint into the Hugging Face cache, without telemetry."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # huggingface_hub leaves a tqdm type argument of an overload unannotated.
    from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]

    return Path(hf_hub_download(checkpoint.value.repository_id, checkpoint.value.filename))
