from enum import Enum

from tapnet.graphs.checkpoints.hub_file import HubFile

_REPOSITORY = "google/tapnet"
_MIRROR = "https://storage.googleapis.com"


class Checkpoint(Enum):
    """Upstream PyTorch checkpoints the graphs load unchanged."""

    TAPIR = HubFile(_REPOSITORY, "tapir_checkpoint_panning.pt", f"{_MIRROR}/dm-tapnet/tapir_checkpoint_panning.pt")
    """Offline TAPIR (no extra convolutions, pyramid level 0)."""
    BOOTSTAPIR = HubFile(
        _REPOSITORY, "bootstapir_checkpoint_v2.pt", f"{_MIRROR}/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt"
    )
    """Offline BootsTAPIR."""
    CAUSAL_BOOTSTAPIR = HubFile(
        _REPOSITORY,
        "causal_bootstapir_checkpoint.pt",
        f"{_MIRROR}/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt",
    )
    """Online (causal) BootsTAPIR."""
    BOOTSTAPNEXT = HubFile(_REPOSITORY, "bootstapnext.pth", f"{_MIRROR}/dm-tapnet/tapnext/bootstapnext_ckpt.npz")
    """BootsTAPNext as a PyTorch state dict (the mirror holds the equivalent JAX ``.npz``)."""
    TAPNEXTPP = HubFile(_REPOSITORY, "tapnextpp_ckpt.pt", f"{_MIRROR}/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt")
    """TAPNext++ for 256x256 frames."""
    TAPNEXTPP_512 = HubFile(_REPOSITORY, "tapnextpp_512.ckpt", f"{_MIRROR}/gresearch/tapnextpp/tapnextpp_512.ckpt")
    """TAPNext++ fine-tuned for 512x512 frames."""
