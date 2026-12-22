import torch

from tapnet.graphs.tapnext import TapNextConfig, TapNextNetwork, TapNextStep
from tapnet.tapnext import tapnext_torch

SMALL_CONFIG = TapNextConfig(image_size=(64, 64), width=64, num_heads=4, lru_width=64, depth=2)


def small_upstream_model(seed: int = 0) -> tapnext_torch.TAPNext:
    """Build a small upstream TAPNext with random weights (upstream leaves some parameters uninitialized)."""
    generator = torch.Generator().manual_seed(seed)
    model = tapnext_torch.TAPNext(
        image_size=SMALL_CONFIG.image_size,
        width=SMALL_CONFIG.width,
        num_heads=SMALL_CONFIG.num_heads,
        lru_width=SMALL_CONFIG.lru_width,
        depth=SMALL_CONFIG.depth,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)
    return model.eval()


def network_from_upstream(model: tapnext_torch.TAPNext, config: TapNextConfig) -> TapNextNetwork:
    network = TapNextNetwork(config)
    network.load_state_dict(model.state_dict())
    return network.eval()


def run_upstream(
    model: tapnext_torch.TAPNext, video: torch.Tensor, query_points: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run upstream online tracking; video (T, H, W, 3), queries (Q, 3). Returns per-frame stacked outputs."""
    tracks: list[torch.Tensor] = []
    track_logits: list[torch.Tensor] = []
    visible_logits: list[torch.Tensor] = []
    state = None
    with torch.no_grad():
        for index in range(video.shape[0]):
            frame = video[None, index : index + 1]
            if state is None:
                outputs = model(video=frame, query_points=query_points[None])
            else:
                outputs = model(video=frame, state=state)
            frame_tracks, frame_track_logits, frame_visible_logits, state = outputs
            tracks.append(frame_tracks[0, 0])
            track_logits.append(frame_track_logits[0, 0])
            visible_logits.append(frame_visible_logits[0, 0, :, 0])
    return torch.stack(tracks), torch.stack(track_logits), torch.stack(visible_logits)


def run_step(
    step: TapNextStep, video: torch.Tensor, query_points: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the stateless step over video (T, H, W, 3)."""
    state = step.initial_state(query_points.shape[0]).as_inputs()
    tracks: list[torch.Tensor] = []
    track_logits: list[torch.Tensor] = []
    visible_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for index in range(video.shape[0]):
            outputs = step(video[index].permute(2, 0, 1), query_points, torch.tensor(index, dtype=torch.int64), **state)
            tracks.append(outputs[0])
            track_logits.append(outputs[1])
            visible_logits.append(outputs[2])
            state = dict(zip(TapNextStep.input_names[3:], outputs[3:], strict=True))
    return torch.stack(tracks), torch.stack(track_logits), torch.stack(visible_logits)


def random_queries(num_queries: int, num_frames: int, size: tuple[int, int], seed: int = 1) -> torch.Tensor:
    """Queries [t, y, x] spread over the frames (including later frames)."""
    generator = torch.Generator().manual_seed(seed)
    times = torch.arange(num_queries) % num_frames
    positions = torch.rand(num_queries, 2, generator=generator) * torch.tensor(size, dtype=torch.float32)
    return torch.cat([times[:, None].float(), positions], dim=1)
