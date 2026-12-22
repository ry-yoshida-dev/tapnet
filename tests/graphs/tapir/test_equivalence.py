from typing import cast

import pytest
import torch

from tapnet.graphs.tapir import CausalTapirGraphs, TapirConfig, TapirGraphs
from tapnet.torch import utils as upstream_utils

from .reference import (
    SMALL_RESOLUTION,
    max_differences,
    random_queries,
    random_video,
    run_graphs_causal,
    run_graphs_offline,
    run_upstream_causal,
    run_upstream_offline,
    small_upstream_model,
)

TOLERANCE = 1e-4


@pytest.mark.parametrize(("pyramid_level", "is_extra_convolutions"), [(1, True), (0, False)])
@pytest.mark.parametrize("scale", [1, 2])
def test_offline_graphs_match_upstream(pyramid_level: int, is_extra_convolutions: bool, scale: int) -> None:
    torch.set_num_threads(4)
    model = small_upstream_model(pyramid_level=pyramid_level, is_extra_convolutions=is_extra_convolutions)
    size = (SMALL_RESOLUTION[0] * scale, SMALL_RESOLUTION[1] * scale)
    graphs = TapirGraphs.from_model(model, TapirConfig.for_video_size(size, SMALL_RESOLUTION))
    video = random_video(4, size)
    queries = random_queries(5, 4, size)

    expected = run_upstream_offline(model, video, queries)
    actual = run_graphs_offline(graphs, video, queries)
    print("offline max abs diff (tracks, occlusion, expected distance):", max_differences(actual, expected))
    torch.testing.assert_close(actual.tracks, expected.tracks, atol=TOLERANCE * scale, rtol=0)
    torch.testing.assert_close(actual.occlusion_logits, expected.occlusion_logits, atol=TOLERANCE, rtol=TOLERANCE)
    torch.testing.assert_close(
        actual.expected_distance_logits, expected.expected_distance_logits, atol=TOLERANCE, rtol=TOLERANCE
    )


@pytest.mark.parametrize("scale", [1, 2])
def test_causal_graphs_match_upstream(scale: int) -> None:
    torch.set_num_threads(4)
    model = small_upstream_model(is_causal=True)
    size = (SMALL_RESOLUTION[0] * scale, SMALL_RESOLUTION[1] * scale)
    graphs = CausalTapirGraphs.from_model(model, TapirConfig.for_video_size(size, SMALL_RESOLUTION))
    video = random_video(4, size)
    queries = random_queries(5, 1, size)

    expected = run_upstream_causal(model, video, queries)
    actual = run_graphs_causal(graphs, video, queries)
    print("causal max abs diff (tracks, occlusion, expected distance):", max_differences(actual, expected))
    torch.testing.assert_close(actual.tracks, expected.tracks, atol=TOLERANCE * scale, rtol=0)
    torch.testing.assert_close(actual.occlusion_logits, expected.occlusion_logits, atol=TOLERANCE, rtol=TOLERANCE)
    torch.testing.assert_close(
        actual.expected_distance_logits, expected.expected_distance_logits, atol=TOLERANCE, rtol=TOLERANCE
    )


def test_query_added_mid_stream_matches_fresh_state() -> None:
    torch.set_num_threads(4)
    graphs = CausalTapirGraphs.from_model(
        small_upstream_model(is_causal=True), TapirConfig.for_video_size(SMALL_RESOLUTION, SMALL_RESOLUTION)
    )
    video = random_video(3, SMALL_RESOLUTION)
    queries = random_queries(3, 1, SMALL_RESOLUTION)
    with torch.no_grad():
        low, high = graphs.query_encoder(video[0:1], queries)
        state = graphs.initial_state(3).as_inputs()
        for index in range(2):
            outputs = graphs.step(video[index], low, high, **state)
            state = {"input_history": outputs[3], "hidden_history": outputs[4]}
        # Append a new query with zero state; existing queries are unaffected by it.
        new_low, new_high = graphs.query_encoder(video[2:3], random_queries(1, 1, SMALL_RESOLUTION, seed=7))
        fresh = graphs.initial_state(1).as_inputs()
        grown = {name: torch.cat([state[name], fresh[name]]) for name in state}
        with_new = graphs.step(video[2], torch.cat([low, new_low]), torch.cat([high, new_high]), **grown)
        without_new = graphs.step(video[2], low, high, **state)
    torch.testing.assert_close(with_new[0][:3], without_new[0], atol=1e-5, rtol=0)


@pytest.mark.parametrize("size", [(256, 256), (512, 512), (480, 640), (720, 1280), (300, 200)])
def test_default_resolutions_match_upstream(size: tuple[int, int]) -> None:
    resolutions = cast("list[tuple[int, int]]", upstream_utils.generate_default_resolutions(size, (256, 256)))
    expected = [tuple(resolution) for resolution in resolutions]
    assert list(TapirConfig.for_video_size(size).refinement_resolutions) == expected


def test_config_levels() -> None:
    config = TapirConfig.for_video_size((512, 512))
    assert config.level_resolutions == ((256, 256), (256, 256), (512, 512))
    assert config.refinement_level_count == 2
    with pytest.raises(ValueError, match="multiples of 8"):
        TapirConfig(refinement_resolutions=((250, 256),))
