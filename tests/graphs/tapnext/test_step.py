import pytest
import torch

from tapnet.graphs.conventions import CoordinateOrder
from tapnet.graphs.tapnext import TapNextStep

from .reference import SMALL_CONFIG, network_from_upstream, random_queries, run_step, run_upstream, small_upstream_model


@pytest.mark.parametrize("scale", [1, 2])
def test_step_matches_upstream_online_tracking(scale: int) -> None:
    model = small_upstream_model()
    step = TapNextStep(network_from_upstream(model, SMALL_CONFIG), (64 * scale, 64 * scale))
    video = torch.rand(5, 64 * scale, 64 * scale, 3) * 2 - 1
    queries = random_queries(6, 5, SMALL_CONFIG.image_size)

    expected = run_upstream(model, video, queries)
    actual = run_step(step, video, queries)

    for expected_tensor, actual_tensor in zip(expected, actual, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, atol=1e-4, rtol=1e-4)


def test_conventions_and_state_shapes() -> None:
    step = TapNextStep(network_from_upstream(small_upstream_model(), SMALL_CONFIG), (128, 128))
    state = step.initial_state(3)
    assert step.num_patches == 256
    assert state.video_convolution_state.shape == (256, 2, 3, 64)
    assert state.query_recurrent_state.shape == (3, 2, 64)
    assert step.conventions.track_order is CoordinateOrder.YX
    assert step.conventions.coordinate_space_size == (64, 64)


def test_rejects_frame_size_not_multiple_of_patch() -> None:
    with pytest.raises(ValueError, match="multiple"):
        TapNextStep(network_from_upstream(small_upstream_model(), SMALL_CONFIG), (60, 64))
