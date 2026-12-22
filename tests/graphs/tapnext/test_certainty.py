import pytest
import torch

from tapnet.graphs.tapnext import TapNextCertainty, TapNextVisibilityRule
from tapnet.tapnext import tapnext_torch_utils


@pytest.mark.parametrize("radius", [4, 8])
def test_certainty_matches_upstream(radius: int) -> None:
    generator = torch.Generator().manual_seed(0)
    # Include positions near both borders, where upstream shifts the window.
    tracks = torch.cat(
        [torch.rand(10, 2, generator=generator) * 256, torch.tensor([[0.2, 255.9], [255.5, 1.0], [3.0, 252.0]])]
    )
    track_logits = torch.randn(tracks.shape[0], 512, generator=generator) * 3
    expected: torch.Tensor = tapnext_torch_utils.tracker_certainty(tracks[None], track_logits[None], radius)[0, :, 0]
    actual = TapNextCertainty(radius)(tracks, track_logits)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_certainty_keeps_leading_shape() -> None:
    certainty = TapNextCertainty()(torch.rand(4, 3, 2) * 256, torch.randn(4, 3, 512))
    assert certainty.shape == (4, 3)


def test_visibility_rule() -> None:
    rule = TapNextVisibilityRule()
    logits = torch.tensor([-1.0, 0.5, 3.0])
    assert rule.is_visible(logits).tolist() == [False, True, True]
    assert rule.is_visible_and_certain(logits, torch.tensor([1.0, 1.0, 0.2])).tolist() == [False, True, False]
