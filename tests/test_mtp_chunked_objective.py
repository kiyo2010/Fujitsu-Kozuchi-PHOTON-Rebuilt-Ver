"""Compare the tiled MTP loss to the public calibration objective."""
import pytest

from converter import has_explicit_calibration_options


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("cap", [None, 2.0])
def test_mtp_vocab_tiling_matches_dense_loss_gradient_and_top1(cached, cap):
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F
    from photon_adapter.mtp_chunked_objective import mtp_chunked_objective

    g = torch.Generator().manual_seed(994)
    raw = torch.randn(5, 4, generator=g) / 2
    teacher = torch.randn(5, 4, generator=g) / 2
    weight = torch.randn(11, 4, generator=g) / 2
    bias = torch.randn(11, generator=g) / 2
    # Repeat a vocabulary item across different tiles: first argmax wins.
    weight[8], bias[8] = weight[0].clone(), bias[0].clone()
    y = torch.tensor([0, 4, 10])
    keep = torch.tensor([True, False, True, False, True])

    def project(x):
        z = F.linear(x, weight, bias)
        return (z / cap).tanh() * cap if cap else z

    teacher_logits = project(teacher)
    fixed = teacher_logits.half() if cached else None
    t = fixed.float()[keep] if cached else teacher_logits[keep]
    dense_h = raw[keep].clone().requires_grad_(True)
    z = project(dense_h)
    expect = F.kl_div(z.log_softmax(-1), t.log_softmax(-1), log_target=True,
                      reduction="batchmean") + 0.1 * F.cross_entropy(z, y)
    expect.backward()
    for width in [1, 4, 16]:
        h = raw[keep].clone().requires_grad_(True)
        got, accuracy = mtp_chunked_objective(h, teacher[keep], y, weight, bias, fixed, keep,
                                             width=width, softcap=cap)
        got.backward()
        torch.testing.assert_close(got, expect, atol=3e-7, rtol=5e-6)
        torch.testing.assert_close(h.grad, dense_h.grad, atol=3e-7, rtol=5e-6)
        assert accuracy.item() == (z.argmax(-1) == t.argmax(-1)).float().mean().item()


def test_chunked_mtp_is_an_explicit_training_option():
    from argparse import Namespace

    assert not has_explicit_calibration_options(Namespace(mtp_vocab_chunk_size=0))
    assert has_explicit_calibration_options(Namespace(mtp_vocab_chunk_size=31))
