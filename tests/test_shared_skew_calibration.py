import math

import pytest

torch = pytest.importorskip("torch")
from photon_adapter.losses import isolated_qa_kl, shared_skew_kl


@pytest.mark.parametrize("a", [0.0, 0.1, 0.5, 0.95])
def test_shared_skew_matches_probability_formula_and_teacher_detaches(a):
    teacher = torch.tensor([[1.0, -2.0, 2.5], [-3.0, 2.0, 1.0]], dtype=torch.double, requires_grad=True)
    student = torch.tensor([[-2.0, 0.5, 1.0], [1.0, -1.5, 0.25]], dtype=torch.double, requires_grad=True)
    p, q = teacher.detach().softmax(-1), student.softmax(-1)
    exact = 0.5 * ((p * (p.log() - (a*p + (1-a)*q).log())).sum(-1) +
                   (q * (q.log() - (a*q + (1-a)*p).log())).sum(-1))
    got = shared_skew_kl(student, teacher, alpha=a, reduction="none")
    torch.testing.assert_close(got, exact, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(shared_skew_kl(student, teacher, alpha=a), exact.mean())
    got.sum().backward()
    assert teacher.grad is None
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0


def test_isolated_qa_cached_logits_keep_historical_default():
    student, teacher = torch.tensor([[1.5, 0.5]]), torch.tensor([[0.6, 1.4]])
    args = dict(model=None, student_prefix=None, teacher_embeds=None, response_start=1, response_ids=[1],
                student_logits=student, teacher_logits=teacher)
    matched = isolated_qa_kl(**args)
    baseline = torch.nn.functional.kl_div(student.log_softmax(-1), teacher.log_softmax(-1),
                                          log_target=True, reduction="batchmean")
    assert torch.equal(matched, baseline)
    candidate = isolated_qa_kl(**args, distill_loss="shared_skew_kl")
    assert torch.equal(candidate, shared_skew_kl(student, teacher))
    assert not torch.equal(candidate, baseline)


def test_disjoint_large_finite_logits_negative_guards():
    a = torch.tensor([[4000.0, -4000.0]], requires_grad=True)
    b = a.detach().flip(-1)
    y = shared_skew_kl(a,b,alpha=0.1)
    assert math.isfinite(y.item())
    assert y.item() == pytest.approx(-math.log(0.1), rel=1e-6)
    y.backward()
    assert torch.isfinite(a.grad).all()
    with pytest.raises(ValueError, match="finite"):
        shared_skew_kl(a, torch.tensor([[0.0,float("-inf")]]))
    with pytest.raises(ValueError, match="matching"):
        shared_skew_kl(a, torch.tensor([[0.0, 1.0, 2.0]]))
    with pytest.raises(ValueError, match="alpha"):
        shared_skew_kl(a, b, alpha=float("nan"))
