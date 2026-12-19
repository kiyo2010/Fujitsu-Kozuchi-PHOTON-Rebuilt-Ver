"""Exact-form MTP cross-entropy + forward KL with vocabulary-tiled workspace.

Adapted from the chunked log-sum-exp idea in community PR #96. No gradient
filtering is implemented. The language-model projection is frozen.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _logits(hidden, weight, bias, softcap):
    z = F.linear(hidden, weight, bias)
    return (z / softcap).tanh() * softcap if softcap > 0 else z


class _MtpChunkedObjective(torch.autograd.Function):
    @staticmethod
    def forward(ctx, draft, teacher, targets, weight, bias, cached, selected, width, softcap):
        n, vocab = len(draft), len(weight)

        def rows(a, b):
            w = weight[a:b]
            c = bias[a:b] if bias is not None else None
            zs = _logits(draft, w, c, softcap)
            zt = (_logits(teacher, w, c, softcap) if cached is None
                  else cached[:, a:b][selected].to(dtype=torch.float32))
            return zs, zt

        lse = [draft.new_full((n,), -torch.inf, dtype=torch.float64) for _ in range(2)]
        best = [draft.new_full((n,), -torch.inf) for _ in range(2)]
        idx = [targets.new_zeros(n) for _ in range(2)]
        for a in range(0, vocab, width):
            b = min(vocab, a + width)
            for i, z in enumerate(rows(a, b)):
                lse[i] = torch.logaddexp(lse[i], z.double().logsumexp(-1))
                maxima, column = z.max(-1)
                better = maxima > best[i]
                idx[i] = torch.where(better, column + a, idx[i])
                best[i] = torch.maximum(best[i], maxima)

        ce = draft.new_zeros(n, dtype=torch.float64)
        kl = torch.zeros_like(ce)
        for a in range(0, vocab, width):
            b = min(vocab, a + width)
            zs, zt = rows(a, b)
            lp_s = zs.double() - lse[0][:, None]
            lp_t = zt.double() - lse[1][:, None]
            kl += (lp_t.exp() * (lp_t - lp_s)).sum(-1)
            column = (targets - a).clamp(0, b - a - 1)
            hit = (targets >= a) & (targets < b)
            ce -= torch.where(hit, lp_s.gather(1, column[:, None])[:, 0], 0)

        ctx.save_for_backward(draft, teacher, targets, weight, bias, cached, selected, *lse)
        ctx.width, ctx.softcap = width, softcap
        correct = (idx[0] == idx[1]).float().mean()
        ctx.mark_non_differentiable(correct)
        return (kl + 0.1 * ce).mean().to(dtype=torch.float32), correct

    @staticmethod
    def backward(ctx, grad_loss, _grad_accuracy):
        draft, teacher, targets, weight, bias, cached, selected, lse_s, lse_t = ctx.saved_tensors
        grad = torch.zeros_like(draft)
        for a in range(0, len(weight), ctx.width):
            b = min(len(weight), a + ctx.width)
            w = weight[a:b]
            c = bias[a:b] if bias is not None else None
            zs = _logits(draft, w, c, ctx.softcap)
            zt = (_logits(teacher, w, c, ctx.softcap) if cached is None
                  else cached[:, a:b][selected].to(dtype=torch.float32))
            gz = 1.1 * (zs.double() - lse_s[:, None]).exp() - (zt.double() - lse_t[:, None]).exp()
            hit = (targets >= a) & (targets < b)
            gz[hit, targets[hit] - a] -= 0.1
            if ctx.softcap > 0:
                gz *= 1.0 - (zs.double() / ctx.softcap).square()
            gz *= grad_loss.double() / len(draft)
            grad.add_(gz.float().matmul(w))
        return grad, None, None, None, None, None, None, None, None


def mtp_chunked_objective(draft, teacher, targets, weight, bias, cached, selected, *, width, softcap):
    """CPU FP32-only bounded calculation, preserving any existing teacher cache."""
    if any(t.device.type != "cpu" for t in (draft, teacher, targets, weight, selected)):
        raise ValueError("chunked MTP vocabulary currently requires CPU calibration")
    if not 1 <= width <= 4096 or not len(draft):
        raise ValueError("invalid chunked MTP vocabulary width or empty target")
    if bool(((targets < 0) | (targets >= len(weight))).any()):
        raise ValueError("MTP target is outside the frozen output vocabulary")
    if weight.requires_grad or (bias is not None and bias.requires_grad):
        raise ValueError("chunked MTP vocabulary requires a frozen output head")
    return _MtpChunkedObjective.apply(draft.float(), teacher.float(), targets, weight.float(),
                                      bias.float() if bias is not None else None, cached,
                                      selected, width, float(softcap or 0))
