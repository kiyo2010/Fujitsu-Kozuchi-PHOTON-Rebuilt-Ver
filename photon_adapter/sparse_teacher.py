"""Top-k + one exact combined tail category for teacher-forced ICAE training.

This changes the objective when k < vocabulary, which is why it is never a
replacement for the existing exact dense teacher cache. Its cache footprint
can fall without changing the full vocabulary student projection cost.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class PackedTeacher:
    indices: torch.Tensor
    log_probs: torch.Tensor
    tail_log: torch.Tensor | None
    vocab: int

    @property
    def nbytes(self):
        return sum(x.numel()*x.element_size() for x in (self.indices,self.log_probs,self.tail_log) if x is not None)

    def to(self, device, *, copy=False):
        return PackedTeacher(self.indices.to(device=device, copy=copy).contiguous(),
                             self.log_probs.to(device=device, copy=copy).contiguous(),
                             None if self.tail_log is None else self.tail_log.to(device=device, copy=copy).contiguous(),
                             self.vocab)


@torch.no_grad()
def pack_teacher(logits, k, required=None):
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.numel():
        raise ValueError("teacher logits need non-empty [rows,vocabulary]")
    if not torch.isfinite(logits).all():
        raise ValueError("teacher logits must be finite")
    vocab = logits.shape[1]
    if not 1 <= k <= vocab or vocab > (1 << 31) - 1:
        raise ValueError("invalid number of retained teacher logits")
    values = logits.double() if logits.dtype == torch.float64 else logits.float()
    indices = values.topk(k, dim=-1).indices
    if required is not None:
        required = required.to(device=values.device, dtype=torch.long)
        if required.shape != values.shape[:1] or not ((required >= 0) & (required < vocab)).all():
            raise ValueError("one valid training target ID is required per row")
        present = indices.eq(required[:, None]).any(dim=-1)
        indices[:, -1] = torch.where(present, indices[:, -1], required)
    lse = torch.logsumexp(values, dim=-1)
    top = values.gather(1, indices) - lse[:, None]
    tail = None
    if k < vocab:
        # Take logsumexp over the complement directly, never 1 - summed mass.
        tail = torch.logsumexp(values.scatter(1,indices,float("-inf")), dim=-1) - lse
    return PackedTeacher(indices.to(dtype=torch.int32),top,tail,vocab)


def sparse_tail_kl(student, packed):
    """Forward KL over the fixed retained token bins and their combined tail."""
    if student.ndim != 2 or student.shape != (packed.indices.shape[0],packed.vocab):
        raise ValueError("student and packed teacher dimensions differ")
    if not student.is_floating_point() or not torch.isfinite(student).all():
        raise ValueError("student logits must be finite")
    values = student.to(dtype=packed.log_probs.dtype)
    indices = packed.indices.long()
    lse = torch.logsumexp(values, dim=-1)
    selected = values.gather(1,indices) - lse[:, None]
    score = F.kl_div(selected,packed.log_probs,log_target=True,reduction="batchmean")
    if packed.tail_log is not None:
        complement = torch.logsumexp(values.scatter(1,indices,float("-inf")), dim=-1) - lse
        score = score + F.kl_div(complement,packed.tail_log,log_target=True,reduction="batchmean")
    return score
