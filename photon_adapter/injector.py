"""Condition injectors: Soft Prompt (compatible path) and Cross-Attention (Phase 2+)."""
from __future__ import annotations

from typing import Literal

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "photon_adapter injectors require torch; "
            f"import failed: {_IMPORT_ERROR}"
        ) from _IMPORT_ERROR


InjectorKind = Literal["soft_prompt", "cross_attention"]


if nn is not None:

    class SoftPromptInjector(nn.Module):
        """Prefix soft tokens ahead of the live prompt (existing HierGen-compatible path)."""

        def __init__(self, width: int, soft_tokens: int):
            _require_torch()
            super().__init__()
            self.width = width
            self.soft_tokens = soft_tokens
            self._pos_cache: dict[tuple, "torch.Tensor"] = {}
            self._mask_cache: dict[tuple, "torch.Tensor"] = {}

        def _ensure_pos_buffer(
            self,
            total_len: int,
            *,
            device=None,
            dtype=None,
        ) -> "torch.Tensor":
            target_dtype = torch.long if dtype is None else dtype
            key = (device, target_dtype)
            buf = self._pos_cache.get(key)
            if buf is None or buf.shape[0] < total_len:
                buf = torch.arange(total_len, device=device, dtype=target_dtype)
                self._pos_cache[key] = buf
            return buf

        def position_ids(
            self,
            live_len: int,
            *,
            batch_size: int = 1,
            device=None,
            dtype=None,
        ) -> "torch.Tensor":
            """Return zero-copy cached position IDs for ``[soft_tokens || live_len]``."""
            total_len = self.soft_tokens + live_len
            buf = self._ensure_pos_buffer(total_len, device=device, dtype=dtype)
            return buf[:total_len].unsqueeze(0).expand(batch_size, total_len)

        def slot_indices(
            self,
            live_len: int,
            *,
            device=None,
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            """Return cached ``(soft_indices, live_indices)`` slices without reallocating."""
            total_len = self.soft_tokens + live_len
            buf = self._ensure_pos_buffer(total_len, device=device, dtype=torch.long)
            return buf[: self.soft_tokens], buf[self.soft_tokens : total_len]

        def attention_mask(
            self,
            live_mask: "torch.Tensor",
        ) -> "torch.Tensor":
            """Prepend cached soft-token ones mask to ``live_mask`` with minimal allocation."""
            batch = live_mask.shape[0]
            key = (live_mask.device, live_mask.dtype)
            ones = self._mask_cache.get(key)
            if ones is None or ones.shape[1] != self.soft_tokens:
                ones = torch.ones(
                    (1, self.soft_tokens),
                    dtype=live_mask.dtype,
                    device=live_mask.device,
                )
                self._mask_cache[key] = ones
            soft_mask = ones.expand(batch, self.soft_tokens)
            return torch.cat((soft_mask, live_mask), dim=-1)

        def forward(
            self,
            soft: "torch.Tensor",
            live_embeds: "torch.Tensor",
            *,
            out: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            if soft.shape[-1] != self.width or soft.shape[-2] != self.soft_tokens:
                raise ValueError("soft prompt shape mismatch")
            if soft.dtype != live_embeds.dtype or soft.device != live_embeds.device:
                soft = soft.to(device=live_embeds.device, dtype=live_embeds.dtype)
            if live_embeds.shape[-2] == 0:
                if out is not None:
                    out.copy_(soft)
                    return out
                return soft
            if out is not None:
                return torch.cat((soft, live_embeds), dim=-2, out=out)
            return torch.cat((soft, live_embeds), dim=-2)

        def export_prefix_tensors(self, soft: "torch.Tensor") -> dict:
            """Map a single soft prompt batch row into sidecar-like prefix tensors."""
            row = soft[0].detach()
            if row.dtype != torch.float32 or row.device.type != "cpu":
                row = row.to(device="cpu", dtype=torch.float32)
            return {
                "soft_prompt": row.contiguous().numpy(),
                "prefix_tokens": self.soft_tokens,
            }


    class CrossAttentionInjector(nn.Module):
        """Lightweight cross-attention from frozen LLM queries into encoder memories.

        Uses ``F.scaled_dot_product_attention`` (FlashAttention / memory-efficient SDPA)
        and supports pre-projected ``cached_kv`` for repeated decode steps.
        """

        def __init__(self, width: int, heads: int = 8, dropout: float = 0.0, *, fused: bool = False):
            _require_torch()
            super().__init__()
            if width % heads != 0:
                raise ValueError("width must be divisible by heads")
            self.width = width
            self.heads = heads
            self.head_dim = width // heads
            self.dropout = dropout
            self.fused = bool(fused)
            if self.fused:
                self.q_proj = nn.Linear(width, width, bias=False)
                self.kv_proj = nn.Linear(width, 2 * width, bias=False)
                self.out_proj = nn.Linear(width, width, bias=False)
            else:
                self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
            self.out_norm = nn.LayerNorm(width)

        def project_kv(self, soft: "torch.Tensor"):
            if not self.fused:
                raise ValueError("preprojected cross-attention KV requires fused=True")
            b, s, _ = soft.shape
            kv = self.kv_proj(soft).view(b, s, 2, self.heads, self.head_dim)
            return kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

        def forward(
            self,
            soft: "torch.Tensor",
            live_embeds: "torch.Tensor",
            cached_kv=None,
        ) -> "torch.Tensor":
            if soft.dtype != live_embeds.dtype or soft.device != live_embeds.device:
                soft = soft.to(device=live_embeds.device, dtype=live_embeds.dtype)
            if not self.fused:
                if cached_kv is not None:
                    raise ValueError("preprojected cross-attention KV requires fused=True")
                mixed, _ = self.attn(live_embeds, soft, soft, need_weights=False)
                return self.out_norm(live_embeds + mixed)
            # Queries from the live prompt attend to compressed memories via fused SDPA.
            b, l, d = live_embeds.shape
            q = self.q_proj(live_embeds).view(b, l, self.heads, self.head_dim).transpose(1, 2)
            if cached_kv is not None:
                k, v = cached_kv
            else:
                k, v = self.project_kv(soft.to(dtype=live_embeds.dtype))
            mixed = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0,
            ).transpose(1, 2).reshape(b, l, d)
            return self.out_norm(live_embeds + self.out_proj(mixed))


    class ConditionInjector(nn.Module):
        """Factory wrapper selecting Soft Prompt or Cross-Attention injection."""

        def __init__(
            self,
            width: int,
            soft_tokens: int,
            kind: InjectorKind = "soft_prompt",
            heads: int = 8,
        ):
            _require_torch()
            super().__init__()
            self.kind = kind
            if kind == "soft_prompt":
                self.impl = SoftPromptInjector(width, soft_tokens)
            elif kind == "cross_attention":
                self.impl = CrossAttentionInjector(width, heads=heads)
            else:
                raise ValueError(f"unknown injector kind: {kind}")

        def forward(
            self,
            soft: "torch.Tensor",
            live_embeds: "torch.Tensor",
            *,
            out: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            if out is not None and isinstance(self.impl, SoftPromptInjector):
                return self.impl(soft, live_embeds, out=out)
            return self.impl(soft, live_embeds)

else:  # pragma: no cover

    class SoftPromptInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class CrossAttentionInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class ConditionInjector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
