"""Minimal LoRA injection for ICAE-style encoders (no peft dependency)."""
from __future__ import annotations

import math

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None

from photon_adapter.lora import compute_lora_scale


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"lora_inject requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


def build_lora_plus_groups(params, modules, lr: float, ratio: float):
    """Use a distinct positive learning rate for the existing LoRA B matrices."""
    if not (math.isfinite(lr) and lr > 0 and math.isfinite(ratio) and ratio > 0 and 0.0 < (lr * ratio) < math.inf):
        raise ValueError("LoRA+ learning rates and ratio must be finite and positive")
    all_params = list(params)
    seen = {id(p) for p in all_params}
    b_ids = {id(m.lora_B) for m in modules}
    if len(seen) != len(all_params) or not b_ids or not b_ids <= seen:
        raise ValueError("LoRA+ requires unique parameters and active LoRA B matrices")
    other = [p for p in all_params if id(p) not in b_ids]
    b = [p for p in all_params if id(p) in b_ids]
    return [
        {"params": other, "lr": lr, "name": "memory_and_lora_A"},
        {"params": b, "lr": lr * ratio, "name": "lora_B"},
    ]


if nn is not None:

    class LoRALinear(nn.Module):
        """Frozen base Linear + low-rank residual with zero-overhead merge/unmerge."""

        def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
            _require_torch()
            super().__init__()
            if rank < 1:
                raise ValueError("LoRA rank must be >= 1")
            self.base = base
            for param in self.base.parameters():
                param.requires_grad_(False)
            in_features = base.in_features
            out_features = base.out_features
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = compute_lora_scale(alpha, rank)
            self.scaling = self.scale  # backward-compatible alias
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
            nn.init.zeros_(self.lora_B)
            self.enabled = True
            self.merged = False
            self.register_buffer("_merged_weight", None, persistent=False)

        def _delta_weight(self) -> "torch.Tensor":
            base_w = self.base.weight
            a = self.lora_A
            b = self.lora_B
            delta = torch.matmul(b.float(), a.float())
            if self.scaling != 1.0:
                delta = delta * self.scaling
            return delta.to(device=base_w.device, dtype=base_w.dtype)

        def merge_weights(self) -> bool:
            """Optionally materialize a fused eval weight without changing the frozen base."""
            if self.merged:
                return False
            with torch.no_grad():
                self._merged_weight = self.base.weight + self._delta_weight()
            self.merged = True
            return True

        def unmerge_weights(self) -> bool:
            """Discard the derived fused matrix; the base was never changed."""
            if not self.merged:
                return False
            self._merged_weight = None
            self.merged = False
            return True

        def train(self, mode: bool = True):
            if mode and self.merged:
                self.unmerge_weights()
            return super().train(mode)

        def _load_from_state_dict(self, *args, **kwargs):
            self.unmerge_weights()
            return super()._load_from_state_dict(*args, **kwargs)

        def _lora_delta(self, x: "torch.Tensor") -> "torch.Tensor":
            a = self.lora_A
            b = self.lora_B
            if a.dtype != x.dtype or a.device != x.device:
                a = a.to(device=x.device, dtype=x.dtype)
            if b.dtype != x.dtype or b.device != x.device:
                b = b.to(device=x.device, dtype=x.dtype)
            return (x @ a.transpose(0, 1) @ b.transpose(0, 1)) * self.scaling

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            if self.merged and self.enabled:
                return F.linear(x, self._merged_weight, self.base.bias)
            result = self.base(x)
            return result + self._lora_delta(x) if self.enabled else result


    def inject_lora_attention(
        model: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    ) -> list[LoRALinear]:
        """Replace attention projections with LoRALinear. Returns trainable LoRA modules."""
        _require_torch()
        created: list[LoRALinear] = []
        backbone = getattr(model, "model", model)
        layers = getattr(backbone, "layers", None)
        if layers is None:
            raise ValueError("model has no .model.layers; cannot inject LoRA")
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for name in target_modules:
                module = getattr(attn, name, None)
                if module is None or not isinstance(module, nn.Linear):
                    continue
                wrapped = LoRALinear(module, rank=rank, alpha=alpha)
                setattr(attn, name, wrapped)
                created.append(wrapped)
        if not created:
            raise ValueError("no attention projections were wrapped with LoRA")
        return created


    def unwrap_lora_attention(model: nn.Module) -> int:
        """Restore original frozen nn.Linear projections wrapped by inject_lora_attention."""
        _require_torch()
        restored = 0
        backbone = getattr(model, "model", model)
        layers = getattr(backbone, "layers", None)
        if layers is None:
            return 0
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            for name, module in list(attn.named_children()):
                if isinstance(module, LoRALinear):
                    setattr(attn, name, module.base)
                    restored += 1
        return restored


    def set_lora_enabled(lora_modules: list[LoRALinear], enabled: bool) -> None:
        for module in lora_modules:
            module.enabled = enabled


    def merge_lora_modules(lora_modules: list[LoRALinear]) -> int:
        """Merge all unmerged LoRALinear wrappers in-place; returns number merged."""
        return sum(1 for module in lora_modules if module.merge_weights())


    def unmerge_lora_modules(lora_modules: list[LoRALinear]) -> int:
        """Unmerge all merged LoRALinear wrappers in-place; returns number unmerged."""
        return sum(1 for module in lora_modules if module.unmerge_weights())

else:  # pragma: no cover

    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    def inject_lora_attention(*args, **kwargs):
        _require_torch()

    def unwrap_lora_attention(*args, **kwargs):
        _require_torch()

    def set_lora_enabled(*args, **kwargs):
        _require_torch()

    def merge_lora_modules(*args, **kwargs):
        _require_torch()

    def unmerge_lora_modules(*args, **kwargs):
        _require_torch()
