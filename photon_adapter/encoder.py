"""Hierarchical encoder that compresses long prompts into few soft tokens."""
from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover - optional until training
    torch = None
    nn = None
    F = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "photon_adapter encoder training requires torch; "
            f"import failed: {_IMPORT_ERROR}"
        ) from _IMPORT_ERROR


def to_soft_param_stats(
    width: int,
    soft_tokens: int,
    bottleneck_dim: int | None = None,
) -> dict[str, int | float]:
    """Return exact parameter and FLOP counts for dense vs. low-rank ``to_soft``."""
    if width < 1 or soft_tokens < 1:
        raise ValueError("width and soft_tokens must be >= 1")
    dense_params = width * (soft_tokens * width)
    if bottleneck_dim is None:
        active_params = dense_params
    else:
        if bottleneck_dim < 1:
            raise ValueError("bottleneck_dim must be >= 1")
        active_params = width * bottleneck_dim + bottleneck_dim * (soft_tokens * width)
    # Each linear projection performs 2 * params FLOPs (multiply-add) per sample.
    return {
        "dense_params": dense_params,
        "active_params": active_params,
        "dense_flops_per_sample": 2 * dense_params,
        "active_flops_per_sample": 2 * active_params,
        "param_reduction_ratio": dense_params / active_params,
        "memory_saved_bytes_fp32": (dense_params - active_params) * 4,
    }


if nn is not None:

    class PerceiverChunkBottleneck(nn.Module):
        """Learn short within-chunk summaries, excluding nonexistent pad tokens."""
        def __init__(self, width: int, chunk: int, slots: int, key_dim: int):
            super().__init__()
            if not (1 <= slots < chunk and key_dim > 0 and width > 0):
                raise ValueError("Perceiver slots must compress the chunk; dimensions must be positive")
            self.chunk = chunk
            self.slots = slots
            self.width = width
            self.key_dim = key_dim
            self.keys = nn.Linear(width,key_dim,bias=False)
            self.query = nn.Parameter(torch.empty(slots,key_dim))
            nn.init.normal_(self.query,std=key_dim ** -0.5)

        def forward(self, embeddings):
            batch, seq, width = embeddings.shape
            if width != self.width or seq < 1:
                raise ValueError("Perceiver chunking requires nonempty same-width embeddings")
            pad = (-seq) % self.chunk
            mask = torch.arange(seq + pad,device=embeddings.device).view(-1,self.chunk) < seq
            grouped = F.pad(embeddings,(0,0,0,pad)).reshape(batch,-1,self.chunk,width)
            keys = self.keys(grouped.to(dtype=self.keys.weight.dtype))
            logits = torch.einsum("bcnd,sd->bcsn",keys.float(),self.query.float()) * (self.key_dim ** -0.5)
            prob = logits.masked_fill(~mask[None,:,None,:],-torch.inf).softmax(-1)
            slots = torch.einsum("bcsn,bcnw->bcsw",prob,grouped.float())
            return slots.reshape(batch,-1,width)


    class HierarchicalEncoder(nn.Module):
        """Multi-stage chunk compressor (ICAE-style) with recursive consistency.

        Default schedule compresses groups of ``group`` vectors per stage until
        at most ``soft_tokens`` states remain, then projects to soft prompts.
        """

        def __init__(
            self,
            width: int,
            soft_tokens: int = 16,
            rank: int = 64,
            group: int = 4,
            stages: int = 3,
            chunk: int = 64,
            bottleneck_dim: int | None = None,
            shared_slots: bool = False,
            perceiver_dim: int | None = None,
            perceiver_chunk_slots: int = 1,
        ):
            _require_torch()
            super().__init__()
            if width < 1 or soft_tokens < 1 or rank < 1 or group < 2 or stages < 1:
                raise ValueError("invalid HierarchicalEncoder dimensions")
            self.width = width
            self.soft_tokens = soft_tokens
            self.rank = rank
            self.group = group
            self.stages = stages
            self.chunk = chunk
            self.stage_down = nn.ModuleList(
                [nn.Linear(group * width, rank, bias=False) for _ in range(stages)]
            )
            self.stage_up = nn.ModuleList(
                [nn.Linear(rank, width, bias=False) for _ in range(stages)]
            )
            self.salience = nn.ParameterList(
                [nn.Parameter(torch.zeros(width)) for _ in range(stages)]
            )
            self.pool_logits = nn.ParameterList(
                [nn.Parameter(torch.zeros(group)) for _ in range(stages)]
            )
            if (bottleneck_dim is not None and bottleneck_dim < 1) or (bottleneck_dim is not None and shared_slots):
                raise ValueError("choose one valid projection")
            self.shared_slots = bool(shared_slots)
            self.bottleneck_dim = bottleneck_dim
            if self.shared_slots:
                self.soft_down = nn.Linear(width, rank, bias=False)
                self.soft_up = nn.Linear(rank, width, bias=False)
                nn.init.zeros_(self.soft_up.weight)
            elif bottleneck_dim is not None:
                down = nn.Linear(width, bottleneck_dim, bias=False)
                up = nn.Linear(bottleneck_dim, soft_tokens * width, bias=False)
                nn.init.zeros_(up.weight)
                self.to_soft = nn.Sequential(down, up)
            else:
                self.to_soft = nn.Linear(width, soft_tokens * width, bias=False)
            self.soft_bias = nn.Parameter(torch.zeros(soft_tokens, width))
            for up in self.stage_up:
                nn.init.zeros_(up.weight)
            if not self.shared_slots and bottleneck_dim is None:
                nn.init.zeros_(self.to_soft.weight)
            if perceiver_dim is None and perceiver_chunk_slots != 1:
                raise ValueError("custom Perceiver slots require a Perceiver key dimension")
            self.perceiver = (PerceiverChunkBottleneck(width,chunk,perceiver_chunk_slots,perceiver_dim)
                              if perceiver_dim is not None else None)

        @staticmethod
        def unit(x: "torch.Tensor") -> "torch.Tensor":
            x = x.float()
            return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

        def _pad_groups(self, states: "torch.Tensor") -> "torch.Tensor":
            count = states.shape[-2]
            remainder = (-count) % self.group
            if remainder:
                states = F.pad(states, (0, 0, 0, remainder))
            return states

        def compress_stage(self, states: "torch.Tensor", stage: int) -> "torch.Tensor":
            """Compress consecutive groups of states into coarser parents."""
            states = self.unit(states)
            states = self._pad_groups(states)
            grouped = states.reshape(*states.shape[:-2], -1, self.group, self.width)
            logits = self.pool_logits[stage] + grouped @ self.salience[stage] / (self.width ** 0.5)
            pooled = (logits.softmax(-1).unsqueeze(-1) * grouped).sum(-2)
            flat = grouped.reshape(*grouped.shape[:-2], self.group * self.width)
            residual = self.stage_up[stage](F.silu(self.stage_down[stage](flat)))
            return self.unit(pooled + residual)

        def _resample_slots(self, states: "torch.Tensor") -> "torch.Tensor":
            """Map (batch, n_states, width) to (batch, soft_tokens, width) without collapsing rank."""
            n_states = states.shape[-2]
            if n_states == self.soft_tokens:
                return states
            # 1D linear/area interpolation along sequence dimension preserves positional structure
            # and full rank for both downsampling (n_states > soft_tokens) and upsampling.
            mode = "area" if n_states > self.soft_tokens else "linear"
            x = states.transpose(1, 2)
            if mode == "area":
                out = F.adaptive_avg_pool1d(x, self.soft_tokens)
            else:
                out = F.interpolate(x, size=self.soft_tokens, mode="linear", align_corners=False)
            return out.transpose(1, 2)

        def encode_chunks(self, token_embeds: "torch.Tensor") -> "torch.Tensor":
            """token_embeds: (batch, seq, width) → soft prompts (batch, soft_tokens, width)."""
            if token_embeds.ndim != 3:
                raise ValueError("token_embeds must be ranked (batch, seq, width)")
            batch, seq, width = token_embeds.shape
            if width != self.width:
                raise ValueError(f"expected width {self.width}, got {width}")
            if self.perceiver is not None:
                chunks = self.perceiver(token_embeds)
            else:
                pad = (-seq) % self.chunk
                if pad:
                    token_embeds = F.pad(token_embeds, (0, 0, 0, pad))
                chunks = token_embeds.reshape(batch, -1, self.chunk, self.width).mean(-2)
            states = self.unit(chunks)
            for stage in range(self.stages):
                if states.shape[-2] <= self.soft_tokens:
                    break
                states = self.compress_stage(states, stage)
            # Mean-pool remaining coarse states, then expand to soft token slots.
            if self.shared_slots:
                slots = self._resample_slots(states)
                soft = slots + self.soft_up(F.silu(self.soft_down(slots)))
            else:
                parent = states.mean(-2)
                soft = self.to_soft(parent).reshape(batch, self.soft_tokens, self.width)
            return self.unit(soft + self.soft_bias)

        def recursive_consistency(
            self, token_embeds: "torch.Tensor", fine: "torch.Tensor | None" = None
        ) -> "torch.Tensor":
            """Encourage stage-k(stage-k+1(x)) ≈ stage-k(x) on overlapping views."""
            if token_embeds.shape[1] < self.chunk * self.group:
                return token_embeds.new_zeros(())
            if fine is None:
                fine = self.encode_chunks(token_embeds)
            # Drop the last chunk-equivalent span and re-encode for a coarser view.
            trimmed = token_embeds[:, : max(self.chunk, token_embeds.shape[1] // 2), :]
            coarse = self.encode_chunks(trimmed)
            if self.shared_slots:
                overlap = max(1, self.soft_tokens // 2)
                return F.mse_loss(fine[:, :overlap, :], coarse[:, :overlap, :].detach())
            return F.mse_loss(fine, coarse)

else:  # pragma: no cover

    class PerceiverChunkBottleneck:
        def __init__(self, *args, **kwargs):
            _require_torch()

    class HierarchicalEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
