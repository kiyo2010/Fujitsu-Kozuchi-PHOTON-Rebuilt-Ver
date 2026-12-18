"""ICAE-style encoder: frozen LLM + LoRA + learnable memory token embeddings.

Memory slots are the last-k hidden states after running
[context embeddings || memory token embeddings] through the LoRA-adapted LLM.
"""
from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint
except ImportError as error:  # pragma: no cover
    torch = None
    nn = None
    _torch_checkpoint = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None

from inspect import signature

from photon_adapter.kv_cache import keep_last_kv
from photon_adapter.lora_inject import inject_lora_attention, set_lora_enabled


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(f"icae_encoder requires torch ({_IMPORT_ERROR})") from _IMPORT_ERROR


def native_logit_window(model, kwargs, count):
    """Ask the model to limit its own output projection without bypassing model-specific scaling."""
    if count is not None and count < 1:
        raise ValueError("logits_to_keep must be positive")
    try:
        supports_window = "logits_to_keep" in signature(model.forward).parameters
    except (AttributeError, TypeError, ValueError):
        supports_window = False
    if count is not None and supports_window:
        return model(**kwargs, logits_to_keep=count)
    return model(**kwargs)


def shallow_copy_kv(past_key_values):
    """Return a fresh DynamicCache/tuple sharing the same (k, v) tensors (zero GPU copy).

    Prevents HuggingFace ``DynamicCache.update()`` from mutating a shared cache in-place
    across multiple ``decode_frozen`` calls in the same training step.
    """
    if past_key_values is None:
        return None
    rope_offset = getattr(past_key_values, "_photon_rope_offset", None)
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        from transformers import DynamicCache

        copied = DynamicCache()
        copied.key_cache = list(past_key_values.key_cache)
        copied.value_cache = list(past_key_values.value_cache)
        if hasattr(past_key_values, "_seen_tokens"):
            copied._seen_tokens = past_key_values._seen_tokens
        if rope_offset is not None:
            copied._photon_rope_offset = rope_offset
        return copied
    if hasattr(past_key_values, "to_legacy_cache"):
        from transformers import DynamicCache

        copied = DynamicCache.from_legacy_cache(past_key_values.to_legacy_cache())
        if rope_offset is not None:
            copied._photon_rope_offset = rope_offset
        return copied
    return tuple(past_key_values)


if nn is not None:

    class ICAEEncoder(nn.Module):
        def __init__(
            self,
            model: nn.Module,
            width: int,
            soft_tokens: int = 128,
            lora_rank: int = 8,
            lora_alpha: float = 16.0,
            inject: str = "soft_prompt",
            gradient_checkpointing: bool = False,
            detach_memory_between_chunks: bool = False,
            encoder_chunk_size: int | None = None,
        ):
            _require_torch()
            super().__init__()
            if soft_tokens < 1:
                raise ValueError("soft_tokens must be >= 1")
            if inject not in {"soft_prompt", "kv"}:
                raise ValueError("inject must be soft_prompt or kv")
            self.width = width
            self.soft_tokens = soft_tokens
            self.inject = inject
            if gradient_checkpointing and inject != "soft_prompt":
                raise ValueError("gradient checkpointing requires soft-prompt injection")
            if encoder_chunk_size is not None and (encoder_chunk_size < 1 or inject != "soft_prompt"):
                raise ValueError("chunked ICAE requires a positive chunk size and soft-prompt injection")
            self.encoder_chunk_size = encoder_chunk_size
            self.model = model
            self.gradient_checkpointing = bool(gradient_checkpointing)
            self.detach_memory_between_chunks = bool(detach_memory_between_chunks)
            self.memory_embeddings = nn.Parameter(torch.randn(soft_tokens, width) * 0.02)
            # Special control tokens for decoder-side AE / isolated QA (ICAE [AE]).
            self.ae_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.qa_embedding = nn.Parameter(torch.randn(width) * 0.02)
            self.lora_modules = inject_lora_attention(model, rank=lora_rank, alpha=lora_alpha)
            self._mem_mask_cache: dict[tuple, "torch.Tensor"] = {}

        def set_gradient_checkpointing(self, enabled: bool = True) -> None:
            """Enable or disable non-reentrant gradient checkpointing during training."""
            if enabled and self.inject != "soft_prompt":
                raise ValueError("gradient checkpointing requires soft-prompt injection")
            self.gradient_checkpointing = bool(enabled)

        def set_detach_memory_between_chunks(self, enabled: bool = True) -> None:
            """Enable or disable detaching carried memory slots between chunks."""
            self.detach_memory_between_chunks = bool(enabled)

        def trainable_parameters(self):
            params = [self.memory_embeddings, self.ae_embedding, self.qa_embedding]
            for module in self.lora_modules:
                params.extend([module.lora_A, module.lora_B])
            return params

        def _memory_inputs(
            self,
            context_embeds: "torch.Tensor",
            prev_memory: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            if context_embeds.ndim != 3:
                raise ValueError("context_embeds must be (batch, seq, width)")
            batch = context_embeds.shape[0]
            mem = self.memory_embeddings
            if mem.dtype != context_embeds.dtype or mem.device != context_embeds.device:
                mem = mem.to(device=context_embeds.device, dtype=context_embeds.dtype)
            mem = mem.unsqueeze(0).expand(batch, -1, -1)
            if prev_memory is None:
                return torch.cat((context_embeds, mem), dim=1)
            if prev_memory.dtype != context_embeds.dtype or prev_memory.device != context_embeds.device:
                prev_memory = prev_memory.to(device=context_embeds.device, dtype=context_embeds.dtype)
            return torch.cat((prev_memory, context_embeds, mem), dim=1)

        def _build_memory_attention_mask(
            self,
            attention_mask: "torch.Tensor | None",
            *,
            prev_mem_len: int = 0,
        ) -> "torch.Tensor | None":
            """Vectorized attention mask construction with cached memory-slot ones buffer."""
            if attention_mask is None:
                return None
            batch = attention_mask.shape[0]
            cache_key = (attention_mask.device, attention_mask.dtype)
            ones = self._mem_mask_cache.get(cache_key)
            needed = max(self.soft_tokens, prev_mem_len)
            if ones is None or ones.shape[1] < needed:
                ones = torch.ones(
                    (1, needed),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                self._mem_mask_cache[cache_key] = ones
            mem_mask = ones[:, : self.soft_tokens].expand(batch, self.soft_tokens)
            if prev_mem_len > 0:
                prev_mask = ones[:, :prev_mem_len].expand(batch, prev_mem_len)
                return torch.cat((prev_mask, attention_mask, mem_mask), dim=1)
            return torch.cat((attention_mask, mem_mask), dim=1)

        def _forward_backbone(
            self,
            inputs_embeds: "torch.Tensor",
            attention_mask: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            kwargs: dict = {"inputs_embeds": inputs_embeds, "use_cache": False}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            return self.model.model(**kwargs).last_hidden_state

        def _encode_single(
            self,
            context_embeds: "torch.Tensor",
            *,
            prev_memory: "torch.Tensor | None" = None,
            attention_mask: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            inputs = self._memory_inputs(context_embeds, prev_memory=prev_memory)
            prev_len = 0 if prev_memory is None else prev_memory.shape[1]
            full_mask = self._build_memory_attention_mask(attention_mask, prev_mem_len=prev_len)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                enabled = tuple(module.enabled for module in self.lora_modules)

                def replay(embeds, mask):
                    previous = tuple(module.enabled for module in self.lora_modules)
                    try:
                        for module, active in zip(self.lora_modules, enabled, strict=True):
                            module.enabled = active
                        return self._forward_backbone(embeds, mask)
                    finally:
                        for module, active in zip(self.lora_modules, previous, strict=True):
                            module.enabled = active

                hidden = _torch_checkpoint(replay, inputs, full_mask, use_reentrant=False)
            else:
                hidden = self._forward_backbone(inputs, full_mask)
            return hidden[:, -self.soft_tokens :, :].clone()

        def encode(
            self,
            context_embeds: "torch.Tensor",
            *,
            chunk_size: int | None = None,
            prev_memory: "torch.Tensor | None" = None,
            attention_mask: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            """context_embeds: (batch, seq, width) -> memory slots (batch, soft_tokens, width)."""
            if chunk_size is None:
                chunk_size = self.encoder_chunk_size
            set_lora_enabled(self.lora_modules, True)
            if prev_memory is not None and self.detach_memory_between_chunks:
                prev_memory = prev_memory.detach()
            if chunk_size is None or context_embeds.shape[1] <= chunk_size:
                # Encoder path: LoRA on; gradients flow into LoRA + memory embeddings.
                return self._encode_single(
                    context_embeds,
                    prev_memory=prev_memory,
                    attention_mask=attention_mask,
                )
            if chunk_size < 1:
                raise ValueError("chunk_size must be >= 1")
            chunks = torch.split(context_embeds, chunk_size, dim=1)
            masks = (
                torch.split(attention_mask, chunk_size, dim=1)
                if attention_mask is not None
                else (None,) * len(chunks)
            )
            memory = prev_memory
            for chunk, chunk_mask in zip(chunks, masks):
                if memory is not None and self.detach_memory_between_chunks:
                    memory = memory.detach()
                memory = self._encode_single(
                    chunk,
                    prev_memory=memory,
                    attention_mask=chunk_mask,
                )
            return memory

        def encode_kv(
            self,
            context_embeds: "torch.Tensor",
            *,
            attention_mask: "torch.Tensor | None" = None,
        ):
            """Return (past_kv_memory_only, memory_hidden) for KV injection decode."""
            inputs = self._memory_inputs(context_embeds)
            full_mask = self._build_memory_attention_mask(attention_mask)
            set_lora_enabled(self.lora_modules, True)
            # Use the backbone so we get last_hidden_state + past_key_values together.
            kwargs: dict = {"inputs_embeds": inputs, "use_cache": True}
            if full_mask is not None:
                kwargs["attention_mask"] = full_mask
            out = self.model.model(**kwargs)
            past = keep_last_kv(out.past_key_values, self.soft_tokens)
            # Record original context length so decode_frozen can assign positive causal
            # RoPE positions (L + K, ...) rather than negative relative distances (K - L).
            try:
                past._photon_rope_offset = int(context_embeds.shape[1])
            except AttributeError:
                pass
            # KV mode only reads memory.shape/dtype in ae_prefix/qa_prefix; detaching and
            # making contiguous avoids pinning the full last_hidden_state autograd graph.
            memory = out.last_hidden_state[:, -self.soft_tokens :, :].detach().clone()
            return past, memory

        def ae_prefix(self, memory: "torch.Tensor") -> "torch.Tensor":
            """Soft-prompt: memory || [AE]. KV mode: [AE] only (memory lives in past_kv)."""
            ae = self.ae_embedding
            if ae.dtype != memory.dtype or ae.device != memory.device:
                ae = ae.to(device=memory.device, dtype=memory.dtype)
            ae = ae.view(1, 1, -1).expand(memory.shape[0], 1, -1)
            if self.inject == "kv":
                return ae
            return torch.cat((memory, ae), dim=1)

        def qa_prefix(self, memory: "torch.Tensor", question_embeds: "torch.Tensor") -> "torch.Tensor":
            """Soft-prompt: memory||[QA]||question. KV: [QA]||question (doc blocked)."""
            qa = self.qa_embedding
            if qa.dtype != memory.dtype or qa.device != memory.device:
                qa = qa.to(device=memory.device, dtype=memory.dtype)
            qa = qa.view(1, 1, -1).expand(memory.shape[0], 1, -1)
            if self.inject == "kv":
                return torch.cat((qa, question_embeds), dim=1)
            return torch.cat((memory, qa, question_embeds), dim=1)

        @staticmethod
        def decode_frozen(
            model: nn.Module,
            inputs_embeds: "torch.Tensor",
            lora_modules: list | None = None,
            past_key_values=None,
            logits_to_keep: int | None = None,
            position_ids=None,
        ) -> "torch.Tensor":
            """Run the frozen decoder; disable LoRA so slots stay decoder-compatible."""
            if lora_modules is not None:
                set_lora_enabled(lora_modules, False)
            if past_key_values is not None:
                past_key_values = shallow_copy_kv(past_key_values)
                rope_offset = getattr(past_key_values, "_photon_rope_offset", None)
                if position_ids is None and rope_offset is not None and rope_offset > 0:
                    past_len = (
                        past_key_values.get_seq_length()
                        if hasattr(past_key_values, "get_seq_length")
                        else 0
                    )
                    seq_len = inputs_embeds.shape[1]
                    start = int(rope_offset) + int(past_len)
                    position_ids = torch.arange(
                        start, start + seq_len, device=inputs_embeds.device, dtype=torch.long
                    ).unsqueeze(0).expand(inputs_embeds.shape[0], -1)
            kwargs = {
                "inputs_embeds": inputs_embeds,
                "past_key_values": past_key_values,
                "use_cache": False,
            }
            if position_ids is not None:
                kwargs["position_ids"] = position_ids
            logits = native_logit_window(model, kwargs, logits_to_keep).logits
            return logits if logits_to_keep is None else logits[:, -logits_to_keep:, :]

else:  # pragma: no cover

    class ICAEEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
