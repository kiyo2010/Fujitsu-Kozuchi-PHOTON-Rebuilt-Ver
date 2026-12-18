"""Greedy fact-recall evaluation for ICAE memory slots (document blocked)."""
from __future__ import annotations

from photon_adapter.icae_encoder import ICAEEncoder, shallow_copy_kv, native_logit_window
from photon_adapter.lora_inject import set_lora_enabled
from photon_adapter.metrics import fact_recall_scores, summarize_scores


def greedy_continue(
    model,
    prefix_embeds,
    max_new_tokens: int,
    lora_modules=None,
    past_key_values=None,
):
    """Greedy decode. Soft-prompt: grow embeds. KV: grow past_key_values."""
    import torch

    if max_new_tokens <= 0:
        return []
    config = getattr(model, "generation_config", None)
    eos = getattr(config, "eos_token_id", None)
    if eos is None:
        eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    stop_ids = set(eos) if isinstance(eos, (list, tuple, set)) else {eos}
    generated = []
    if lora_modules is not None:
        set_lora_enabled(lora_modules, False)

    # Use KV-cached decoding for both soft-prompt (past_key_values=None) and KV-injected
    # modes to avoid O(T^2) full-prefix re-encoding on every generated token.
    call_kwargs = {"inputs_embeds": prefix_embeds[None], "use_cache": True}
    if past_key_values is not None:
        past_copy = shallow_copy_kv(past_key_values)
        call_kwargs["past_key_values"] = past_copy
        rope_offset = getattr(past_copy, "_photon_rope_offset", None)
        if rope_offset is not None and rope_offset > 0:
            past_len = past_copy.get_seq_length() if hasattr(past_copy, "get_seq_length") else 0
            start = int(rope_offset) + int(past_len)
            call_kwargs["position_ids"] = torch.arange(
                start, start + prefix_embeds.shape[0], device=prefix_embeds.device, dtype=torch.long
            ).unsqueeze(0)
    else:
        rope_offset = None

    out = native_logit_window(model, call_kwargs, 1)
    past = getattr(out, "past_key_values", None)
    last_logits = out.logits[0, -1]

    next_tok_t = last_logits.argmax().view(1, 1)
    token = int(next_tok_t.item())
    if token in stop_ids:
        return generated
    generated.append(token)
    if past is None:
        # Fallback for minimal mock models that do not return past_key_values.
        embeds = prefix_embeds
        embed_layer = model.get_input_embeddings()
        for _ in range(max_new_tokens - 1):
            next_embed = embed_layer(next_tok_t.view(1))[0]
            embeds = torch.cat((embeds, next_embed[None]), dim=0)
            logits = model(inputs_embeds=embeds[None], use_cache=False).logits[0, -1]
            next_tok_t = logits.argmax().view(1, 1)
            token = int(next_tok_t.item())
            if token in stop_ids:
                break
            generated.append(token)
        return generated

    embed_layer = model.get_input_embeddings()
    cur_pos = (
        int(rope_offset) + (past.get_seq_length() if hasattr(past, "get_seq_length") else 0)
        if rope_offset is not None and rope_offset > 0
        else None
    )
    for _ in range(max_new_tokens - 1):
        # Keep next_tok_t on-device to avoid per-step CPU->GPU tensor allocation.
        next_embed = embed_layer(next_tok_t)
        step_kwargs = {"inputs_embeds": next_embed, "past_key_values": past, "use_cache": True}
        if cur_pos is not None:
            step_kwargs["position_ids"] = torch.tensor(
                [[cur_pos]], device=prefix_embeds.device, dtype=torch.long
            )
            cur_pos += 1
        out = native_logit_window(model, step_kwargs, 1)
        past = out.past_key_values
        last_logits = out.logits[0, -1]
        next_tok_t = last_logits.argmax().view(1, 1)
        token = int(next_tok_t.item())
        if token in stop_ids:
            break
        generated.append(token)
    return generated


def greedy_continue_equal_length(model, prefixes, max_new_tokens, lora_modules=None):
    """Batch only same-length, soft-prompt inputs, without padding or shared state."""
    import torch

    if not prefixes or max_new_tokens <= 0:
        return [[] for _ in prefixes]
    if len(prefixes) == 1:
        return [greedy_continue(model,prefixes[0],max_new_tokens,lora_modules)]
    if any(p.shape != prefixes[0].shape or p.dtype != prefixes[0].dtype or p.device != prefixes[0].device
           for p in prefixes):
        raise ValueError("equal-length greedy batching requires matching prefix tensors")
    if lora_modules is not None:
        set_lora_enabled(lora_modules,False)
    eos = getattr(getattr(model,"generation_config",None),"eos_token_id",None)
    if eos is None:
        eos = getattr(getattr(model,"config",None),"eos_token_id",None)
    stop = set(eos) if isinstance(eos,(list,tuple,set)) else {eos}
    batch = torch.stack(prefixes)
    out = native_logit_window(model,{"inputs_embeds":batch,"use_cache":True},1)
    past = getattr(out,"past_key_values",None)
    if past is None:
        return [greedy_continue(model,p,max_new_tokens,lora_modules) for p in prefixes]
    generated = [[] for _ in prefixes]
    active = list(range(len(prefixes)))
    finished = set()
    for step in range(max_new_tokens):
        chosen = out.logits[:,-1].argmax(-1)
        next_active = []
        keep = []
        for pos,(i,tok) in enumerate(zip(active,chosen.tolist(),strict=True)):
            if i in finished:
                continue
            if tok in stop:
                finished.add(i)
            else:
                generated[i].append(tok)
                next_active.append(i)
                keep.append(pos)
        if len(finished) == len(prefixes) or step + 1 == max_new_tokens:
            break
        if len(keep) < len(active) and callable(getattr(past,"batch_select_indices",None)):
            ids = torch.tensor(keep,device=chosen.device,dtype=torch.long)
            filtered = past.batch_select_indices(ids)
            if filtered is not None:
                past = filtered
            chosen = chosen.index_select(0,ids)
            active = next_active
        step_inputs = model.get_input_embeddings()(chosen[:,None])
        out = native_logit_window(model,{"inputs_embeds":step_inputs,"past_key_values":past,"use_cache":True},1)
        past = getattr(out,"past_key_values",None)
        if past is None:
            return [greedy_continue(model,p,max_new_tokens,lora_modules) for p in prefixes]
    return generated


def _prepare_isolated_qa(model, encoder, embed, row, *, soft_tokens=None, width=None, zero_memory=False):
    import torch

    device = next(model.parameters()).device
    soft = soft_tokens if soft_tokens is not None else encoder.soft_tokens
    dim = width if width is not None else encoder.width
    q_ids = torch.tensor(row["question_ids"], device=device)
    q_emb = embed(q_ids)
    past = None
    if zero_memory:
        emb_dtype = getattr(getattr(embed, "weight", None), "dtype", q_emb.dtype)
        memory = torch.zeros(1, soft, dim, device=device, dtype=emb_dtype)
    else:
        doc_ids = torch.tensor(row["document_ids"], device=device)
        doc_emb = embed(doc_ids)
        if getattr(encoder, "inject", "soft_prompt") == "kv":
            past, memory = encoder.encode_kv(doc_emb[None])
        else:
            memory = encoder.encode(doc_emb[None])
    return encoder.qa_prefix(memory,q_emb[None])[0], past


def _score_prediction(row, tokenizer, ids, encoder, zero_memory):
    pred = tokenizer.decode(ids, skip_special_tokens=True)
    gold = row["response"]
    scores = fact_recall_scores(pred,gold)
    scores.update({"pred":pred, "gold":gold, "zero_summary":zero_memory,
        "prompt_tokens":len(row["document_ids"]), "inject":getattr(encoder,"inject","soft_prompt")})
    return scores


def score_isolated_qa_row(
    model,
    encoder,
    embed,
    row: dict,
    tokenizer,
    *,
    soft_tokens: int | None = None,
    width: int | None = None,
    zero_memory: bool = False,
    max_new_tokens: int = 48,
) -> dict:
    """Run greedy decode on isolated QA and score against gold response."""
    prefix,past = _prepare_isolated_qa(model,encoder,embed,row,soft_tokens=soft_tokens,width=width,zero_memory=zero_memory)
    pred_ids = greedy_continue(model,prefix,max_new_tokens,encoder.lora_modules,past_key_values=past)
    return _score_prediction(row,tokenizer,pred_ids,encoder,zero_memory)


def evaluate_greedy_fact(
    model,
    encoder,
    embed,
    rows: list[dict],
    tokenizer,
    *,
    limit: int = 0,
    max_new_tokens: int = 48,
    zero_memory: bool = False,
    batch_size: int = 1,
) -> dict:
    """Aggregate greedy fact-recall on validation rows (isolated QA)."""
    import torch

    subset = rows[:limit] if limit and limit > 0 else rows
    if not 1 <= batch_size <= 8:
        raise ValueError("greedy evaluation batch size must be between 1 and 8")
    with torch.inference_mode():
        if batch_size == 1:
            scored = [
                score_isolated_qa_row(model,encoder,embed,row,tokenizer,
                    zero_memory=zero_memory,max_new_tokens=max_new_tokens)
                for row in subset
            ]
        else:
            if getattr(encoder,"inject","soft_prompt") != "soft_prompt":
                raise ValueError("experimental greedy batching requires soft-prompt injection")
            scored = [None] * len(subset)
            buckets = {}
            for idx,row in enumerate(subset):
                buckets.setdefault(len(row["question_ids"]),[]).append(idx)
            for indices in buckets.values():
                for start in range(0,len(indices),batch_size):
                    chunk = indices[start:start+batch_size]
                    prefixes = [_prepare_isolated_qa(model,encoder,embed,subset[i],zero_memory=zero_memory)[0]
                                for i in chunk]
                    candidates = greedy_continue_equal_length(model,prefixes,max_new_tokens,encoder.lora_modules)
                    for i,ids in zip(chunk,candidates,strict=True):
                        scored[i] = _score_prediction(subset[i],tokenizer,ids,encoder,zero_memory)
    summary = summarize_scores(scored)
    summary["metric"] = "greedy_fact_recall"
    summary["inject"] = getattr(encoder, "inject", "soft_prompt")
    summary["samples"] = [
        {"pred": r["pred"], "gold": r["gold"], "primary_score": r["primary_score"]}
        for r in scored[:3]
    ]
    return summary
