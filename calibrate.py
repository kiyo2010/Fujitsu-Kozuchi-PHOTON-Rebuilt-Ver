"""Fit only the PHOTON sidecar on labelled text with a frozen GGUF backbone."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from photon_adapter.frontier_optimizers import SUPPORTED_OPTIMIZERS, build_torch_optimizer

try:
    import torch
    from torch import nn
    from photon_adapter.losses import shared_skew_kl
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM
    from calibration_data import TorchBackendUnavailable, examples, tokenize, tokenize_pair, write_sidecar
except ImportError as error:  # Allow torch-free --merge-sidecars
    _CALIBRATE_IMPORT_ERROR = error
    torch = None
    nn = None
    F = None
    AutoModelForCausalLM = None
    TorchBackendUnavailable = ValueError
    examples = tokenize = tokenize_pair = write_sidecar = None
else:
    _CALIBRATE_IMPORT_ERROR = None


def _require_torch_backend():
    if _CALIBRATE_IMPORT_ERROR is not None:
        raise ImportError(f"calibrate training requires torch/transformers/gguf ({_CALIBRATE_IMPORT_ERROR})") from _CALIBRATE_IMPORT_ERROR


_NNModule = nn.Module if nn is not None else object


class Hierarchy(_NNModule):
    def __init__(self,width,chunk,prefix,rank,scale,mtp_steps=0,mtp_rank=None,
                 salience_heads=1,nonlinear_mlp=False):
        _require_torch_backend()
        super().__init__()
        if not (1 <= salience_heads <= 8 and width % salience_heads == 0):
            raise ValueError("invalid salience_heads")
        self.width, self.chunk, self.prefix = width, chunk, prefix
        self.salience_heads = salience_heads
        self.nonlinear_mlp = nonlinear_mlp
        self.mtp_steps = mtp_steps
        self.mtp_rank = mtp_rank or rank
        self.register_buffer("scale", torch.tensor(scale))
        self.chunk_weights = nn.Parameter(torch.linspace(-.5, .5, chunk))
        sal_shape = (width,) if salience_heads == 1 else (salience_heads, width)
        self.salience = nn.Parameter(torch.zeros(sal_shape))
        self.chunk_down = nn.Linear(4 * width, rank, bias=False)
        self.chunk_up = nn.Linear(rank, width, bias=False)
        self.converter_down = nn.Linear(width, rank, bias=False)
        self.converter_up = nn.Linear(rank, prefix * width, bias=False)
        self.converter_gate = nn.Parameter(torch.ones(prefix, width))
        self.converter_bias = nn.Parameter(torch.zeros(prefix, width))
        nn.init.zeros_(self.chunk_up.weight)
        nn.init.zeros_(self.converter_up.weight)
        if mtp_steps > 0:
            self.mtp_down = nn.Linear(2 * width, self.mtp_rank, bias=False)
            self.mtp_up = nn.Linear(self.mtp_rank, mtp_steps * width, bias=False)
            nn.init.normal_(self.mtp_up.weight, mean=0.0, std=0.02 / (self.mtp_rank ** 0.5))

    @staticmethod
    def unit(x):
        x = x.float()
        return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def summarize(self, chunks, partial):
        chunks = chunks.float()
        if self.salience_heads == 1:
            logits = self.chunk_weights + chunks @ self.salience / (self.scale * self.width ** .5)
            if partial:
                logits = logits.clone()
                logits[0, :self.chunk - partial] = -torch.inf
            mean = (logits.softmax(-1).unsqueeze(-1) * chunks).sum(-2)
        else:
            # Multi-head split-pooling: each head scores tokens and pools its own embedding slice.
            h = self.salience_heads
            slice_w = self.width // h
            scores = torch.einsum("ncd,hd->nhc", chunks, self.salience) / (self.scale * self.width ** .5)
            logits = self.chunk_weights[None, None, :] + scores
            if partial:
                logits = logits.clone()
                logits[0, :, :self.chunk - partial] = -torch.inf
            weights = logits.softmax(-1)
            sliced = chunks.reshape(chunks.shape[0], self.chunk, h, slice_w)
            mean = torch.einsum("nhc,nchs->nhs", weights, sliced).reshape(chunks.shape[0], self.width)
        pooled = chunks.reshape(-1, 4, self.chunk // 4, self.width).mean(-2).flatten(-2)
        hidden = self.chunk_down(pooled)
        if self.nonlinear_mlp:
            hidden = F.silu(hidden)
        return self.scale * self.unit(mean + self.chunk_up(hidden))

    def condition(self, parent):
        parent = self.unit(parent)
        hidden = self.converter_down(parent)
        if self.nonlinear_mlp:
            hidden = F.silu(hidden)
        correction = self.converter_up(hidden).reshape(self.prefix, self.width)
        return self.scale * (parent.unsqueeze(0) * self.converter_gate + correction + self.converter_bias)

    def predict_mtp(self, hidden, token_emb):
        h = hidden.float()
        e = token_emb.float()
        h_rms = h.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        z = torch.cat((h / h_rms, self.unit(e)), dim=-1)
        out = self.mtp_up(F.silu(self.mtp_down(z)))
        return h_rms.unsqueeze(-2) * out.reshape(*h.shape[:-1], self.mtp_steps, self.width)


def _make_adamw(params, lr, device, weight_decay=0.0):
    """Create AdamW with fused=True on CUDA, falling back cleanly if unsupported."""
    is_cuda = getattr(device, "type", str(device)) == "cuda"
    if is_cuda:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

def _calibration_optimizer(name, params, *, lr, device):
    if name == "fused-adamw":
        if torch.device(device).type != "cuda":
            raise ValueError("fused AdamW calibration requires CUDA")
        return _make_adamw(params, lr=lr, device=device)
    return build_torch_optimizer(name, params, lr=lr, weight_decay=0.0)


def _rollover_schedule(seq_len, offset, chunk, tail):
    """Precompute (archived, position, count) windows for a sequence."""
    initial_tail = tail if tail else offset % chunk
    start_archived = offset - initial_tail
    if start_archived < 1:
        raise ValueError(f"archived prompt prefix must be >= 1 (got {start_archived})")
    archived = start_archived
    partial = archived % chunk
    position = offset
    steps = []
    while position < seq_len:
        room = chunk + tail - (position - archived)
        count = min(seq_len - position, room)
        steps.append((archived, position, count))
        position += count
        if position < seq_len:
            archived += chunk
    return start_archived, partial, steps


def _coarse_parents(model, hierarchy, embeddings, steps, partial):
    """Run a single causal coarse pass across all rollover chunks (O(M) instead of O(M^2))."""
    if not steps:
        return []
    chunk = hierarchy.chunk
    max_archived = steps[-1][0]
    archive = embeddings[:max_archived]
    if partial:
        archive = F.pad(archive, (0, 0, chunk - partial, 0))
    summary = hierarchy.summarize(
        archive.reshape(-1, chunk, hierarchy.width), partial
    ).to(embeddings.dtype)
    coarse_hidden = model.base_model(
        inputs_embeds=summary[None], use_cache=False
    ).last_hidden_state[0]
    pad_offset = (chunk - partial) if partial else 0
    return [coarse_hidden[(archived + pad_offset) // chunk - 1] for archived, _, _ in steps]


def teacher_targets(model, rows, chunk, tail, device, max_cache_bytes=256 << 20):
    output = model.get_output_embeddings()
    vocab = output.weight.shape[0] if output is not None else model.get_input_embeddings().weight.shape[0]
    needed = sum((len(r["ids"]) - (r["prompt_tokens"] - (tail if tail else r["prompt_tokens"] % chunk))) * vocab * 2 for r in rows)
    if needed > max_cache_bytes:
        return None
    use_pin = getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available()
    targets = []
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor(row["ids"], device=device)
            offset = row["prompt_tokens"]
            archived = offset - (tail if tail else offset % chunk)
            if archived < 1:
                raise ValueError(f"archived prompt prefix must be >= 1 (got {archived})")
            logits = model(input_ids=ids[:-1][None], use_cache=False).logits[0, archived - 1:]
            cpu_logits = logits.detach().clamp(-65000, 65000).to("cpu", dtype=torch.float16)
            if use_pin:
                cpu_logits = cpu_logits.pin_memory()
            targets.append(cpu_logits)
    return targets


def nll(model, hierarchy, row, tail, device, teacher=None, *,
        tail_kl_weight=1.0, response_kl_weight=1.0, return_metrics=False,
        distill_loss="kl", skew_alpha=0.1, reuse_response_log_softmax=False):
    if reuse_response_log_softmax and distill_loss != "kl":
        raise ValueError("log-softmax reuse supports standard KL only")
    ids = torch.tensor(row["ids"], device=device)
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
    offset = row["prompt_tokens"]
    chunk = hierarchy.chunk
    start_archived, partial, steps = _rollover_schedule(len(ids), offset, chunk, tail)
    if teacher is not None and not isinstance(teacher, torch.Tensor):
        with torch.no_grad():
            teacher = model(input_ids=ids[:-1][None], use_cache=False).logits[0, start_archived - 1:].detach()
    parents = _coarse_parents(model, hierarchy, embeddings, steps, partial)
    loss = embeddings.new_zeros((), dtype=torch.float32)
    tail_kl = embeddings.new_zeros((), dtype=torch.float32)
    resp_kl = embeddings.new_zeros((), dtype=torch.float32)
    tail_kl_tokens = 0
    resp_kl_tokens = 0

    def token_sum(student, teacher):
        if distill_loss == "shared_skew_kl":
            return shared_skew_kl(student, teacher, alpha=skew_alpha, reduction="sum")
        if distill_loss != "kl":
            raise ValueError(f"unsupported distillation loss {distill_loss!r}")
        return F.kl_div(F.log_softmax(student, dim=-1), F.log_softmax(teacher, dim=-1),
                        log_target=True, reduction="sum")

    for (archived, position, count), parent in zip(steps, parents):
        local = hierarchy.condition(parent).to(embeddings.dtype)
        current = embeddings[archived:position]
        inputs = torch.cat((local, current, embeddings[position:position + count - 1]), dim=0)
        all_logits = model(inputs_embeds=inputs[None], use_cache=False).logits[0]
        predictions = all_logits[-count:]
        reuse = reuse_response_log_softmax and teacher is not None
        if reuse:
            response_logp = F.log_softmax(predictions.float(), dim=-1)
            loss = loss + F.nll_loss(response_logp, ids[position:position + count], reduction="sum")
        else:
            loss = loss + F.cross_entropy(predictions.float(), ids[position:position + count], reduction="sum")
        if teacher is not None:
            student = all_logits[hierarchy.prefix - 1:].float()
            ref = teacher[archived - start_archived:position + count - start_archived].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            tail_len = position - archived
            if tail_len > 0:
                tail_kl = tail_kl + token_sum(student[:tail_len], ref[:tail_len])
                tail_kl_tokens += tail_len
            if reuse:
                resp_kl = resp_kl + F.kl_div(response_logp, F.log_softmax(ref[tail_len:], dim=-1),
                                            log_target=True, reduction="sum")
            else:
                resp_kl = resp_kl + token_sum(student[tail_len:], ref[tail_len:])
            resp_kl_tokens += count
    ce = loss / (len(ids) - offset)
    if teacher is not None:
        denom = tail_kl_weight * tail_kl_tokens + response_kl_weight * resp_kl_tokens
        kl = (tail_kl_weight * tail_kl + response_kl_weight * resp_kl) / denom if denom > 0 else loss.new_zeros(())
        total = ce + kl
    else:
        total = ce
    if return_metrics:
        metrics = {
            "ce": ce.detach(),
            "tail_kl": (tail_kl / tail_kl_tokens).detach() if tail_kl_tokens else None,
            "response_kl": (resp_kl / resp_kl_tokens).detach() if resp_kl_tokens else None,
        }
        return total, metrics
    return total


def evaluate(model, hierarchy, rows, tail, device):
    with torch.no_grad():
        return sum(nll(model, hierarchy, row, tail, device).item() for row in rows) / len(rows)


def evaluate_gain_sweep(model, hierarchy, rows, tail, device, gains=(1.0, 0.1, 0.3)):
    """Evaluate multiple converter_gate gains while caching coarse & converter projections."""
    cached_rows = []
    chunk = hierarchy.chunk
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor(row["ids"], device=device)
            embeddings = model.get_input_embeddings()(ids)
            offset = row["prompt_tokens"]
            _, partial, steps = _rollover_schedule(len(ids), offset, chunk, tail)
            parents = _coarse_parents(model, hierarchy, embeddings, steps, partial)
            projections = []
            for parent in parents:
                parent_unit = hierarchy.unit(parent)
                hidden = hierarchy.converter_down(parent_unit)
                if hierarchy.nonlinear_mlp:
                    hidden = F.silu(hidden)
                base_offset = (
                    hierarchy.converter_up(hidden).reshape(hierarchy.prefix, hierarchy.width)
                    + hierarchy.converter_bias
                )
                projections.append((parent_unit, base_offset))
            cached_rows.append((ids, embeddings, offset, steps, projections))

        scores = {}
        for gain in gains:
            total_nll = 0.0
            for ids, embeddings, offset, steps, projections in cached_rows:
                loss = embeddings.new_zeros((), dtype=torch.float32)
                for (archived, position, count), (parent_unit, base_offset) in zip(steps, projections):
                    local = (hierarchy.scale * (parent_unit.unsqueeze(0) * gain + base_offset)).to(embeddings.dtype)
                    current = embeddings[archived:position]
                    inputs = torch.cat((local, current, embeddings[position:position + count - 1]), dim=0)
                    predictions = model(inputs_embeds=inputs[None], use_cache=False).logits[0, -count:]
                    loss = loss + F.cross_entropy(predictions.float(), ids[position:position + count], reduction="sum")
                total_nll += (loss / (len(ids) - offset)).item()
            scores[gain] = total_nll / len(cached_rows)
    return scores


def project_output_logits(model, states):
    head = model.get_output_embeddings()
    if head is None:
        weight = model.get_input_embeddings().weight.float()
        logits = F.linear(states.float(), weight)
    else:
        weight = head.weight.float()
        bias = head.bias.float() if getattr(head, "bias", None) is not None else None
        logits = F.linear(states.float(), weight, bias)
    cap = getattr(model.config, "final_logit_softcap", None)
    if cap is not None and cap > 0:
        logits = torch.tanh(logits / cap) * cap
    return logits


def collect_mtp_samples(model, hierarchy, rows, tail, device):
    k = hierarchy.mtp_steps
    h_list, e_list, th_list, tid_list, mask_list = [], [], [], [], []
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor(row["ids"], device=device)
            embeddings = model.get_input_embeddings()(ids)
            offset = row["prompt_tokens"]
            chunk = hierarchy.chunk
            _, partial, steps = _rollover_schedule(len(ids), offset, chunk, tail)
            parents = _coarse_parents(model, hierarchy, embeddings, steps, partial)
            for (archived, position, count), parent in zip(steps, parents):
                local = hierarchy.condition(parent).to(embeddings.dtype)
                current = embeddings[archived:position]
                inputs = torch.cat((local, current, embeddings[position:position + count - 1]), dim=0)
                hidden = model.base_model(inputs_embeds=inputs[None], use_cache=False).last_hidden_state[0]
                local_hidden = hidden[hierarchy.prefix - 1:].float()
                local_ids = ids[archived:position + count]
                local_emb = embeddings[archived:position + count].float()
                span = len(local_ids)
                if span > 1:
                    # Vectorized packing of the (span-1) next-token windows.
                    # Identical to the previous per-token loop, but issued as
                    # batched index/mask ops instead of N Python iterations.
                    count_idx = torch.arange(span - 1, device=device)[:, None] + 1 + torch.arange(k, device=device)[None, :]
                    valid = count_idx < span
                    clipped = count_idx.clamp_max(span - 1)
                    th_window = local_hidden[clipped].masked_fill(~valid.unsqueeze(-1), 0)
                    tid_window = local_ids[clipped].masked_fill(~valid, -100)
                    h_list.append(local_hidden[:-1])
                    e_list.append(local_emb[:-1])
                    th_list.append(th_window)
                    tid_list.append(tid_window)
                    mask_list.append(valid)
    if not h_list:
        raise ValueError("calibration rows contain too few in-chunk tokens for MTP training")
    return (torch.cat(h_list), torch.cat(e_list), torch.cat(th_list),
            torch.cat(tid_list), torch.cat(mask_list))


def cache_mtp_teacher_logits(model, target_h, mask, max_cache_bytes=256 << 20):
    """Precompute frozen teacher output logits once if they fit within max_cache_bytes."""
    head = model.get_output_embeddings()
    vocab = head.weight.shape[0] if head is not None else model.get_input_embeddings().weight.shape[0]
    n_rows, k, _ = target_h.shape
    needed = n_rows * k * vocab * 2
    if needed > max_cache_bytes:
        return None
    use_pin = target_h.device.type == "cuda" and torch.cuda.is_available()
    cached = torch.empty((n_rows, k, vocab), dtype=torch.float16, device="cpu", pin_memory=use_pin)
    with torch.no_grad():
        for start in range(0, n_rows, 32):
            end = min(n_rows, start + 32)
            sub_mask = mask[start:end].reshape(-1)
            if not sub_mask.any():
                continue
            flat_h = target_h[start:end].reshape(-1, target_h.shape[-1])[sub_mask]
            proj = project_output_logits(model, flat_h).clamp(-65000, 65000).to("cpu", dtype=torch.float16)
            buf = torch.zeros((end - start) * k, vocab, dtype=torch.float16, device="cpu")
            buf[sub_mask.cpu()] = proj
            cached[start:end] = buf.reshape(end - start, k, vocab)
    return cached


def mtp_batch_loss(model, hierarchy, h, e, target_h, target_ids, mask, cached_teacher=None, *, vocab_chunk_size=0):
    draft_h = hierarchy.predict_mtp(h, e)
    # The output head acts independently on each row. Select valid states
    # before projection to avoid materializing vocabulary-sized padded rows.
    valid = mask.reshape(-1)
    draft = draft_h.reshape(-1, draft_h.shape[-1])[valid]
    if vocab_chunk_size:
        from photon_adapter.mtp_chunked_objective import mtp_chunked_objective

        head = model.get_output_embeddings()
        head = head if head is not None else model.get_input_embeddings()
        cache = (cached_teacher.reshape(-1, cached_teacher.shape[-1])
                 if cached_teacher is not None else None)
        loss, acc = mtp_chunked_objective(
            draft, target_h.reshape(-1, target_h.shape[-1])[valid],
            target_ids.reshape(-1)[valid], head.weight.detach(),
            head.bias.detach() if getattr(head, "bias", None) is not None else None,
            cache, valid.cpu(), width=vocab_chunk_size,
            softcap=getattr(model.config, "final_logit_softcap", None),
        )
        return loss, acc.item()
    d_flat = project_output_logits(model, draft)
    with torch.no_grad():
        if cached_teacher is not None:
            t_flat = cached_teacher.reshape(-1, cached_teacher.shape[-1])[valid.cpu()].to(
                device=d_flat.device, dtype=torch.float32, non_blocking=True
            )
        else:
            t_flat = project_output_logits(model, target_h.reshape(-1, target_h.shape[-1])[valid])
    y_flat = target_ids.reshape(-1)[valid]
    kl = F.kl_div(F.log_softmax(d_flat, dim=-1), F.log_softmax(t_flat, dim=-1),
                  log_target=True, reduction="batchmean")
    ce = F.cross_entropy(d_flat, y_flat)
    with torch.no_grad():
        teacher_top1 = t_flat.argmax(-1)
        acc = (d_flat.argmax(-1) == teacher_top1).float().mean().item()
    return kl + 0.1 * ce, acc


def evaluate_mtp(model, hierarchy, samples, batch_size=64, cached_teacher=None, *, vocab_chunk_size=0):
    h, e, th, tid, mask = samples
    total_loss, total_acc, total_count = 0.0, 0.0, 0
    with torch.no_grad():
        for start in range(0, len(h), batch_size):
            end = min(len(h), start + batch_size)
            weight = int(mask[start:end].sum().item())
            t_slice = cached_teacher[start:end] if cached_teacher is not None else None
            loss, acc = mtp_batch_loss(model, hierarchy, h[start:end], e[start:end],
                                       th[start:end], tid[start:end], mask[start:end],
                                       cached_teacher=t_slice, vocab_chunk_size=vocab_chunk_size)
            total_loss += loss.item() * weight
            total_acc += acc * weight
            total_count += weight
    return total_loss / total_count, total_acc / total_count


def train_mtp(model,hierarchy,training,validation,tail,steps,lr,device,optimizer_name="adamw", *, vocab_chunk_size=0):
    train_samples=collect_mtp_samples(model,hierarchy,training,tail,device)
    val_samples=collect_mtp_samples(model,hierarchy,validation,tail,device)
    train_teacher=cache_mtp_teacher_logits(model,train_samples[2],train_samples[4])
    val_teacher=cache_mtp_teacher_logits(model,val_samples[2],val_samples[4])
    initial_loss,initial_acc=evaluate_mtp(model,hierarchy,val_samples,cached_teacher=val_teacher, vocab_chunk_size=vocab_chunk_size)
    if not np.isfinite(initial_loss):
        raise ValueError("non-finite initial MTP validation loss")
    mtp_params=[hierarchy.mtp_down.weight,hierarchy.mtp_up.weight]
    best_loss,best_acc=initial_loss,initial_acc
    best_weights={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()
                  if k.startswith("mtp_")}
    mtp_steps_total=max(32,steps*4)
    mtp_lr=max(lr*10.0,3e-3)
    optimizer = _calibration_optimizer(optimizer_name, mtp_params, lr=mtp_lr, device=device)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=mtp_steps_total,eta_min=0.1*mtp_lr)
    h,e,th,tid,mask=train_samples
    batch_size=min(64,len(h))
    eval_every=max(1,mtp_steps_total//4)
    for step in range(mtp_steps_total):
        optimizer.zero_grad()
        if batch_size < len(h):
            indices = torch.randint(0, len(h), (batch_size,), device=device)
            t_batch = train_teacher[indices.cpu()] if train_teacher is not None else None
            loss, _ = mtp_batch_loss(model, hierarchy, h[indices], e[indices],
                                     th[indices], tid[indices], mask[indices],
                                     cached_teacher=t_batch, vocab_chunk_size=vocab_chunk_size)
        else:
            loss, _ = mtp_batch_loss(model, hierarchy, h, e, th, tid, mask,
                                     cached_teacher=train_teacher, vocab_chunk_size=vocab_chunk_size)
        if not torch.isfinite(loss):
            raise ValueError("non-finite MTP calibration loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
        optimizer.step()
        scheduler.step()
        if (step + 1) % eval_every == 0 or step + 1 == mtp_steps_total:
            val_loss, val_acc = evaluate_mtp(model, hierarchy, val_samples, cached_teacher=val_teacher)
            if np.isfinite(val_loss) and val_loss < best_loss:
                best_loss, best_acc = val_loss, val_acc
                best_weights = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()
                                if k.startswith("mtp_")}
    state = hierarchy.state_dict()
    for key, value in best_weights.items():
        state[key] = value.to(device)
    hierarchy.load_state_dict(state)
    return {
        "mtp_steps": hierarchy.mtp_steps,
        "mtp_rank": hierarchy.mtp_rank,
        "mtp_val_loss_initial": initial_loss,
        "mtp_val_loss_final": best_loss,
        "mtp_val_top1_acc": best_acc,
        **({"mtp_vocab_chunk_size": vocab_chunk_size} if vocab_chunk_size else {}),
    }


def export(module, path, source, config, audit):
    tensors = {}
    for key, value in module.state_dict().items():
        if key == "scale":
            tensors["embedding_rms"] = value.detach().cpu().float().numpy().reshape(1)
        else:
            value = value.softmax(-1) if key == "chunk_weights" else value
            tensors[key.removesuffix(".weight")] = value.detach().cpu().float().numpy()
    write_sidecar(path, source, config, audit, tensors)


def train(args,source,source_sha,path):
    _require_torch_backend()
    mtp_steps=getattr(args,"mtp_steps",0)
    mtp_rank=getattr(args,"mtp_rank",None) or args.rank
    salience_heads=getattr(args,"salience_heads",None) or 1
    nonlinear_mlp=bool(getattr(args,"nonlinear_mlp",False))
    optimizer_name=(getattr(args,"optimizer",None) or "adamw").strip().lower()
    if optimizer_name not in (*SUPPORTED_OPTIMIZERS, "fused-adamw"):
        raise ValueError(f"invalid calibration optimizer {optimizer_name!r}")
    reuse_response_log_softmax = bool(getattr(args, "reuse_response_log_softmax", False))
    distill_loss = getattr(args, "distill_loss", "kl")
    skew_alpha = float(getattr(args, "skew_alpha", 0.1))
    if distill_loss not in ("kl", "shared_skew_kl") or not 0.0 <= skew_alpha < 1.0:
        raise ValueError("invalid calibration distillation loss or skew alpha")
    if reuse_response_log_softmax and (distill_loss != "kl" or args.calibration_device != "cpu"):
        raise ValueError("log-softmax reuse currently supports CPU standard KL only")
    if distill_loss != "kl" and mtp_steps > 0:
        raise ValueError("shared skew KL currently supports hierarchy calibration, not MTP training")
    tail_kl_weight = float(getattr(args, "tail_kl_weight", 1.0))
    response_kl_weight = float(getattr(args, "response_kl_weight", 1.0))
    if not all(np.isfinite(x) and x >= 0 for x in (tail_kl_weight, response_kl_weight)):
        raise ValueError("distillation weights must be finite and nonnegative")
    names=("chunk_size","prefix_tokens","rank","prompt_tail_tokens","training_steps")
    config=dict(zip(names,(args.chunk,args.prefix,args.rank,args.tail,args.steps),strict=True))
    if not (4<=args.chunk<=2048 and args.chunk%4==0 and 2<=args.prefix<=32 and
            1<=args.rank<=256 and 0<=args.tail<args.chunk and 1<=args.steps and args.lr>0 and
            0<=mtp_steps<=4 and 1<=mtp_rank<=256):
        raise ValueError("invalid calibration dimensions or optimizer settings")
    if mtp_steps > 0:
        config["mtp_steps"] = mtp_steps
        config["mtp_rank"] = mtp_rank
    if salience_heads > 1:
        config["salience_heads"] = salience_heads
    if nonlinear_mlp:
        config["nonlinear_mlp"] = 1
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    train_raw, eval_raw = examples(args.train), examples(args.validation)
    if {r["prompt"] for r in train_raw} & {r["prompt"] for r in eval_raw}:
        raise ValueError("the calibration and validation prompts must be distinct")
    if getattr(args,"stream_calibration_tokens",False):
        training, validation = tokenize_pair(args.worker,source,train_raw,eval_raw,
            args.calibration_max_tokens,args.chunk,streaming=True)
    else:
        training = tokenize(args.worker, source, train_raw, args.calibration_max_tokens, args.chunk)
        validation = tokenize(args.worker, source, eval_raw, args.calibration_max_tokens, args.chunk)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(source.parent),
            gguf_file=source.name,
            local_files_only=True,
            dtype=torch.float32,
        )
    except (OSError, ValueError, NotImplementedError, KeyError) as error:
        raise TorchBackendUnavailable(f"the installed training backend cannot load {source.name}: {error}") from error
    device = torch.device(args.calibration_device)
    model = model.to(device).requires_grad_(False).eval()
    embeddings = model.get_input_embeddings().weight
    indices = torch.linspace(0, len(embeddings) - 1, min(512, len(embeddings)), device=embeddings.device).long()
    scale = embeddings[indices].float().square().mean().sqrt().item()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid input embedding scale")
    hierarchy = Hierarchy(
        embeddings.shape[1], args.chunk, args.prefix, args.rank, scale,
        mtp_steps=mtp_steps, mtp_rank=mtp_rank,
        salience_heads=salience_heads, nonlinear_mlp=nonlinear_mlp,
    ).to(device)
    sweep_scores = evaluate_gain_sweep(model, hierarchy, validation, args.tail, device, gains=(1.0, 0.1, 0.3))
    before = sweep_scores[1.0]
    if not np.isfinite(before):
        raise ValueError("non-finite held-out calibration metric")
    best_nll, best_gain = before, 1.0
    for gain in (0.1, 0.3):
        score = sweep_scores[gain]
        if np.isfinite(score) and score < best_nll:
            best_nll, best_gain = score, gain
    with torch.no_grad():
        hierarchy.converter_gate.fill_(best_gain)
    best_state = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()}
    teachers=teacher_targets(model,training,args.chunk,args.tail,device)
    base_params=[p for name,p in hierarchy.named_parameters() if not name.startswith("mtp_")]
    optimizer = _calibration_optimizer(optimizer_name, base_params, lr=args.lr, device=device)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps,eta_min=0.1*args.lr)
    eval_every=max(1,args.steps//4)
    log_every = max(1, int(getattr(args, "log_every", eval_every)))
    last_kl_metrics = {}
    for index in range(args.steps):
        optimizer.zero_grad()
        row = training[index % len(training)]
        target = True if teachers is None else teachers[index % len(training)]
        is_log_step = (index + 1) % log_every == 0 or index + 1 == args.steps
        if is_log_step:
            loss, kl_metrics = nll(
                model, hierarchy, row, args.tail, device, teacher=target,
                tail_kl_weight=tail_kl_weight, response_kl_weight=response_kl_weight,
                distill_loss=distill_loss, skew_alpha=skew_alpha,
                reuse_response_log_softmax=reuse_response_log_softmax,
                return_metrics=True,
            )
            last_kl_metrics = {
                k: float(v.item()) for k, v in kl_metrics.items() if v is not None
            }
        else:
            loss = nll(
                model, hierarchy, row, args.tail, device, teacher=target,
                tail_kl_weight=tail_kl_weight, response_kl_weight=response_kl_weight,
                distill_loss=distill_loss, skew_alpha=skew_alpha,
                reuse_response_log_softmax=reuse_response_log_softmax,
            )
        if not torch.isfinite(loss):
            raise ValueError("non-finite calibration loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_params, 1.0)
        optimizer.step()
        scheduler.step()
        if (index + 1) % eval_every == 0 or index + 1 == args.steps:
            score = evaluate(model, hierarchy, validation, args.tail, device)
            if np.isfinite(score) and score < best_nll:
                best_nll = score
                best_state = {k: v.detach().cpu().clone() for k, v in hierarchy.state_dict().items()}
    hierarchy.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    after = best_nll
    audit = {
        "validation_nll_initial": before,
        "validation_nll_final": after,
        "train_examples": len(training),
        "validation_examples": len(validation),
        "seed": 42,
        "tail_kl_weight": tail_kl_weight,
        "response_kl_weight": response_kl_weight,
        **({"reuse_response_log_softmax": True} if reuse_response_log_softmax else {}),
        **({"distill_loss": distill_loss, "skew_alpha": skew_alpha} if distill_loss != "kl" else {}),
    }
    if "tail_kl" in last_kl_metrics:
        audit["train_kl_tail_final"] = last_kl_metrics["tail_kl"]
    if "response_kl" in last_kl_metrics:
        audit["train_kl_response_final"] = last_kl_metrics["response_kl"]
    if not np.isfinite(after):
        raise ValueError("non-finite held-out calibration metric")
    if optimizer_name!="adamw":
        audit["optimizer"] = optimizer_name
        if optimizer_name == "fused-adamw":
            audit["adamw_fused"] = bool(optimizer.defaults.get("fused"))
    if mtp_steps>0:
        audit.update(train_mtp(model,hierarchy,training,validation,args.tail,args.steps,args.lr,device,optimizer_name=optimizer_name,
                               vocab_chunk_size=getattr(args, "mtp_vocab_chunk_size", 0)))
    for label,file in (("train",args.train),("validation",args.validation)):
        with file.open("rb") as stream:audit[label+"_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    export(hierarchy,path,source_sha,config,audit)
    return audit


def merge_sidecars(
    sidecars,
    grams=None,
    alpha=0.9,
    ridge=1e-4,
    *,
    domain_weights=None,
    calibration_inputs=None,
    nonlinear_mlp=False,
    strict_grams=False,
):
    """Opt-in closed-form RegMean / RegMean++ merging of K PHOTON sidecar dicts."""
    from photon_adapter.merging_and_ot import regmean_merge_sidecars

    return regmean_merge_sidecars(
        sidecars,
        grams=grams,
        alpha=alpha,
        ridge=ridge,
        domain_weights=domain_weights,
        calibration_inputs=calibration_inputs,
        nonlinear_mlp=nonlinear_mlp,
        strict_grams=strict_grams,
    )


def _load_sidecar_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: np.array(archive[k], copy=True) for k in archive.files}


def merge_sidecar_files(
    sidecar_paths,
    output_path,
    *,
    gram_paths=None,
    alpha=0.9,
    ridge=1e-4,
    domain_weights=None,
):
    """Load K sidecar ``.npz`` files, merge via RegMean++, and write ``output_path``."""
    paths = [Path(item) for item in sidecar_paths]
    if len(paths) < 2:
        raise ValueError("--merge-sidecars requires at least two sidecar paths")
    sidecars = [_load_sidecar_npz(item) for item in paths]

    grams = None
    if gram_paths:
        g_paths = [Path(item) for item in gram_paths]
        if len(g_paths) != len(paths):
            raise ValueError(
                f"--merge-grams count ({len(g_paths)}) must match --merge-sidecars count ({len(paths)})"
            )
        per_domain_grams = [_load_sidecar_npz(item) for item in g_paths]
        common_gram_keys = set(per_domain_grams[0].keys())
        for g_dict in per_domain_grams[1:]:
            common_gram_keys &= set(g_dict.keys())
        grams = {key: [g_dict[key] for g_dict in per_domain_grams] for key in sorted(common_gram_keys)}

    merged = merge_sidecars(
        sidecars,
        grams=grams,
        alpha=alpha,
        ridge=ridge,
        domain_weights=domain_weights,
    )
    from tempfile import TemporaryDirectory
    from bundle import publish_new_file

    out = Path(output_path)
    if out.suffix.lower() != ".npz":
        raise ValueError("merged sidecar output must end in .npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".photon-merge-", dir=out.parent) as folder:
        staged = Path(folder) / "sidecar.npz"
        np.savez(staged, **{k: np.asarray(v, dtype=np.float32) for k, v in merged.items()})
        publish_new_file(staged, out)
    return merged


def _build_merge_parser():
    parser = argparse.ArgumentParser(
        description="PHOTON sidecar calibration utilities (opt-in RegMean++ sidecar merging)."
    )
    parser.add_argument(
        "--merge-sidecars",
        nargs="+",
        metavar="SIDECAR_NPZ",
        help="Opt-in: merge two or more domain-specialized PHOTON sidecar .npz files via RegMean++.",
    )
    parser.add_argument(
        "--merge-grams",
        nargs="*",
        metavar="GRAM_NPZ",
        default=None,
        help="Optional per-domain Gram matrix .npz files matching --merge-sidecars order.",
    )
    parser.add_argument(
        "--merge-alpha",
        type=float,
        default=0.9,
        help="RegMean off-diagonal retention factor alpha in [0, 1] (default: 0.9).",
    )
    parser.add_argument(
        "--merge-ridge",
        type=float,
        default=1e-4,
        help="RegMean Tikhonov ridge damping (default: 1e-4).",
    )
    parser.add_argument(
        "--merge-weights",
        type=float,
        nargs="*",
        default=None,
        help="Optional per-domain scalar weights matching --merge-sidecars order.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .npz path for --merge-sidecars.",
    )
    return parser


def main(argv=None):
    parser = _build_merge_parser()
    args = parser.parse_args(argv)
    if not args.merge_sidecars:
        parser.error("specify --merge-sidecars to run the standalone sidecar merger")
    if args.output is None:
        parser.error("--output is required with --merge-sidecars")
    merge_sidecar_files(
        args.merge_sidecars,
        args.output,
        gram_paths=args.merge_grams,
        alpha=args.merge_alpha,
        ridge=args.merge_ridge,
        domain_weights=args.merge_weights,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
