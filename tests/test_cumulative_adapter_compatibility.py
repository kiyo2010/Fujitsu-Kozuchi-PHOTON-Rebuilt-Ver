import pytest

torch = pytest.importorskip("torch")
from torch import nn

from photon_adapter.encoder import HierarchicalEncoder
from photon_adapter.icae_encoder import ICAEEncoder
from photon_adapter.injector import CrossAttentionInjector
from photon_adapter.lora_inject import LoRALinear


def test_lora_merge_does_not_mutate_frozen_base_or_serialize_fused_weights():
    base = nn.Linear(1, 1, bias=False).to(dtype=torch.float16)
    layer = LoRALinear(base, rank=1, alpha=1).eval()
    with torch.no_grad():
        base.weight.fill_(1)
        layer.lora_A.fill_(1)
        layer.lora_B.fill_(2048)
    reference = base.weight.detach().clone()
    assert (reference + torch.full_like(reference, 2048) - 2048).item() == 0
    x = torch.ones(1, 1, dtype=torch.float16)
    assert layer.merge_weights()
    assert layer(x).item() == 2048
    assert torch.equal(reference, base.weight)
    assert "_merged_weight" not in layer.state_dict()
    layer.enabled = False
    assert layer(x).item() == 1
    assert layer.unmerge_weights() and not layer.unmerge_weights()
    assert torch.equal(reference, base.weight)
    assert layer.merge_weights()
    layer.load_state_dict(layer.state_dict())
    assert not layer.merged
    assert torch.equal(reference, base.weight)


def test_disabled_cross_attention_keeps_legacy_keys_and_fused_kv_is_an_opt_in():
    torch.manual_seed(4)
    original = CrossAttentionInjector(16, heads=2)
    assert "attn.in_proj_weight" in original.state_dict()
    new = CrossAttentionInjector(16, heads=2, fused=True).eval()
    soft, live = torch.randn(1, 3, 16), torch.randn(1, 7, 16)
    with torch.no_grad():
        assert torch.equal(new(soft, live), new(soft, live, cached_kv=new.project_kv(soft)))
    with pytest.raises(ValueError, match="requires fused"):
        original.project_kv(soft)


@pytest.mark.parametrize("kwargs", [{}, {"bottleneck_dim": 2}, {"shared_slots": True}])
def test_projection_variants_produce_finite_outputs_and_gradients(kwargs):
    m = HierarchicalEncoder(16, soft_tokens=3, rank=4, group=2, stages=2, chunk=4, **kwargs)
    if not kwargs:
        assert "to_soft.weight" in m.state_dict()
    if kwargs.get("shared_slots"):
        assert "to_soft.weight" not in m.state_dict() and "soft_up.weight" in m.state_dict()
    out = m.encode_chunks(torch.randn(2, 27, 16))
    assert tuple(out.shape) == (2,3,16)
    out[0,0,0].backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_limited_gemma_logits_preserve_model_postprocessing():
    models = pytest.importorskip("transformers")
    torch.manual_seed(49)
    model = models.Gemma2ForCausalLM(models.Gemma2Config(
        vocab_size=64, hidden_size=32, intermediate_size=40, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=64, sliding_window=16, final_logit_softcapping=.03,
    )).eval()
    ids = torch.arange(3,12).reshape(1,-1)
    with torch.no_grad():
        x=model.get_input_embeddings()(ids)
        exact = model(inputs_embeds=x, use_cache=False).logits[:, -1:]
        limited = ICAEEncoder.decode_frozen(model, x, logits_to_keep=1)
        bypass = model.lm_head(model.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1:])
    assert exact.shape == limited.shape
    assert not torch.allclose(bypass, exact, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(limited, exact, rtol=1e-4, atol=1e-6)
