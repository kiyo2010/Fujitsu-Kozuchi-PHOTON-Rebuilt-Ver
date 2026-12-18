from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
from photon_adapter.icae_encoder import ICAEEncoder


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(8, 8, bias=False)
        self.self_attn.v_proj = torch.nn.Linear(8, 8, bias=False)


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer()])

    def forward(self, *, inputs_embeds, use_cache=False):
        a = self.layers[0].self_attn
        return SimpleNamespace(last_hidden_state=a.v_proj(a.q_proj(inputs_embeds)).tanh())


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()

    def forward(self, *, inputs_embeds, past_key_values=None, use_cache=False):
        return SimpleNamespace(logits=self.model(inputs_embeds=inputs_embeds).last_hidden_state)


def exercise(checkpoint_enabled):
    torch.manual_seed(42)
    model = Model().requires_grad_(False)
    enc = ICAEEncoder(model, 8, soft_tokens=2, lora_rank=2, gradient_checkpointing=checkpoint_enabled)
    with torch.no_grad():
        for module in enc.lora_modules:
            module.lora_B.fill_(0.1)
    enc.train()
    x = torch.randn(1, 3, 8)
    y = enc.encode(x)
    logits = enc.decode_frozen(model, y, enc.lora_modules)
    assert not any(m.enabled for m in enc.lora_modules)
    loss = logits.square().mean()
    loss.backward()
    assert not any(m.enabled for m in enc.lora_modules)
    grads = [p.grad.detach().clone() for p in enc.trainable_parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(torch.count_nonzero(g).item() > 0 for g in grads)
    return loss.detach().clone(), grads


def test_checkpoint_replays_encoder_lora_state_and_restores_decoder_state():
    reference, grads_ref = exercise(False)
    actual, grads_actual = exercise(True)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert len(grads_actual) == len(grads_ref)
    for a, b in zip(grads_actual, grads_ref):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_cli_checkpointing_is_opt_in_and_rejects_kv(capsys):
    from photon_adapter.train_icae import build_parser, main

    args = ["--train", "missing-train", "--validation", "missing-val",
            "--gguf", "missing-model", "--output", "unused"]
    assert build_parser().parse_args(args).gradient_checkpointing is False
    with pytest.raises(SystemExit) as error:
        main([*args, "--inject", "kv", "--gradient-checkpointing"])
    assert error.value.code == 2
    assert "requires --inject soft_prompt" in capsys.readouterr().err
