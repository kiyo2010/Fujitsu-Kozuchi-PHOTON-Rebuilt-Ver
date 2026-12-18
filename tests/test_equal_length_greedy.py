from types import SimpleNamespace
import pytest
torch=pytest.importorskip("torch")
from photon_adapter.greedy_eval import (evaluate_greedy_fact, greedy_continue,
                                        greedy_continue_equal_length)
from photon_adapter.icae_encoder import ICAEEncoder
from photon_adapter.runtime_utils import load_frozen_model, tokenize_transformers
from test_mtp_lossless import make_synthetic_model


class SelectablePast:
    def __init__(self, rows):
        self.rows=rows

    def batch_select_indices(self, idx):
        self.rows=self.rows.index_select(0,idx)


class AsymmetricEosModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(9,1)
        self.generation_config=SimpleNamespace(eos_token_id=0)
        self.calls=[]

    def get_input_embeddings(self): return self.emb

    def forward(self, inputs_embeds, past_key_values=None, use_cache=True, logits_to_keep=1):
        n=inputs_embeds.shape[0]
        self.calls.append(n)
        if past_key_values is None:
            remaining=inputs_embeds[:,0,0].to(dtype=torch.long)
        else:
            remaining=past_key_values.rows
        tok=torch.where(remaining>0,remaining,0)
        logits=torch.zeros(n,1,9)
        logits[torch.arange(n),0,tok]=4.0
        return SimpleNamespace(logits=logits,past_key_values=SelectablePast(remaining-1))


def test_ended_sequence_compacts_but_preserves_both_real_outputs():
    fake=AsymmetricEosModel()
    prompts=[torch.tensor([[1.0]]),torch.tensor([[3.0]])]
    assert greedy_continue_equal_length(fake,prompts,6)==[[1],[3,2,1]]
    assert fake.calls==[2,2,1,1]
    assert [greedy_continue(fake,x,6) for x in prompts]==[[1],[3,2,1]]


def test_seeded_tiny_gguf_same_length_batch_scores_equal_single(tmp_path):
    path=tmp_path/"model.gguf"
    make_synthetic_model(path,seed=9121)
    raw=[
        {"document":"Location a1 carries a lock number. "+str(i), "question":q, "response":" 52"}
        for i,q in enumerate(("Where?","What?","Where?","Which exact one?","What?"))
    ]
    rows,tok=tokenize_transformers(path,raw,256,8)
    model=load_frozen_model(path,"cpu","float32")
    torch.manual_seed(42)
    embed=model.get_input_embeddings()
    encoder=ICAEEncoder(model,32,soft_tokens=4,lora_rank=2,lora_alpha=2.0,inject="soft_prompt")
    seen=[]
    hook=model.register_forward_pre_hook(lambda module,args,kwargs: seen.append(kwargs["inputs_embeds"].shape[0]) if "inputs_embeds" in kwargs else None,with_kwargs=True)
    a=evaluate_greedy_fact(model,encoder,embed,rows,tok,max_new_tokens=10)
    off_calls=list(seen);seen.clear()
    b=evaluate_greedy_fact(model,encoder,embed,rows,tok,max_new_tokens=10,batch_size=3)
    on_calls=list(seen);hook.remove()
    assert a==b
    assert set(off_calls)=={1} and max(on_calls)>1 and len(on_calls)<len(off_calls)
    print(f"batch sizes {sorted(set(on_calls))}; decoder forward invocations {len(off_calls)} vs {len(on_calls)} (tiny fixtures only)")
