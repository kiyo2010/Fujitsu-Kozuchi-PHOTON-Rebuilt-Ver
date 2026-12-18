import pytest

torch=pytest.importorskip("torch")
from torch.nn import functional as F
from photon_adapter.lora_inject import LoRALinear, build_lora_plus_groups
from photon_adapter.losses import interpolated_teacher_kl, isolated_qa_kl


def test_lora_plus_has_exact_lr_groups_and_updates_only_trainables():
    base=torch.nn.Linear(2,2,bias=False)
    before=base.weight.detach().clone()
    mod=LoRALinear(base,rank=1)
    slots=torch.nn.Parameter(torch.zeros(2))
    params=[slots,mod.lora_A,mod.lora_B]
    groups=build_lora_plus_groups(params,[mod],lr=0.01,ratio=4)
    assert [x['lr'] for x in groups]==[0.01,0.04]
    assert [[id(p) for p in x["params"]] for x in groups]==[[id(slots),id(mod.lora_A)],[id(mod.lora_B)]]
    opt=torch.optim.AdamW(groups)
    y=mod(torch.ones(1,2)).sum()
    y.backward()
    assert mod.lora_B.grad.abs().sum()>0
    assert torch.count_nonzero(mod.lora_B)==0
    opt.step()
    assert torch.count_nonzero(mod.lora_B)>0 and torch.equal(base.weight,before)
    with pytest.raises(ValueError):
        build_lora_plus_groups(params+params,[mod],lr=0.01,ratio=4)
    with pytest.raises(ValueError):
        build_lora_plus_groups(params,[mod],lr=0.01,ratio=float('inf'))


def test_linear_interpolation_loss_uses_detached_target_and_fixed_eval():
    s=torch.tensor([[3.0,1.0,-4.0]],requires_grad=True)
    t=torch.tensor([[-2.0,2.0,1.0]],requires_grad=True)
    lp_s,lp_t=s.log_softmax(-1),t.log_softmax(-1)
    target=F.log_softmax(.3*s.detach()+.7*t.detach(),dim=-1)
    got=interpolated_teacher_kl(lp_s,lp_t,t=.7)
    direct=F.kl_div(lp_s,target,log_target=True,reduction="batchmean")
    torch.testing.assert_close(got,direct)
    got.backward()
    assert t.grad is None and torch.isfinite(s.grad).all()
    args=dict(model=None,student_prefix=None,teacher_embeds=None,response_start=1,
              response_ids=[1],student_logits=s,teacher_logits=t)
    assert torch.equal(isolated_qa_kl(**args),isolated_qa_kl(**args,interpolated_t=1.0))
    with pytest.raises(ValueError):
        isolated_qa_kl(**args,distill_loss="shared_skew_kl",interpolated_t=.4)
