"""Math and CLI guards for common response log-softmax during calibration."""
import subprocess
import sys
from pathlib import Path

import pytest

torch=pytest.importorskip("torch")
from torch.nn import functional as F


@pytest.mark.parametrize("tail", [0,3])
def test_shared_response_log_probs_preserve_ce_and_kl_gradients(tail):
    torch.manual_seed(2)
    logits=torch.randn(tail+4,23,dtype=torch.float32,requires_grad=True)
    t=F.log_softmax(torch.randn_like(logits),dim=-1)
    ids=torch.arange(4)
    old_ce=F.cross_entropy(logits[tail:],ids,reduction="sum")
    old_kl=F.kl_div(F.log_softmax(logits[tail:],dim=-1),t[tail:],log_target=True,reduction="sum")
    response=F.log_softmax(logits[tail:],dim=-1)
    new_ce=F.nll_loss(response,ids,reduction="sum")
    new_kl=F.kl_div(response,t[tail:],log_target=True,reduction="sum")
    assert torch.equal(old_ce,new_ce) and torch.equal(old_kl,new_kl)
    a=torch.autograd.grad(old_ce + old_kl,logits)[0]
    b=torch.autograd.grad(new_ce + new_kl,logits)[0]
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    assert not tail or a[:tail].count_nonzero().item()==0


@pytest.mark.parametrize("backend,device,objective",[("native","cpu","kl"),("torch","cuda","kl"),
                                                        ("torch","cpu","shared_skew_kl")])
def test_cli_reuse_response_log_probs_requires_cpu_torch_kl(tmp_path,backend,device,objective):
    path=Path(__file__).parents[1]/"converter.py"
    res=subprocess.run([sys.executable,str(path),"convert","unused.gguf",str(tmp_path/"unused.photon"),
                        "--calibration-backend",backend,"--calibration-device",device,
                        "--distill-loss",objective,"--reuse-response-log-softmax"],
                       capture_output=True,text=True,timeout=6)
    assert res.returncode==2 and "requires CPU torch standard KL" in res.stderr
