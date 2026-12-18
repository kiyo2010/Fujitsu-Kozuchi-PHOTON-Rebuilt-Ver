import math
import pytest

torch = pytest.importorskip("torch")
from photon_adapter.sparse_teacher import pack_teacher, sparse_tail_kl
from photon_adapter.train_icae import TeacherLogitCache


def test_grouped_kl_is_lower_bound_and_full_vocab_parity():
    t = torch.tensor([[2.0,-1.0,3.0,0.0],[0.0,0.5,-0.25,2.0]],dtype=torch.double)
    s = torch.tensor([[0.5,1.0,3.0,0.5],[1.0,-1.0,0.5,1.0]],dtype=torch.double,requires_grad=True)
    k = pack_teacher(t,2,required=torch.tensor([1,0]))
    assert k.indices.equal(torch.tensor([[2,1],[3,0]],dtype=torch.int32))
    assert k.tail_log is not None
    torch.testing.assert_close(k.log_probs.exp().sum(-1)+k.tail_log.exp(),torch.ones(2,dtype=torch.double))
    p = t.softmax(-1)
    q = s.softmax(-1)
    grouped_p = [p[0,[2,1,0,3]],p[1,[3,0,1,2]]]
    grouped_q = [q[0,[2,1,0,3]],q[1,[3,0,1,2]]]
    one = torch.stack([torch.cat((x[:2],x[2:].sum().reshape(1))) for x in grouped_p])
    two = torch.stack([torch.cat((x[:2],x[2:].sum().reshape(1))) for x in grouped_q])
    manual = (one*(one.log()-two.log())).sum()/2
    approx = sparse_tail_kl(s,k)
    torch.testing.assert_close(approx,manual,rtol=1e-12,atol=1e-12)
    dense = torch.nn.functional.kl_div(s.log_softmax(-1), t.log_softmax(-1), log_target=True,reduction="batchmean")
    torch.testing.assert_close(sparse_tail_kl(s,pack_teacher(t,4)),dense,rtol=1e-12,atol=1e-12)
    assert 0 <= approx.item() < dense.item()
    approx.backward()
    assert torch.isfinite(s.grad).all()


def test_tail_log_is_finite_when_retained_mass_rounds_to_one():
    logits=torch.tensor([[1000.0,0.0,-1.0]])
    s=torch.tensor([[0.0,1000.0,-1.0]],requires_grad=True)
    packed=pack_teacher(logits,1)
    assert packed.log_probs.item()==0.0
    assert packed.tail_log.item()==pytest.approx(math.log1p(math.exp(-1))-1000,rel=1e-7)
    score=sparse_tail_kl(s,packed)
    assert score.item()==pytest.approx(1000.0)
    score.backward()
    assert torch.isfinite(s.grad).all()


def test_sparse_cache_counts_storage_and_evicts():
    rows=[{"r":0},{"r":1}]
    logits=torch.arange(512,dtype=torch.float32).reshape(2,256)
    stored=pack_teacher(logits,8)
    assert stored.nbytes == 136
    cache=TeacherLogitCache(stored.nbytes)
    cache.put_sparse(rows[0],stored)
    assert cache.get(rows[0],"cpu").indices.equal(stored.indices)
    cache.put_sparse(rows[1],stored)
    assert cache.get(rows[0],"cpu") is None
    assert cache.audit()==dict(max_bytes=136,bytes=136,entries=1,hits=1,misses=1,evictions=1)
    with pytest.raises(ValueError): pack_teacher(logits,257)
    with pytest.raises(ValueError): pack_teacher(logits,1,required=torch.tensor([-1,0]))
    with pytest.raises(ValueError): sparse_tail_kl(logits[:,:-1],stored)
