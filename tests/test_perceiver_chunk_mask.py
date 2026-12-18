import pytest
torch=pytest.importorskip("torch")
from photon_adapter.encoder import HierarchicalEncoder, PerceiverChunkBottleneck


def test_perceiver_tail_mask_excludes_padding_actual_gradient():
    torch.manual_seed(64)
    x=torch.randn(3,5,16,requires_grad=True)
    layer=PerceiverChunkBottleneck(width=16,chunk=4,slots=2,key_dim=7)
    got=layer(x)
    assert got.shape==(3,4,16)
    torch.testing.assert_close(got[:,2],x[:,4],rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(got[:,3],x[:,4],rtol=1e-6,atol=1e-6)
    got.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.query.grad).all() and layer.query.grad.abs().sum()>0


def test_encoder_variant_serialization_compatible_default_and_combination():
    torch.manual_seed(164)
    earlier=HierarchicalEncoder(16,soft_tokens=3,rank=4,group=2,stages=2,chunk=4,shared_slots=True)
    torch.manual_seed(164)
    current=HierarchicalEncoder(16,soft_tokens=3,rank=4,group=2,stages=2,chunk=4,shared_slots=True,
                                perceiver_dim=None,perceiver_chunk_slots=1)
    assert all(torch.equal(t,current.state_dict()[name]) for name,t in earlier.state_dict().items())
    special=HierarchicalEncoder(16,soft_tokens=3,rank=4,group=2,stages=2,chunk=4,shared_slots=True,
                                perceiver_dim=5,perceiver_chunk_slots=2)
    assert set(special.state_dict())-set(earlier.state_dict())=={"perceiver.query","perceiver.keys.weight"}
    x=torch.randn(1,23,16)
    got=special.encode_chunks(x)
    assert got.shape==(1,3,16) and torch.isfinite(got).all()
    special.recursive_consistency(x,got).backward()
    assert special.perceiver.keys.weight.grad.abs().sum()>0
