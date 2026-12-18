"""Lossless opt-in GGUF sidecar encoding, finite inputs and native generation parity."""
import json
import subprocess

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader

from bundle import resolve
from converter import SIDE_CAR_HALF_OPERATORS
from test_mtp_lossless import DEFAULT_WORKER, converter_cmd, make_sidecar, make_synthetic_model


def test_lossless_f16_storage_restores_operator_bits_and_mtp(tmp_path):
    src = tmp_path/"tiny.gguf"
    sc = tmp_path/"source-sidecar.gguf"
    full = tmp_path/"fp32.photon"
    exact = tmp_path/"fp16.photon"
    make_synthetic_model(src, seed=7128, ascii_output_bias=True)
    make_sidecar(src, sc, mtp_steps=3)

    # A negative control with its original non-representable MTP FP32 weights.
    res = converter_cmd("convert", src, exact, "--sidecar", sc, "--exact-f16-sidecar", success=False)
    assert "cannot be stored as F16 without changing" in res.stderr
    assert not exact.exists()

    # Test the storage change in isolation: identical half-representable input
    # values for both arms, including nonzero MTP coefficients and signed zero.
    orig = GGUFReader(sc, mode="r+")
    for t in orig.tensors:
        if t.name in SIDE_CAR_HALF_OPERATORS:
            t.data[:] = t.data.astype(np.float16).astype(np.float32)
            t.data.flat[0] = -0.0
        if t.name == "photon.converter_bias":
            t.data[:] = np.linspace(-0.01,0.01,t.data.size,dtype=np.float32).reshape(t.data.shape)
    orig.data.flush()
    del t, orig

    for target,opt in [(full,[]),(exact,["--exact-f16-sidecar"])]:
        converter_cmd("convert",src,target,"--sidecar",sc,"--retrieval-tokens","0",*opt)
    assert full.stat().st_size > exact.stat().st_size
    configs = [resolve(v,tmp_path/"cache") for v in (full,exact)]
    assert "operator_storage" not in configs[0]["hierarchy"]
    assert configs[1]["hierarchy"]["operator_storage"] == "f16_exact"
    tensors = [GGUFReader(x["hierarchy"]["weights"]).tensors for x in configs]
    for a,b in zip(*tensors,strict=True):
        assert a.name==b.name
        assert b.tensor_type == (GGMLQuantizationType.F16 if b.name in SIDE_CAR_HALF_OPERATORS else GGMLQuantizationType.F32)
        assert np.array_equal(a.data.view(np.uint32), b.data.astype(np.float32).view(np.uint32))

    requests = [
        dict(prompt="The old archive uses this code and context. " * 4,budget=16,top_p=1,temperature=0,seed=42),
        dict(prompt="The old archive uses this code and context. " * 4,budget=16,top_p=1,temperature=0,seed=42,
             flat_latent_prefix=True,teal_tau=0.0),
    ]
    results=[]
    for cfg in configs:
        p=subprocess.run([str(DEFAULT_WORKER),"serve-internal","512","1","cpu"],
            input="\n".join(map(json.dumps,[cfg,*requests]))+"\n",text=True,capture_output=True,check=True,timeout=20)
        ready,*rs=[json.loads(x) for x in p.stdout.splitlines()]
        assert ready["ready"] and len(rs)==2
        results.append(rs)
    for off,on in zip(*results,strict=True):
        assert all(off.get(k)==on.get(k) for k in ("text","tokens","mtp_drafted","mtp_accepted","mtp_verify_batches",
            "flat_latent_prefix","teal","max_local_positions","global_positions"))
        assert on["mtp_drafted"] > 0
    assert results[1][1]["flat_latent_prefix"]["rows"] > 0
    print(json.dumps(dict(fp32_bytes=full.stat().st_size,fp16_bytes=exact.stat().st_size,
                          ids=[len(r["tokens"]) for r in results[1]],mtp_drafted=[r["mtp_drafted"] for r in results[1]])))
