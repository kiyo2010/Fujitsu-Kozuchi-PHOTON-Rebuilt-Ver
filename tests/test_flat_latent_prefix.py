"""Native MTP test for the flat HierGen prefix buffer, including rollout and TEAL."""
import json
import subprocess

import numpy as np
from gguf import GGUFReader

from bundle import resolve
from test_mtp_lossless import DEFAULT_WORKER, converter_cmd, make_sidecar, make_synthetic_model


def test_flat_prefix_preserves_token_ids_and_real_mtp(tmp_path):
    src = tmp_path / "tiny.gguf"
    sc = tmp_path / "sidecar.gguf"
    pkg = tmp_path / "tiny.photon"
    make_synthetic_model(src, seed=7128, ascii_output_bias=True)
    make_sidecar(src, sc, mtp_steps=3)
    # The shared MTP fixture has no learned prefix. Give this fixture a fixed
    # nonzero, finite bias; both A/B arms use exactly these same weights.
    sidecar = GGUFReader(sc, mode="r+")
    bias = next(t for t in sidecar.tensors if t.name == "photon.converter_bias")
    bias.data[:] = np.linspace(-0.01, 0.01, bias.data.size, dtype=np.float32).reshape(bias.data.shape)
    sidecar.data.flush()
    del bias, sidecar
    converter_cmd("convert", src, pkg, "--sidecar", sc, "--retrieval-tokens", "0")
    cfg = resolve(pkg, tmp_path / "cache")
    cases = [
        dict(prompt="A", budget=1),
        dict(prompt="A", budget=25, defer_coarse=True),
        dict(prompt="Lots of archive entries with the label visible. " * 4, budget=16, teal_tau=0.0),
        dict(prompt="Lots of archive entries with the label visible. " * 4,
             budget=16, fast_prefill=True, coarse_prefill_batch=3),
    ]
    matrix = [dict(x, top_p=1, temperature=0, seed=42, flat_latent_prefix=flag)
              for x in cases for flag in (False, True)]
    p = subprocess.run([str(DEFAULT_WORKER), "serve-internal", "512", "1", "cpu"],
                       input="\n".join(map(json.dumps, [cfg, *matrix])) + "\n",
                       text=True, capture_output=True, check=True, timeout=16)
    ready, *res = [json.loads(x) for x in p.stdout.splitlines()]
    assert ready["flat_latent_prefix"]
    for i, (off, on) in enumerate(zip(res[::2], res[1::2], strict=True)):
        keys = ("tokens", "text", "global_positions", "max_local_positions", "mtp_drafted",
                "mtp_accepted", "mtp_verify_batches", "coarse_prefill", "coarse_context", "teal")
        assert all(off.get(k) == on.get(k) for k in keys)
        assert "flat_latent_prefix" not in off
        activity = on["flat_latent_prefix"]
        assert activity["batches"] >= int(i > 0)
        assert (activity["rows"] > 0) == (i > 0)
        if i:
            assert on["mtp_drafted"] > 0 and on["mtp_verify_batches"] > 0
        print(json.dumps(dict(case=i, ids=len(on["tokens"]), mtp=on["mtp_drafted"], accepted=on["mtp_accepted"], **activity)))
