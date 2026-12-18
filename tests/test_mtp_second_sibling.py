"""Native CPU test for the bounded two-sibling stochastic MTP path."""
import json
import subprocess
import sys

from bundle import resolve
from test_mtp_lossless import DEFAULT_WORKER, ROOT, converter_cmd, make_sidecar, make_synthetic_model


def test_native_mtp_secondary_sibling_checks_and_rolls_back(tmp_path):
    src=tmp_path/"tiny.gguf"; side=tmp_path/"mtp.gguf"; pkg=tmp_path/"tiny.photon"
    make_synthetic_model(src,seed=7128,ascii_output_bias=True)
    make_sidecar(src,side,mtp_steps=3)
    converter_cmd("convert",src,pkg,"--sidecar",side,"--retrieval-tokens","0")
    cfg=resolve(pkg,tmp_path/"cache")
    seeds=(42,123,777,1791,3049,7128,61001,73101)
    prompts=("A","Old archive content is here. " * 4)
    requests=[dict(prompt=prompt,budget=16,temperature=1.3,top_p=.85,seed=seed,
                   mtp_second_sibling=on,partial_top_p=True)
              for prompt in prompts for seed in seeds for on in (False,True)]
    def run(worker, rows):
        p=subprocess.run([str(worker),"serve-internal","512","1","cpu"],
            input="\n".join(map(json.dumps,[cfg,*rows]))+"\n",text=True,capture_output=True,check=True,timeout=28)
        return [json.loads(x) for x in p.stdout.splitlines()]
    ready,*res=run(DEFAULT_WORKER,requests)
    assert ready["mtp_second_sibling"] and len(res)==len(requests)
    totals=dict(drafted=0,accepted=0,kv_rollbacks=0)
    for i,row in enumerate(res):
        assert row["tokens"] and len(row["tokens"])<=16
        if i%2:
            audit=row["mtp_second_sibling"]
            assert audit["drafted"]>=audit["accepted"]>=audit["kv_rollbacks"]
            assert "partial_top_p" in row
            for k,v in audit.items(): totals[k]+=v
        else:
            assert "mtp_second_sibling" not in row
    assert all(totals.values()),totals
    replay=run(DEFAULT_WORKER,requests[1::2])[1:]
    assert [x["tokens"] for x in replay]==[x["tokens"] for x in res[1::2]]
    print(json.dumps(dict(seeds=list(seeds),prompts=len(prompts),on_requests=len(replay),**totals)))
    p=subprocess.run([sys.executable,str(ROOT/"photon.py"),"chat",str(pkg),"--mtp-second-sibling",
                      "--temperature","0","--max-tokens","8"],text=True,capture_output=True,timeout=6)
    assert p.returncode==2 and "requires sampling" in p.stderr
