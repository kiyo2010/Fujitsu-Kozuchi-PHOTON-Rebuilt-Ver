from pathlib import Path
import json
import math
import subprocess
import sys
from bundle import resolve
from test_mtp_lossless import DEFAULT_WORKER, converter_cmd, make_sidecar, make_synthetic_model


def test_native_coarse_prefill_executes_new_batch_limits_with_mtp(tmp_path):
    source=tmp_path/"tiny.gguf"
    sidecar=tmp_path/"params.gguf"
    model=tmp_path/"tiny.photon"
    make_synthetic_model(source,seed=7128,extra_vocab=4096)
    make_sidecar(source,sidecar,mtp_steps=3)
    converter_cmd("convert",source,model,"--sidecar",sidecar,"--retrieval-tokens","0")
    cfg=resolve(model,tmp_path/"cache")
    set_request=dict(prompt="Inventory record: stored number six, shelf code J. " * 4, stream=False, budget=18,
                     temperature=0.7,top_p=0.025,seed=42,partial_top_p=True)
    rows=[cfg,set_request,*[dict(set_request,coarse_prefill_batch=x) for x in (128,7,1,129,0,1.25,"8")]]
    run=subprocess.run([str(DEFAULT_WORKER),"serve-internal","512","1","cpu"],
        input="\n".join(map(json.dumps,rows))+"\n",text=True,capture_output=True,check=True,timeout=18)
    ready,base,*out=[json.loads(line) for line in run.stdout.splitlines()]
    assert ready["coarse_prefill_batch"] and "coarse_prefill" not in base
    assert base["partial_top_p"]["fast"]>0 and base["mtp_drafted"]>0
    caps=[]
    for x,case in zip((128,7,1),out[:3],strict=True):
        assert case["tokens"]==base["tokens"]
        assert case["mtp_accepted"]==base["mtp_accepted"]
        counters=case["coarse_prefill"]
        assert counters["limit"]==x and counters["calls"]==math.ceil(counters["rows"]/x) and counters["rows"]>0
        assert counters["largest_call"]==min(x,counters["rows"])
        caps.append(counters)
    assert caps[0]["calls"]==1 and caps[0]["rows"] > 7 and caps[-1]["calls"]>caps[1]["calls"]
    assert all("error" in bad and "tokens" not in bad for bad in out[3:])
    print(json.dumps(dict(native_trace=caps, exact_generate_ids=len(base["tokens"]))))


def test_cli_rejects_out_of_range_without_opening_bundle(tmp_path):
    args=[sys.executable,str(Path(__file__).resolve().parents[1]/"photon.py"),"chat",
          str(tmp_path/"missing.photon"),"--coarse-prefill-batch","129"]
    out=subprocess.run(args,capture_output=True,text=True,timeout=8)
    assert out.returncode==2 and "--coarse-prefill-batch must be between 1 and 128" in out.stderr
