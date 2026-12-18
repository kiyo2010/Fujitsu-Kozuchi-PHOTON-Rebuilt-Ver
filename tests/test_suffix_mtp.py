import json
import subprocess
from bundle import resolve
from test_mtp_lossless import DEFAULT_WORKER, converter_cmd, make_sidecar, make_synthetic_model


def test_suffix_mtp_with_actual_native_worker(tmp_path):
    src=tmp_path/"source.gguf"
    sc=tmp_path/"sidecar.gguf"
    ph=tmp_path/"tiny.photon"
    make_synthetic_model(src,seed=7128,ascii_output_bias=True)
    make_sidecar(src,sc,mtp_steps=3)
    converter_cmd("convert",src,ph,"--sidecar",sc,"--retrieval-tokens","0")
    cfg=resolve(ph,tmp_path/"cache")
    cases=[]
    for prompt in ("Inventory: a b a b a b a b; sample state a b a b a b. " * 4,
                   "A catalog entry said aaaaaaaa. The catalog's next item is note number six. " * 3):
        req=dict(prompt=prompt,budget=80,stream=False,temperature=0,top_p=1,seed=42)
        cases.extend((req,{**req,"greedy_suffix":True}))
    malformed=[{**cases[0],"temperature":0.7,"greedy_suffix":True},
               {**cases[0],"greedy_suffix":True,"grammar_token_sequences":[[100,101]]}]
    out=subprocess.run([str(DEFAULT_WORKER),"serve-internal","512","1","cpu"],
        input="\n".join(map(json.dumps,[cfg,*cases,*malformed]))+"\n",text=True,capture_output=True,check=True,timeout=15)
    ready,*r=map(json.loads,out.stdout.splitlines())
    assert ready["greedy_suffix"]
    stats=[]
    for off,on in zip(r[:4:2],r[1:4:2],strict=True):
        assert "greedy_suffix" not in off and off["tokens"]==on["tokens"]
        assert 0 <= on["greedy_suffix"]["accepted"]<=on["greedy_suffix"]["drafted"]<=on["mtp_drafted"]
        stats.append(on["greedy_suffix"])
    assert all("error" in bad and "tokens" not in bad for bad in r[4:])
    print(json.dumps(stats))
    assert sum(x["drafted"] for x in stats)>0 and sum(x["accepted"] for x in stats)>0


def test_suffix_public_entry_point(tmp_path):
    from pathlib import Path
    import sys
    root=Path(__file__).resolve().parents[1]
    src=tmp_path/"public.gguf"; sc=tmp_path/"params.gguf"; ph=tmp_path/"public.photon"
    make_synthetic_model(src,seed=7128,ascii_output_bias=True)
    make_sidecar(src,sc,mtp_steps=3)
    converter_cmd("convert",src,ph,"--sidecar",sc,"--retrieval-tokens","0")
    cli=[sys.executable,str(root/"photon.py"),"chat",str(ph),"--worker",str(DEFAULT_WORKER),
         "--context","512","--threads","1","--max-tokens","80","--bundle-cache",str(tmp_path/"cache"),
         "--prompt","Inventory: a b a b a b a b; sample state a b a b a b. " * 4]
    base=subprocess.run(cli,capture_output=True,text=True,check=True,timeout=8)
    cand=subprocess.run([*cli,"--greedy-suffix-draft"],capture_output=True,text=True,check=True,timeout=8)
    assert base.stdout and cand.stdout==base.stdout
    report=next(json.loads(line.split(" ",1)[1]) for line in cand.stderr.splitlines() if line.startswith("GREEDY_SUFFIX "))
    assert report["drafted"]>0 and report["accepted"]>0
