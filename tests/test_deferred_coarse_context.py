import json
import subprocess
from bundle import resolve
from test_mtp_lossless import DEFAULT_WORKER,converter_cmd,make_sidecar,make_synthetic_model


def test_real_worker_coarse_context_absent_until_first_rollover(tmp_path):
    src=tmp_path/"tiny.gguf"; sc=tmp_path/"weights.gguf"; pkg=tmp_path/"model.photon"
    make_synthetic_model(src,seed=7128,ascii_output_bias=True)
    make_sidecar(src,sc,mtp_steps=3)
    converter_cmd("convert",src,pkg,"--sidecar",sc,"--retrieval-tokens","0")
    cfg=resolve(pkg,tmp_path/"cache")
    requests=[]
    for label, prompt, budget in (("no_archive","A",1),("rollover","A",25),
                                   ("archive","Lots of archive entries with the label visible. "*4,16)):
        common=dict(prompt=prompt,budget=budget,stream=False,top_p=1,temperature=0,seed=42)
        requests.append((label,common))
    cases=[{**common,**({"defer_coarse":True} if on else {})}
           for _,common in requests for on in (False,True)]
    p=subprocess.run([str(DEFAULT_WORKER),"serve-internal","512","1","cpu"],
        input="\n".join(map(json.dumps,[cfg,*cases]))+"\n",text=True,capture_output=True,check=True,timeout=16)
    ready,*res=[json.loads(x) for x in p.stdout.splitlines()]
    assert ready["defer_coarse"]
    expected=[dict(allocations=0,first_on_rollover=False),dict(allocations=1,first_on_rollover=True),
              dict(allocations=1,first_on_rollover=False)]
    for key, before, after, control in zip((tag for tag,_ in requests),res[::2],res[1::2],expected,strict=True):
        assert before["tokens"] == after["tokens"] and before["text"] == after["text"]
        assert before["global_positions"] == after["global_positions"] and before["max_local_positions"]==after["max_local_positions"]
        assert "coarse_context" not in before
        assert after["coarse_context"] == control,key
        print(json.dumps(dict(route=key,ids=len(after["tokens"]),global_positions=after["global_positions"],**control)))
