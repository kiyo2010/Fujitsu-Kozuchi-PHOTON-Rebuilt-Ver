from pathlib import Path
import json
import subprocess

from bundle import resolve
from test_mtp_lossless import DEFAULT_WORKER, converter_cmd, make_sidecar, make_synthetic_model


def test_partial_top_p_native_seeded_mtp_generation(tmp_path):
    source = tmp_path/"wide.gguf"
    sidecar = tmp_path/"weights.gguf"
    bundle = tmp_path/"wide.photon"
    make_synthetic_model(source, seed=7128, extra_vocab=4096)
    make_sidecar(source, sidecar, mtp_steps=3)
    converter_cmd("convert", source, bundle, "--sidecar", sidecar, "--retrieval-tokens", "0")
    ready_bundle = resolve(bundle, tmp_path/"cache")
    routes=[]
    for temp,mass,seed in ((0.7,0.025,42),(0.4,0.45,7),(1.1,0.90,23)):
        settings=dict(prompt="Inventory 69: the code was moved to shelf six. Answer using the record. " * 2,
                      budget=24,stream=False,temperature=temp,top_p=mass,seed=seed)
        routes += [settings,{**settings,"partial_top_p":True}]
    invalid = {**routes[0],"temperature":0.0,"partial_top_p":True}
    r = subprocess.run([str(DEFAULT_WORKER),"serve-internal","512","1","cpu"],
        input="\n".join(map(json.dumps,[ready_bundle,*routes,invalid])) + "\n",
        text=True,capture_output=True,check=True,timeout=18)
    ready,*responses = [json.loads(line) for line in r.stdout.splitlines()]
    assert ready["ready"] and ready["partial_top_p"]
    assert "error" in responses.pop()
    native=[]
    for off,on in zip(responses[::2],responses[1::2],strict=True):
        assert off["tokens"] == on["tokens"] and off["text"] == on["text"]
        assert "partial_top_p" not in off
        assert off["mtp_drafted"]>0 and off["mtp_verify_batches"]>0
        assert on["mtp_accepted"]==off["mtp_accepted"]
        fast, fallback = on["partial_top_p"]["fast"],on["partial_top_p"]["fallback"]
        assert fast + fallback > 0
        native.append(dict(fast=fast, fallback=fallback, tokens=len(on["tokens"]),
                           mtp_accepted=on["mtp_accepted"],mtp_drafted=on["mtp_drafted"]))
    assert native[0]["fast"]>0 and native[-1]["fallback"]>0
    print(json.dumps(native))


def test_partial_top_p_public_chat_entry_point(tmp_path):
    source = tmp_path/"public-wide.gguf"
    sidecar = tmp_path/"public-weights.gguf"
    bundle = tmp_path/"public-wide.photon"
    make_synthetic_model(source, seed=7128, extra_vocab=4096)
    make_sidecar(source, sidecar, mtp_steps=3)
    converter_cmd("convert", source, bundle, "--sidecar", sidecar, "--retrieval-tokens", "0")
    from sys import executable
    root = Path(__file__).resolve().parents[1]
    args=[executable,str(root/"photon.py"),"chat",str(bundle),"--worker",str(DEFAULT_WORKER),
          "--bundle-cache",str(tmp_path/"cache"),"--context","512","--threads","1",
          "--temperature","0.7","--top-p","0.025","--seed","42","--max-tokens","12",
          "--prompt","Inventory 69: a shelf number was assigned to the new lot. " * 2]
    base=subprocess.run(args,text=True,capture_output=True,check=True,timeout=10)
    on=subprocess.run([*args,"--partial-top-p"],text=True,capture_output=True,check=True,timeout=10)
    assert base.stdout and base.stdout==on.stdout
    receipt=next(line.split(" ",1)[1] for line in on.stderr.splitlines() if line.startswith("PARTIAL_TOP_P "))
    assert json.loads(receipt)["fast"]>0
