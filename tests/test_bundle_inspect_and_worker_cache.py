import json
from pathlib import Path
import subprocess
import sys

import pytest
import bundle
import photon_build_cache as worker_cache
from converter import PORTABLE, digest


def test_worker_cache_dependency_parser_escaped_path(tmp_path, monkeypatch):
    paths = [tmp_path / "with spaces /header.h",tmp_path/"more.h"]
    for p in paths:
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x")
    esc = lambda p: str(p).replace(" ", "\\ ")
    data = f"photon-dependencies: {esc(paths[0])} \\\n {esc(paths[1])}\n"
    monkeypatch.setattr(worker_cache, "_tool_output", lambda _: data)
    assert worker_cache._dependency_paths("g++", []) == paths
    paths[1].unlink()
    with pytest.raises(ValueError,match="could not resolve"):
        worker_cache._dependency_paths("g++", [])


def test_worker_cache_failure_preserves_good_binary(tmp_path, monkeypatch):
    binary=tmp_path/"worker"
    binary.write_bytes(b"sentinel")
    monkeypatch.setattr(worker_cache,"_fingerprint",lambda *_:"fixture-key")
    def fail(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"incomplete")
        raise subprocess.CalledProcessError(7,cmd)
    monkeypatch.setattr(worker_cache.subprocess,"run",fail)
    with pytest.raises(subprocess.CalledProcessError):
        worker_cache.build_cached(["compile","-o",str(binary)],[],tmp_path,binary)
    assert binary.read_bytes()==b"sentinel"
    assert not binary.with_name("worker.build-stamp.json").exists()


def test_public_inspect_verifies_payload_only_when_requested(tmp_path):
    base, hierarchy = [tmp_path/name for name in bundle.PARTS]
    base.write_bytes(b"base"*10039); hierarchy.write_bytes(b"hi"*321)
    out=bundle.pack({"format":PORTABLE,"source":{"path":str(base),"bytes":base.stat().st_size},
       "hierarchy":{"weights":str(hierarchy),"source_sha256":digest(base),"weights_sha256":digest(hierarchy)}},
       tmp_path/"fixture.photon")
    cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/"converter.py"),"inspect",str(out)]
    def invoke(extras, *, want):
        p=subprocess.run([*cmd,*extras],cwd=tmp_path,text=True,capture_output=True,check=False,timeout=8)
        assert p.returncode==want
        return p
    quick=json.loads(invoke([],want=0).stdout)
    strict=json.loads(invoke(["--verify-payloads"],want=0).stdout)
    assert strict == {**quick,"payloads_verified":True} and quick["payloads_verified"] is False
    assert len(quick["entries"])==2
    with out.open("r+b") as f:
        f.seek(-1,2)
        f.write(b"x")
    assert json.loads(invoke([],want=0).stdout)==quick
    assert "fingerprint mismatch" in invoke(["--verify-payloads"],want=1).stderr
    assert set(p.name for p in tmp_path.iterdir())=={*bundle.PARTS,"fixture.photon"}
