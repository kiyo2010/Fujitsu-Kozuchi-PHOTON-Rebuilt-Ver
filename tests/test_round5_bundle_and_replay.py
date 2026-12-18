"""Unit tests for pipelined bundle.py copy/receipt and replay.py streaming row lookup."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import bundle


def test_copy_verified_with_sample_matches_sampled_fingerprint(tmp_path: Path):
    # Test both small (< COPY_CHUNK_BYTES) and multi-chunk (> COPY_CHUNK_BYTES) payloads.
    for size in (128 * 1024, 5 * 1024 * 1024 + 137):
        raw = bytes(((i * 31) & 0xFF) for i in range(4096)) * (size // 4096 + 1)
        payload = raw[:size]
        expected_sha = hashlib.sha256(payload).hexdigest()

        src_path = tmp_path / f"src_{size}.bin"
        dst_path = tmp_path / f"dst_{size}.bin"
        src_path.write_bytes(payload)

        with src_path.open("rb") as src, dst_path.open("wb") as dst:
            inline_sample = bundle.copy_verified_with_sample(src, dst, size, expected_sha)

        assert dst_path.read_bytes() == payload
        assert inline_sample == bundle.sampled_fingerprint(dst_path, size)


def test_replay_top_level_row_lookup_and_template(tmp_path: Path):
    import pytest
    replay_path = Path(__file__).resolve().parents[1] / "research/header-first-replay/replay.py"
    spec = importlib.util.spec_from_file_location("replay_mod", replay_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    # Avoid importing gguf via photon when only testing helpers
    import sys, types
    fake_photon = types.ModuleType("photon")
    fake_photon.chat_template = lambda p: None
    old_photon = sys.modules.get("photon")
    sys.modules["photon"] = fake_photon
    try:
        spec.loader.exec_module(mod)
    finally:
        if old_photon is None:
            sys.modules.pop("photon", None)
        else:
            sys.modules["photon"] = old_photon

    rows = [
        {"_id": f"row-{i}", "context": f"Doc {i} " + ("x" * 2000), "question": f"Q{i}",
         "choice_A": "A", "choice_B": "B", "choice_C": "C", "choice_D": "D"}
        for i in range(25)
    ]
    # Nested matches and string lookalikes are not rows; duplicate IDs keep first top-level match.
    rows[8]["nested"] = {"_id": "row-19", "question": "nested"}
    rows[8]["context"] = r'{"_id":"row-19","question":"string"}'
    rows[19]["context"] += " 長" * 150_000
    rows.append(dict(rows[19], question="later duplicate"))
    ds = tmp_path / "dataset.json"
    ds.write_text(json.dumps(rows), encoding="utf-8")
    found = mod.load_dataset_row(ds, "row-19")
    assert found["_id"] == "row-19"
    assert found["question"] == "Q19"

    tpl = "Question: $Q$\nA:$C_A$ B:$C_B$ C:$C_C$ D:$C_D$\nDoc: $DOC$"
    rendered = mod.render_template_content(tpl, found)
    assert rendered.startswith("Question: Q19\nA:A B:B C:C D:D\nDoc: Doc 19 ")
    with pytest.raises(KeyError, match="missing"):
        mod.load_dataset_row(ds, "missing")
    valid = ds.read_text()
    for malformed in (valid + "x", valid[:-1] + ",]", valid[:-1], "[1]"):
        ds.write_text(malformed)
        with pytest.raises(ValueError):
            mod.load_dataset_row(ds, "row-19")


def test_pipelined_copy_order_and_fail_closed():
    import pytest
    from unittest.mock import patch

    data = bytes(range(251)) * 8192
    expected = hashlib.sha256(data).hexdigest()
    with patch.object(bundle, "COPY_CHUNK_BYTES", 8192):
        out = io.BytesIO()
        result = bundle.copy_verified_with_sample(io.BytesIO(data), out, len(data), expected, pipelined=True)
        assert out.getvalue() == data
        assert result == expected

        class ShortWriter:
            def write(self, data):
                return len(data) - 1

        class BrokenWriter:
            def write(self, data):
                raise OSError("simulated write failure")

        for dest, msg in ((ShortWriter(), "short write"), (BrokenWriter(), "simulated write failure")):
            with pytest.raises(OSError, match=msg):
                bundle.copy_verified_with_sample(io.BytesIO(data), dest, len(data), expected, pipelined=True)
        with pytest.raises(ValueError, match="truncated"):
            bundle.copy_verified_with_sample(io.BytesIO(data), io.BytesIO(), len(data) + 1, expected, pipelined=True)
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            bundle.copy_verified_with_sample(io.BytesIO(data), io.BytesIO(), len(data), "0" * 64, pipelined=True)


def test_production_cold_bundle_path_and_concurrent_receipt(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from converter import PORTABLE

    # Two byte-exact fixture payloads, not inference weights.
    data = [bytes(range(251)) * 27_300, bytes(range(247, -1, -1)) * 18_025]
    source, sidecar = (tmp_path / name for name in bundle.PARTS)
    source.write_bytes(data[0])
    sidecar.write_bytes(data[1])
    hashes = [hashlib.sha256(x).hexdigest() for x in data]
    path = bundle.pack({
        "format": PORTABLE,
        "source": {"path": str(source), "bytes": len(data[0])},
        "hierarchy": {"weights": str(sidecar), "source_sha256": hashes[0], "weights_sha256": hashes[1]},
    }, tmp_path / "fixture.photon")

    def resolve(cache, pipeline):
        cfg = bundle.resolve(path, tmp_path / cache, pipeline_io=pipeline)
        paths = [Path(cfg["source"]["path"]), Path(cfg["hierarchy"]["weights"])]
        receipt = json.loads((paths[0].parent / bundle.RECEIPT_NAME).read_text())
        for part, original in zip(paths, data, strict=True):
            assert part.read_bytes() == original
            entry = receipt["entries"][part.name]
            assert entry["sampled_sha256"] == bundle.sampled_fingerprint(part, len(original))
        return cfg

    serial = resolve("serial", False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(resolve, "shared", True)
        b = pool.submit(resolve, "shared", False)
        a_cfg, b_cfg = a.result(), b.result()
    assert a_cfg == b_cfg
    assert a_cfg["hierarchy"]["weights_sha256"] == serial["hierarchy"]["weights_sha256"]
    assert bundle.resolve(path, tmp_path / "shared", verify_cache=True, pipeline_io=True) == a_cfg
    assert [p.name for p in (tmp_path / "shared").iterdir()] == [Path(a_cfg["source"]["path"]).parent.name]
