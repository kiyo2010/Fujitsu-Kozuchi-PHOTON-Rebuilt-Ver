import hashlib
import os
import converter

def test_cached_hash_reads_changed_file_with_same_size_and_mtime(tmp_path):
    path = tmp_path / "small-fixture.gguf"
    path.write_bytes(b"original")
    original = converter.digest(path)
    st = path.stat()
    path.write_bytes(b"changed!")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert converter.digest(path) == hashlib.sha256(b"changed!").hexdigest() != original

def test_sidecar_cache_revalidates_and_protects_its_return_value(tmp_path, monkeypatch):
    path = tmp_path / "sidecar-fixture.gguf"
    path.write_bytes(b"1")
    calls = []
    def fake_metadata(file):
        calls.append(file)
        return None, {"training_steps": int(file.read_bytes())}
    monkeypatch.setattr(converter, "metadata", fake_metadata)
    converter._cached_metadata_info(path)["training_steps"] = 900
    assert converter._cached_metadata_info(path)["training_steps"] == 1
    assert calls == [path]
    st = path.stat()
    path.write_bytes(b"2")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert converter._cached_metadata_info(path)["training_steps"] == 2
    assert calls == [path, path]
