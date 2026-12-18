import pytest

torch = pytest.importorskip("torch")
from photon_adapter.train_icae import TeacherLogitCache, build_parser, main

def test_logits_cache_preserves_dtype_and_copies_only_the_crop():
    x = torch.arange(8192, dtype=torch.float32).reshape(128, 64) + 1.000077
    row = {}
    cache = TeacherLogitCache(128 * 4)
    cropped = x[11:13, :]
    expected = cropped.clone()
    assert cache.get(row, "cpu") is None
    cache.put(row, cropped)
    cropped.fill_(-1.0)
    got = cache.get(row, "cpu")
    assert got.dtype == torch.float32 and got.untyped_storage().nbytes() == 128 * 4
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    assert cache.audit() == dict(max_bytes=512, bytes=512, entries=1, hits=1, misses=1, evictions=0)

def test_logits_cache_is_bounded_and_evicts_least_recently_used():
    a, b, c = {"r": 0}, {"r": 1}, {"r": 2}
    cache = TeacherLogitCache(16)
    for row in (a, b):
        cache.put(row, torch.tensor([1.0, 2.0]))
    assert cache.get(a, "cpu") is not None
    cache.put(c, torch.tensor([3.0, 4.0]))
    assert cache.get(b, "cpu") is None
    assert cache.get(c, "cpu") is not None
    cache.put(b, torch.zeros(99))
    assert cache.get(b, "cpu") is None
    assert cache.get(a, "cpu") is not None
    assert cache.audit()["bytes"] == 16 and cache.audit()["evictions"] == 1

@pytest.mark.parametrize("size", ["-1", "257"])
def test_cache_cli_opt_in_and_cap(size,capsys):
    args = ["--train", "missing-train", "--validation", "missing-val",
            "--gguf", "missing-model", "--output", "unused"]
    assert build_parser().parse_args(args).teacher_cache_mb == 0
    with pytest.raises(SystemExit) as error:
        main([*args,"--teacher-cache-mb",size])
    assert error.value.code == 2
    assert "between 0 and 256 MiB" in capsys.readouterr().err
