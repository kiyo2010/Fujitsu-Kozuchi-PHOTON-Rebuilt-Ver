"""CLI capability and explicit opt-in checks for archived-record hybrid recall."""
import json
import sys

import pytest

from photon import chat


@pytest.mark.parametrize(("ready", "enabled"), [(False, False), (True, True), (False, True)])
def test_optional_record_lookup_request_and_receipt(tmp_path, capsys, ready, enabled):
    worker = tmp_path / "worker"
    requests = tmp_path / "requests.json"
    audit = dict(budget_fallback=False, rank_calls=1, scored_records=8)
    worker.write_text(
        f"#!{sys.executable}\n"
        "import json,sys\n"
        "json.loads(sys.stdin.readline())\n"
        f"print({json.dumps(dict(ready=True, hybrid_recall=ready))!r}, flush=True)\n"
        "line=sys.stdin.readline()\n"
        "if line:\n"
        "    request=json.loads(line)\n"
        f"    open({str(requests)!r},'w').write(line)\n"
        f"    print(json.dumps({dict(tokens=[2], text='done', hybrid_recall=audit)!r}),flush=True)\n"
    )
    worker.chmod(0o700)
    opts = (worker, {}, 32, "cpu", 1, 2, "Which label?", lambda h: h[-1]["content"], [])
    if enabled and not ready:
        with pytest.raises(RuntimeError, match="compatible worker"):
            chat(*opts, hybrid_recall=enabled)
        assert not requests.exists()
    else:
        chat(*opts, hybrid_recall=enabled)
        request = json.loads(requests.read_text())
        assert ("hybrid_recall" in request) is enabled
        stderr = capsys.readouterr().err
        assert ("HYBRID_RECALL " in stderr) is enabled
        if enabled:
            assert json.loads(stderr.split("HYBRID_RECALL ",1)[1]) == audit
