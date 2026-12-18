import json
import subprocess

from bundle import resolve
from test_mtp_lossless import DEFAULT_WORKER, converter_cmd, make_sidecar, make_synthetic_model


def test_real_worker_greedy_token_grammar_with_and_without_mtp(tmp_path):
    source = tmp_path / "tiny.gguf"
    make_synthetic_model(source, seed=7128, ascii_output_bias=True)
    options = [
        [3 + ord(c) for c in text]
        for text in ("ababbbaaaabbbb", "bbaaaabbaaabbb", "baaaaaabaaaabb")
    ]
    arms = []
    for count in (0, 3):
        sidecar = tmp_path / f"weights-{count}.gguf"
        bundle = tmp_path / f"tiny-{count}.photon"
        make_sidecar(source, sidecar, mtp_steps=count)
        converter_cmd("convert", source, bundle, "--sidecar", sidecar, "--retrieval-tokens", "0")
        prepared = resolve(bundle, tmp_path / "cache")
        base = dict(prompt="Inventory package 82 confirmed. Choose a permitted literal: " * 2,
                    budget=18, stream=False, temperature=0.0, top_p=1.0, seed=42)
        constrained = {**base, "grammar_token_sequences": options}
        cases = [base, constrained]
        if count == 0:
            invalid = [[], [options[0][:2], options[0]], [[1024]], [[2]]]
            cases.extend({**constrained, "grammar_token_sequences": x} for x in invalid)
            cases.extend([{**constrained, "budget": 1}, {**constrained, "temperature": 0.5},
                          {**constrained, "stream": True}])
        run = subprocess.run(
            [str(DEFAULT_WORKER), "serve-internal", "512", "1", "cpu"],
            input="\n".join(json.dumps(r) for r in [prepared, *cases]) + "\n",
            capture_output=True, text=True, check=True, timeout=15,
        )
        ready, ordinary, grammar, *rejected = map(json.loads, run.stdout.splitlines())
        assert ready["ready"] and ready["token_grammar"] and "grammar_terminated" not in ordinary
        assert grammar["grammar_terminated"] and grammar["tokens"] in options
        assert grammar["gasd_forced_tokens"] > 0
        if count:
            assert grammar["mtp_verify_batches"] > 0 and grammar["mtp_accepted"] > 0
        assert len(rejected) == len(cases) - 2
        assert all("error" in reply and "tokens" not in reply for reply in rejected)
        arms.append((ordinary["tokens"], grammar["tokens"]))
    assert arms[0] == arms[1]
