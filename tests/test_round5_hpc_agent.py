from __future__ import annotations

from dataclasses import replace

import pytest
from hpc_agent.config import GuardrailConfig, HPCConfig
from hpc_agent.golden import GoldenBracket
from hpc_agent.history import TrialHistory, TrialRecord
from hpc_agent.researcher import run_agent
from hpc_agent.sims.toy_ode import run_toy_ode


def test_history_streaming_does_not_cache_mutable_records(tmp_path):
    path = tmp_path / "history.jsonl"
    history = TrialHistory(path)
    first = TrialRecord(1, "first", {}, {"residual": 1.0}, "1", True)
    second = TrialRecord(2, "second", {}, {"residual": 1.0}, "2", True)
    rejected = TrialRecord(3, "failed", {}, {"residual": 0.0}, "3", False)
    for row in (first, second, rejected):
        history.append(row)
    assert history.best() is first
    first.metrics["residual"] = 3.0
    assert history.best() is second
    assert history.best(minimize=False) is first
    assert history.best("missing") is None
    assert TrialHistory(path).best().step == 1
    history.path = tmp_path / "missing" / "history.jsonl"
    with pytest.raises(FileNotFoundError):
        history.append(first)
    assert len(history.records) == 3


def test_golden_section_retains_point_and_rejects_invalid_results():
    bracket = GoldenBracket(0, 4)
    k = bracket.next_k()
    assert not bracket.record(k, float("nan"))
    assert not bracket.record(0, 1.0)
    assert bracket.next_k() == k
    points = []
    for _ in range(20):
        k = bracket.next_k()
        points.append(k)
        assert bracket.record(k, (k - 1.3) ** 2)
    assert len(set(points)) == len(points)
    assert bracket.low < 1.3 < bracket.high
    assert bracket.high - bracket.low < 0.001


def test_mock_golden_scope_and_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    guard = GuardrailConfig(max_concurrent_jobs=1, max_jobs=20)
    cfg = HPCConfig(history_path=str(tmp_path / "split.jsonl"), tuner_mode="golden_section",
                    guardrails=guard, mock_noise="splitmix64", seed=13, use_cache=True)
    first = run_agent(replace(cfg, max_agent_steps=3))
    second = run_agent(replace(cfg, max_agent_steps=5))
    fresh = run_agent(replace(cfg, max_agent_steps=8, history_path=str(tmp_path / "fresh.jsonl")))
    for key in ("parameters", "metrics"):
        assert [r[key] for r in first["results"] + second["results"]] == [r[key] for r in fresh["results"]]
    assert [r["step"] for r in second["results"]] == [4, 5, 6, 7, 8]
    for changed in (dict(seed=14), dict(mock_noise="legacy"), dict(tuner_mode="legacy"), dict(param_high=7)):
        with pytest.raises(ValueError, match="separate history"):
            run_agent(replace(cfg, **changed))
    with pytest.raises(ValueError, match="sequential mock"):
        run_agent(replace(cfg, guardrails=replace(guard, max_concurrent_jobs=2)))


def test_optional_mock_rng_is_deterministic_and_separate():
    params = {"k": 1.42}
    mode = {"noise_kind": "splitmix64"}
    assert run_toy_ode(params, 123, **mode) == run_toy_ode(params, 123, **mode)
    assert run_toy_ode(params, 123, **mode) != run_toy_ode(params, 124, **mode)
    assert run_toy_ode(params, 123, **mode) != run_toy_ode(params, 123)
