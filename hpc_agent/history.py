"""Persistent trial history for the researcher agent (PHOTON-ready long log)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any



@dataclass
class TrialRecord:
    step: int
    hypothesis: str
    parameters: dict[str, Any]
    metrics: dict[str, float]
    job_id: str
    ok: bool
    notes: str = ""
    extras: dict[str, Any] = field(default_factory=dict)


class TrialHistory:
    """Append-only JSONL history. `summary()` compresses for long-context agents."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[TrialRecord] = []
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    for record in line.splitlines():
                        if record.strip():
                            self.records.append(TrialRecord(**json.loads(record)))

    def append(self, record: TrialRecord) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        self.records.append(record)

    def best(self, metric: str = "residual", minimize: bool = True) -> TrialRecord | None:
        # Public records and their metrics remain mutable. Use a streaming selection
        # without the stale-result semantics of an append-only O(1) cache.
        scored = (r for r in self.records if metric in r.metrics and r.ok)
        return (min if minimize else max)(scored, key=lambda r: r.metrics[metric], default=None)

    def pareto_front(
        self,
        objectives: Sequence[str] = ("residual",),
        minimize: Sequence[bool] | None = None,
    ) -> list[TrialRecord]:
        """Return non-dominated successful records across `objectives`."""
        objs = tuple(objectives)
        if not objs:
            return []
        eligible = [
            r for r in self.records
            if r.ok and all(m in r.metrics for m in objs)
        ]
        if not eligible:
            return []
        import numpy as np
        from hpc_agent.tuner import pareto_front_indices

        mat = np.array(
            [[float(r.metrics[m]) for m in objs] for r in eligible],
            dtype=np.float64,
        )
        idxs = pareto_front_indices(mat, minimize=minimize)
        return [eligible[i] for i in idxs]

    def summary(
        self,
        max_chars: int = 4000,
        objectives: Sequence[str] | None = None,
        minimize: Sequence[bool] | None = None,
    ) -> str:
        """Compact textual memory suitable for PHOTON soft-prompt / LLM context."""
        lines = [f"trials={len(self.records)} path={self.path}"]
        best = self.best()
        if best:
            lines.append(
                f"best residual={best.metrics.get('residual')} "
                f"params={best.parameters} step={best.step}"
            )
        if objectives and len(objectives) >= 2:
            front = self.pareto_front(objectives=objectives, minimize=minimize)
            if front:
                front_desc = ", ".join(
                    f"step={r.step}({ {m: round(r.metrics[m], 4) for m in objectives} })"
                    for r in front[:6]
                )
                lines.append(f"pareto_front({len(front)}): {front_desc}")
        for record in self.records[-12:]:
            lines.append(
                f"[{record.step}] ok={record.ok} params={record.parameters} "
                f"metrics={record.metrics} :: {record.hypothesis}"
            )
        text = "\n".join(lines)
        if len(text) > max_chars:
            return text[: max_chars - 20] + "\n...[truncated]..."
        return text
