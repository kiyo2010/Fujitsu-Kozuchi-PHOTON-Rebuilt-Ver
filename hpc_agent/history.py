"""Persistent trial history for the researcher agent (PHOTON-ready long log)."""
from __future__ import annotations

import json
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
        self.records.append(record)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def best(self, metric: str = "residual", minimize: bool = True) -> TrialRecord | None:
        scored = [r for r in self.records if metric in r.metrics and r.ok]
        if not scored:
            return None
        return (min if minimize else max)(scored, key=lambda r: r.metrics[metric])

    def summary(self, max_chars: int = 4000) -> str:
        """Compact textual memory suitable for PHOTON soft-prompt / LLM context."""
        lines = [f"trials={len(self.records)} path={self.path}"]
        best = self.best()
        if best:
            lines.append(
                f"best residual={best.metrics.get('residual')} "
                f"params={best.parameters} step={best.step}"
            )
        for record in self.records[-12:]:
            lines.append(
                f"[{record.step}] ok={record.ok} params={record.parameters} "
                f"metrics={record.metrics} :: {record.hypothesis}"
            )
        text = "\n".join(lines)
        if len(text) > max_chars:
            return text[: max_chars - 20] + "\n...[truncated]..."
        return text
