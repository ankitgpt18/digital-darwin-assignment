"""Per-case JSONL execution trace writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

TraceEvent = Literal["plan", "delegate", "tool_call", "tool_result", "final", "error"]


class CaseTracer:
    """Records step-by-step execution events for a single case and writes <case_id>.jsonl."""

    def __init__(self, case_id: str) -> None:
        self.case_id = case_id
        self.records: list[dict[str, Any]] = []
        self._step = 0

    def log(
        self,
        *,
        agent: str,
        event: TraceEvent,
        tool: str | None = None,
        args: Any = None,
        status: str = "ok",
        latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        self._step += 1
        entry = {
            "step": self._step,
            "agent": agent,
            "event": event,
            "tool": tool,
            "args": args,
            "status": status,
            "latency_ms": round(float(latency_ms), 2),
        }
        self.records.append(entry)
        return entry

    def write(self, traces_dir: Path) -> Path:
        traces_dir.mkdir(parents=True, exist_ok=True)
        out_path = traces_dir / f"{self.case_id}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return out_path
