"""JSON-логування повної траєкторії виконання."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _short(value: Any, limit: int = 1000) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text[:limit]


class TrajectoryLogger:
    """Збирає всі кроки одного або кількох запусків агента."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None

    def start_run(self, run_id: str, query: str, provider: str) -> None:
        self._current = {
            "run_id": run_id,
            "query": query,
            "provider": provider,
            "trajectory": [],
        }

    def next_step_number(self) -> int:
        """Наступний порядковий номер вузла у поточній траєкторії."""
        if self._current is None:
            raise RuntimeError("Спочатку викличте start_run()")
        return len(self._current["trajectory"]) + 1

    def log_step(
        self,
        *,
        step_number: int,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: list[dict] | None,
        duration_ms: int,
    ) -> None:
        if self._current is None:
            raise RuntimeError("Спочатку викличте start_run()")
        self._current["trajectory"].append(
            {
                "step_number": step_number,
                "node_name": node_name,
                "input": _short(input_data),
                "output": _short(output_data),
                "tool_calls": tool_calls or [],
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "duration_ms": int(duration_ms),
            }
        )

    def finish_run(self, *, total_time_ms: int, stop_reason: str | None) -> None:
        if self._current is None:
            return
        self._current["total_steps"] = len(self._current["trajectory"])
        self._current["total_time_ms"] = int(total_time_ms)
        self._current["stop_reason"] = stop_reason
        self.runs.append(self._current)
        self._current = None

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        payload = {
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "run_count": len(self.runs),
            "runs": self.runs,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
