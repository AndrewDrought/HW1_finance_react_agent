"""Safety-механізми: max_steps, timeout та loop detection."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyConfig:
    """Конфігурація захисних обмежень агента."""

    max_steps: int = 12
    timeout_seconds: float = 90.0
    max_repeats: int = 3

    def __post_init__(self) -> None:
        if self.max_steps < 2:
            raise ValueError("max_steps має бути >= 2")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds має бути > 0")
        if self.max_repeats < 2:
            raise ValueError("max_repeats має бути >= 2")


class LoopDetector:
    """Детектує однакові tool calls, що повторюються поспіль."""

    def __init__(self, max_repeats: int = 3):
        self.max_repeats = max_repeats

    @staticmethod
    def signature(tool_name: str, args: dict) -> str:
        """Побудувати стабільний hash для назви tool та його аргументів."""
        payload = json.dumps(
            {"name": tool_name, "args": args},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def is_loop(self, history: list[str], new_signature: str) -> bool:
        """True, якщо разом із новим викликом маємо N однакових викликів поспіль."""
        candidate = [*history, new_signature]
        if len(candidate) < self.max_repeats:
            return False
        last_n = candidate[-self.max_repeats :]
        return len(set(last_n)) == 1


def timeout_exceeded(started_at: float, timeout_seconds: float) -> bool:
    """Перевірка загального timeout через time.monotonic()."""
    return (time.monotonic() - started_at) >= timeout_seconds
