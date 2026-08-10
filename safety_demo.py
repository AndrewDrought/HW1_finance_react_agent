"""Окрема демонстрація трьох safety-механізмів без витрат API."""

from __future__ import annotations

import time

from safety import LoopDetector, SafetyConfig, timeout_exceeded


def demo_max_steps() -> dict:
    cfg = SafetyConfig(max_steps=4, timeout_seconds=10, max_repeats=3)
    step = 0
    events = []
    while True:
        if step >= cfg.max_steps:
            return {"mechanism": "max_steps", "triggered": True, "steps": step, "events": events}
        step += 1
        events.append(f"step-{step}")


def demo_timeout() -> dict:
    cfg = SafetyConfig(max_steps=10, timeout_seconds=0.02, max_repeats=3)
    started = time.monotonic()
    time.sleep(0.03)
    return {
        "mechanism": "timeout",
        "triggered": timeout_exceeded(started, cfg.timeout_seconds),
        "elapsed_ms": int((time.monotonic() - started) * 1000),
    }


def demo_loop() -> dict:
    detector = LoopDetector(max_repeats=3)
    history = []
    sig = detector.signature("calculate_loan_payment", {"principal": 1000, "annual_rate": 10, "years": 1})
    triggered = False
    for _ in range(3):
        triggered = detector.is_loop(history, sig)
        history.append(sig)
    return {"mechanism": "loop_detection", "triggered": triggered, "repeats": 3}


if __name__ == "__main__":
    print(demo_max_steps())
    print(demo_timeout())
    print(demo_loop())
