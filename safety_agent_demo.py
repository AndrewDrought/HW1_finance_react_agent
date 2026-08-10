"""Інтегрована демонстрація safety-механізмів саме всередині LangGraph-агента.

Не потребує Gemini API. Після встановлення requirements запускається:
    python safety_agent_demo.py
Результат зберігається у safety_results.json.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage

from agent import FinanceAgent
from offline_llm import OfflineFinanceLLM
from safety import SafetyConfig


class LoopingLLM(OfflineFinanceLLM):
    """Завжди повторює один і той самий tool call для демонстрації loop detection."""

    async def ainvoke(self, messages):
        return AIMessage(
            content="",
            tool_calls=[self._call(
                "calculate_compound_interest",
                {"principal": 10000, "annual_rate": 10, "years": 2, "compounds_per_year": 12},
            )],
        )


class EndlessAlternatingLLM(OfflineFinanceLLM):
    """Нескінченно чергує два валідні tool calls, щоб спрацював max_steps."""

    def __init__(self):
        self.counter = 0

    async def ainvoke(self, messages):
        self.counter += 1
        if self.counter % 2:
            call = self._call(
                "calculate_compound_interest",
                {"principal": 10000, "annual_rate": 10, "years": 2, "compounds_per_year": 12},
            )
        else:
            call = self._call(
                "analyze_monthly_budget",
                {"monthly_income": 50000, "fixed_expenses": 30000, "desired_savings_rate": 20},
            )
        return AIMessage(content="", tool_calls=[call])


class SlowLLM(OfflineFinanceLLM):
    """Навмисно повільний LLM для демонстрації загального asyncio timeout."""

    async def ainvoke(self, messages):
        await asyncio.sleep(0.2)
        return AIMessage(content="Готово")


async def run_demo() -> list[dict]:
    cases = [
        (
            "loop_detection",
            LoopingLLM(),
            SafetyConfig(max_steps=20, timeout_seconds=5, max_repeats=3),
            "loop_detected",
        ),
        (
            "max_steps",
            EndlessAlternatingLLM(),
            SafetyConfig(max_steps=4, timeout_seconds=5, max_repeats=3),
            "max_steps",
        ),
        (
            "timeout",
            SlowLLM(),
            SafetyConfig(max_steps=10, timeout_seconds=0.05, max_repeats=3),
            "timeout",
        ),
    ]

    results = []
    for name, llm, config, expected_reason in cases:
        agent = FinanceAgent(
            llm=llm,
            safety=config,
            provider_label=f"offline-safety-{name}",
        )
        run = await agent.run_async(f"Safety demo: {name}", run_id=f"SAFETY-{uuid4().hex[:6]}")
        results.append(
            {
                "mechanism": name,
                "expected_stop_reason": expected_reason,
                "actual_stop_reason": run["stop_reason"],
                "triggered": run["stop_reason"] == expected_reason,
                "steps": run["steps"],
                "elapsed_ms": run["elapsed_ms"],
                "final": run["final"],
            }
        )
    return results


if __name__ == "__main__":
    payload = asyncio.run(run_demo())
    Path("safety_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
