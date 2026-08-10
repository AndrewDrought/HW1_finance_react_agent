"""Запуск 5 тест-кейсів та збереження test_results.json + trajectory.json."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time

from agent import FinanceAgent
from logger import TrajectoryLogger
from offline_llm import OfflineFinanceLLM
from safety import SafetyConfig


TEST_CASES = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": "Скільки буде 10000 грн через 5 років під 12% річних зі щомісячною капіталізацією?",
        "expected": "Виклик calculate_compound_interest і майбутня вартість приблизно 18167 грн.",
    },
    {
        "id": "TC-002",
        "complexity": "simple",
        "query": "Який буде щомісячний платіж за кредитом 500000 грн під 18% на 5 років?",
        "expected": "Виклик calculate_loan_payment, щомісячний ануїтетний платіж та переплата.",
    },
    {
        "id": "TC-003",
        "complexity": "medium",
        "query": (
            "У мене вже є 100000 грн, хочу 300000 грн через 3 роки при 8% річних. "
            "Також дохід 60000 грн/міс, обов'язкові витрати 35000. "
            "Порахуй потрібний внесок і чи вписується він у бюджет."
        ),
        "expected": "Виклики calculate_savings_goal та analyze_monthly_budget, потім спільний висновок.",
    },
    {
        "id": "TC-004",
        "complexity": "complex",
        "query": (
            "Хочу взяти авто: кредит 400000 грн під 16% на 4 роки. Мій дохід 70000 грн, "
            "фіксовані витрати 38000 грн. Паралельно хочу накопичити 200000 грн за 2 роки, "
            "вже маю 50000 грн, очікую 7% річних. Оціни кредит, бюджет і ціль накопичення."
        ),
        "expected": "Три tools: кредит, бюджет, ціль накопичення; інтегрований висновок.",
    },
    {
        "id": "TC-005",
        "complexity": "no_tool",
        "query": "Коротко поясни різницю між простим і складним відсотком без розрахунків.",
        "expected": "Пояснення без tool call, оскільки точний числовий розрахунок не потрібен.",
    },
]


def update_readme_table(results: list[dict]) -> None:
    """Автоматично оновити таблицю фактичних результатів у README.md."""
    readme_path = Path("README.md")
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    start = "<!-- TEST_RESULTS_START -->"
    end = "<!-- TEST_RESULTS_END -->"
    if start not in text or end not in text:
        return

    rows = [
        "| Test ID | Складність | Кроків | Tool calls | Час, мс | Статус | Режим |",
        "|---|---|---:|---|---:|---|---|",
    ]
    for item in results:
        tools = ", ".join(call["name"] for call in item["tool_calls"]) or "—"
        icon = "✅" if item["status"] == "success" else "❌"
        rows.append(
            f"| {item['test_id']} | {item['complexity']} | {item['steps']} | "
            f"{tools} | {item['elapsed_ms']} | {icon} {item['status']} | {item['mode']} |"
        )

    block = start + "\n" + "\n".join(rows) + "\n" + end
    before = text.split(start, 1)[0]
    after = text.split(end, 1)[1]
    readme_path.write_text(before + block + after, encoding="utf-8")


def extract_tool_calls(messages) -> list[dict]:
    calls = []
    for msg in messages or []:
        for call in getattr(msg, "tool_calls", None) or []:
            calls.append({"name": call.get("name"), "args": call.get("args", {})})
    return calls


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["live", "offline"],
        default="live",
        help="live = Gemini API; offline = детермінований self-check без ключа",
    )
    args = parser.parse_args()

    logger = TrajectoryLogger()
    safety = SafetyConfig(max_steps=12, timeout_seconds=90, max_repeats=3)
    if args.mode == "offline":
        agent = FinanceAgent(
            llm=OfflineFinanceLLM(),
            safety=safety,
            logger=logger,
            provider_label="offline-deterministic",
        )
    else:
        agent = FinanceAgent(safety=safety, logger=logger)

    results = []

    for index, tc in enumerate(TEST_CASES):
        if args.mode == "live" and index > 0:
            print("Пауза 65 секунд через Gemini Free Tier rate limit...")
            await asyncio.sleep(65)

        run = await agent.run_async(tc["query"], run_id=tc["id"])

        print(f"Running {tc['id']}: {tc['query'][:50]}...")
        run = await agent.run_async(tc["query"], run_id=tc["id"])
        calls = extract_tool_calls(run["messages"])
        status = "success" if run["final"]["confidence"] > 0 and not str(run["stop_reason"] or "").startswith("error") else "error"
        results.append(
            {
                "test_id": tc["id"],
                "query": tc["query"],
                "expected": tc["expected"],
                "actual": run["final"],
                "status": status,
                "steps": run["steps"],
                "tool_calls": calls,
                "elapsed_ms": run["elapsed_ms"],
                "complexity": tc["complexity"],
                "max_steps_reached": run["stop_reason"] == "max_steps",
                "timeout_reached": run["stop_reason"] == "timeout",
                "loop_detected": run["stop_reason"] == "loop_detected",
                "mode": args.mode,
            }
        )

    Path("test_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.save("trajectory.json")
    update_readme_table(results)

    print(f"Готово: {len(results)} тестів")
    for item in results:
        names = [call["name"] for call in item["tool_calls"]]
        print(
            f"{item['test_id']}: {item['status']} | steps={item['steps']} | "
            f"tools={names} | {item['elapsed_ms']} ms"
        )


if __name__ == "__main__":
    asyncio.run(main())
