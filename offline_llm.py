"""Детермінований LLM-замінник лише для локального self-check без API-ключа.

Він НЕ замінює Gemini у фінальній здачі. Його мета — перевірити граф,
маршрутизацію, tools, JSON-логування та safety-механізми офлайн.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


class _OfflineStructuredModel:
    async def ainvoke(self, messages):
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        sources = []
        calculations = []
        snippets = []
        for msg in tool_messages:
            sources.append(msg.name or "tool")
            snippets.append(str(msg.content))
            try:
                data = json.loads(str(msg.content))
                for key, value in data.items():
                    if isinstance(value, (int, float)) and key not in {"annual_rate_percent", "years", "months"}:
                        calculations.append(f"{key}={value}")
            except Exception:
                pass

        if snippets:
            answer = "Розрахунки виконано на основі результатів фінансових tools. " + " | ".join(snippets)
        else:
            last_text = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    last_text = str(msg.content)
                    break
            answer = last_text or "Відповідь сформована без виклику tool."

        return {
            "answer": answer[:1800],
            "confidence": 0.99,
            "sources": sorted(set(sources)),
            "calculations": calculations[:12],
            "warnings": ["OFFLINE DEMO: перед здачею перегенеруйте результати з Gemini API."],
        }


class OfflineFinanceLLM:
    """Простий rule-based planner з інтерфейсом, сумісним з FinanceAgent."""

    model = "offline-deterministic"

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def with_structured_output(self, *args, **kwargs):
        return _OfflineStructuredModel()

    @staticmethod
    def _call(name: str, args: dict) -> dict:
        return {
            "name": name,
            "args": args,
            "id": f"offline-{uuid4().hex[:10]}",
            "type": "tool_call",
        }

    async def ainvoke(self, messages):
        query = next((m.content for m in messages if isinstance(m, HumanMessage)), "")
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        q = str(query).lower().replace(",", ".")

        # Після виконання tools повертаємо фінальну природномовну відповідь.
        if tool_messages:
            return AIMessage(content="Я використав результати tools і можу сформувати фінальну відповідь.")

        calls = []
        if "10000" in q and ("12%" in q or "12 %" in q) and "5" in q:
            calls.append(self._call("calculate_compound_interest", {
                "principal": 10000,
                "annual_rate": 12,
                "years": 5,
                "compounds_per_year": 12,
            }))
        elif "500000" in q and ("18%" in q or "18 %" in q):
            calls.append(self._call("calculate_loan_payment", {
                "principal": 500000,
                "annual_rate": 18,
                "years": 5,
                "payments_per_year": 12,
            }))
        elif "300000" in q and "100000" in q:
            calls.append(self._call("calculate_savings_goal", {
                "target_amount": 300000,
                "current_amount": 100000,
                "annual_rate": 8,
                "years": 3,
            }))
            calls.append(self._call("analyze_monthly_budget", {
                "monthly_income": 60000,
                "fixed_expenses": 35000,
                "desired_savings_rate": 20,
            }))
        elif "авто" in q and "400000" in q:
            calls.extend([
                self._call("calculate_loan_payment", {
                    "principal": 400000,
                    "annual_rate": 16,
                    "years": 4,
                    "payments_per_year": 12,
                }),
                self._call("analyze_monthly_budget", {
                    "monthly_income": 70000,
                    "fixed_expenses": 38000,
                    "desired_savings_rate": 20,
                }),
                self._call("calculate_savings_goal", {
                    "target_amount": 200000,
                    "current_amount": 50000,
                    "annual_rate": 7,
                    "years": 2,
                }),
            ])
        else:
            return AIMessage(content="Цей запит не потребує фінансового tool або не містить достатньо числових даних.")

        return AIMessage(content="", tool_calls=calls)
