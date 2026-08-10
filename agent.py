"""LangGraph ReAct-агент: agent -> tools -> agent -> ... -> formatter."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from logger import TrajectoryLogger
from models import FinalAnswer
from safety import LoopDetector, SafetyConfig, timeout_exceeded
from tools import FINANCE_TOOLS, TOOL_BY_NAME


SYSTEM_PROMPT = """Ти фінансовий ReAct-асистент для навчального проєкту.
Правила:
1. Для точних числових розрахунків завжди використовуй відповідний tool.
2. Не вигадуй числа, яких немає у запиті або результатах tool.
3. Якщо параметрів недостатньо, поясни, яких саме даних не вистачає.
4. Відповідай українською.
5. Після отримання результатів tools сформуй стислий висновок.
"""


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    started_at: float
    tool_history: list[str]
    stop_reason: str | None
    final_response: dict


class FinanceAgent:
    """Обгортка над LangGraph із логуванням та safety-механізмами."""

    def __init__(
        self,
        *,
        llm=None,
        safety: SafetyConfig | None = None,
        logger: TrajectoryLogger | None = None,
        provider_label: str | None = None,
    ) -> None:
        self.safety = safety or SafetyConfig()
        self.logger = logger or TrajectoryLogger()
        self.loop_detector = LoopDetector(self.safety.max_repeats)

        if llm is None:
            load_dotenv()
            if not os.getenv("GOOGLE_API_KEY"):
                raise RuntimeError(
                    "Не знайдено GOOGLE_API_KEY. Скопіюйте .env.example у .env "
                    "та вставте власний ключ Google AI Studio."
                )
            model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                timeout=min(60.0, self.safety.timeout_seconds),
                max_retries=2,
            )
            provider_label = provider_label or f"google:{model_name}"

        self.llm = llm
        self.provider_label = provider_label or getattr(
            llm, "model", llm.__class__.__name__)
        self.llm_with_tools = self.llm.bind_tools(FINANCE_TOOLS)
        # Окремий structured-output виклик після завершення ReAct-циклу.
        self.structured_llm = self.llm.with_structured_output(
            FinalAnswer.model_json_schema(),
            method="json_schema",
        )
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("agent", self._agent_node)
        graph.add_node("tools", self._tools_node)
        graph.add_node("formatter", self._formatter_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent",
            self._router,
            {"tools": "tools", "formatter": "formatter"},
        )
        graph.add_conditional_edges(
            "tools",
            self._after_tools_router,
            {"agent": "agent", "formatter": "formatter"},
        )
        graph.add_edge("formatter", END)
        return graph.compile()

    def _limits_reason(self, state: AgentState) -> str | None:
        if state.get("stop_reason"):
            return state["stop_reason"]
        if state.get("step_count", 0) >= self.safety.max_steps:
            return "max_steps"
        if timeout_exceeded(state["started_at"], self.safety.timeout_seconds):
            return "timeout"
        return None

    async def _agent_node(self, state: AgentState) -> dict:
        node_started = time.monotonic()
        current_steps = state.get("step_count", 0)
        reason = self._limits_reason(state)

        if reason:
            response = AIMessage(
                content=f"Виконання зупинено safety-механізмом: {reason}.")
            output = {"messages": [
                response], "step_count": current_steps, "stop_reason": reason}
        else:
            response = await self.llm_with_tools.ainvoke(state["messages"])
            output = {"messages": [response], "step_count": current_steps + 1}

        tool_calls = getattr(response, "tool_calls", None) or []
        self.logger.log_step(
            step_number=self.logger.next_step_number(),
            node_name="agent",
            input_data=state["messages"][-3:],
            output_data=response.content,
            tool_calls=tool_calls,
            duration_ms=(time.monotonic() - node_started) * 1000,
        )
        return output

    async def _tools_node(self, state: AgentState) -> dict:
        node_started = time.monotonic()
        current_steps = state.get("step_count", 0)
        reason = self._limits_reason(state)
        history = list(state.get("tool_history", []))

        if reason:
            msg = AIMessage(
                content=f"Tools не виконані: safety stop = {reason}.")
            self.logger.log_step(
                step_number=self.logger.next_step_number(),
                node_name="tools",
                input_data="safety stop before tools",
                output_data=msg.content,
                tool_calls=[],
                duration_ms=(time.monotonic() - node_started) * 1000,
            )
            return {"messages": [msg], "step_count": current_steps, "stop_reason": reason}

        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        results: list[BaseMessage] = []
        stop_reason = None

        for call in calls:
            name = call.get("name", "")
            args = call.get("args", {}) or {}
            call_id = call.get("id", f"call-{uuid4().hex[:8]}")
            signature = self.loop_detector.signature(name, args)

            if self.loop_detector.is_loop(history, signature):
                stop_reason = "loop_detected"
                results.append(
                    ToolMessage(
                        content=(
                            f"Loop detected: tool '{name}' з тими самими аргументами "
                            f"повторився {self.safety.max_repeats} рази поспіль."
                        ),
                        tool_call_id=call_id,
                        name=name or "unknown",
                    )
                )
                break

            history.append(signature)
            tool_obj = TOOL_BY_NAME.get(name)
            if tool_obj is None:
                results.append(
                    ToolMessage(
                        content=f"Unknown tool: {name}",
                        tool_call_id=call_id,
                        name=name or "unknown",
                    )
                )
                continue

            try:
                # Передаємо стандартний LangChain ToolCall, щоб зберегти tool_call_id.
                tool_result = await tool_obj.ainvoke(call)
                if isinstance(tool_result, ToolMessage):
                    results.append(tool_result)
                else:
                    results.append(
                        ToolMessage(content=str(tool_result),
                                    tool_call_id=call_id, name=name)
                    )
            except (ValidationError, ValueError) as exc:
                # Validation error не валить граф: LLM отримує зрозумілий результат tool.
                results.append(
                    ToolMessage(
                        content=f"Pydantic validation error: {exc}",
                        tool_call_id=call_id,
                        name=name,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - важливо не зламати ReAct-цикл
                results.append(
                    ToolMessage(
                        content=f"Tool execution error: {type(exc).__name__}: {exc}",
                        tool_call_id=call_id,
                        name=name,
                    )
                )

        self.logger.log_step(
            step_number=self.logger.next_step_number(),
            node_name="tools",
            input_data=calls,
            output_data=[m.content for m in results],
            tool_calls=calls,
            duration_ms=(time.monotonic() - node_started) * 1000,
        )
        return {
            "messages": results,
            "step_count": current_steps,
            "tool_history": history,
            "stop_reason": stop_reason,
        }

    def _router(self, state: AgentState) -> Literal["tools", "formatter"]:
        """Conditional edge: tool_calls -> tools, інакше -> formatter."""
        if state.get("stop_reason"):
            return "formatter"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return "formatter"

    def _after_tools_router(self, state: AgentState) -> Literal["agent", "formatter"]:
        """У нормі tools -> agent; при safety-stop завершуємо без нового LLM-виклику."""
        return "formatter" if state.get("stop_reason") else "agent"

    async def _formatter_node(self, state: AgentState) -> dict:
        node_started = time.monotonic()
        current_steps = state.get("step_count", 0)
        reason = state.get("stop_reason")

        if reason in {"max_steps", "timeout", "loop_detected"}:
            final = FinalAnswer(
                answer="Агент зупинив виконання через захисний механізм.",
                confidence=0.4,
                sources=[],
                calculations=[],
                warnings=[f"stop_reason={reason}"],
            )
        else:
            formatter_prompt = SystemMessage(
                content=(
                    "Перетвори результат діалогу та tool results у структуровану FinalAnswer. "
                    "sources мають містити назви реально використаних tools. Не вигадуй числа."
                )
            )
            trajectory_parts = []


            for msg in state["messages"]:
                if isinstance(msg, HumanMessage):
                    trajectory_parts.append(f"USER:\n{msg.content}")

                elif isinstance(msg, ToolMessage):
                    tool_name = getattr(msg, "name", None) or "unknown"
                    trajectory_parts.append(
                        f"TOOL {tool_name}:\n{msg.content}"
                    )

                elif isinstance(msg, AIMessage):
                    if getattr(msg, "tool_calls", None):
                        trajectory_parts.append(
                            f"ASSISTANT TOOL CALLS:\n{msg.tool_calls}"
                        )
                    if msg.content:
                        trajectory_parts.append(
                            f"ASSISTANT:\n{msg.content}"
                        )

            formatter_input = HumanMessage(
                content=(
                    "Нижче наведена завершена траєкторія роботи ReAct-агента. "
                    "Сформуй з неї FinalAnswer. Використовуй тільки наведені "
                    "результати tools і не вигадуй нових чисел.\n\n"
                    + "\n\n".join(trajectory_parts)
                )
            )

            raw = await self.structured_llm.ainvoke(
                [formatter_prompt, formatter_input]
            )

            final = FinalAnswer.model_validate(raw)

        self.logger.log_step(
            step_number=self.logger.next_step_number(),
            node_name="formatter",
            input_data=state["messages"][-6:],
            output_data=final.model_dump(),
            tool_calls=[],
            duration_ms=(time.monotonic() - node_started) * 1000,
        )
        return {"step_count": current_steps, "final_response": final.model_dump()}

    async def run_async(
        self,
        query: str,
        *,
        run_id: str | None = None,
        trajectory_path: str | Path | None = None,
    ) -> dict:
        run_id = run_id or f"run-{uuid4().hex[:8]}"
        started_at = time.monotonic()
        self.logger.start_run(run_id, query, self.provider_label)
        initial_state: AgentState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=query),
            ],
            "step_count": 0,
            "started_at": started_at,
            "tool_history": [],
            "stop_reason": None,
        }

        try:
            result = await asyncio.wait_for(
                self.app.ainvoke(
                    initial_state,
                    config={"recursion_limit": max(20, self.safety.max_steps + 5)},
                ),
                timeout=self.safety.timeout_seconds,
            )
            stop_reason = result.get("stop_reason")
            final = FinalAnswer.model_validate(result["final_response"])
        except asyncio.TimeoutError:
            stop_reason = "timeout"
            final = FinalAnswer(
                answer="Загальний timeout виконання перевищено.",
                confidence=0.2,
                warnings=["stop_reason=timeout"],
            )
            self.logger.log_step(
                step_number=self.logger.next_step_number(),
                node_name="timeout_guard",
                input_data=query,
                output_data=final.model_dump(),
                tool_calls=[],
                duration_ms=(time.monotonic() - started_at) * 1000,
            )
            result = {"step_count": 0, "messages": [], "tool_history": []}
        except Exception as exc:
            stop_reason = f"error:{type(exc).__name__}"
            final = FinalAnswer(
                answer=f"Помилка виконання агента: {type(exc).__name__}: {exc}",
                confidence=0.0,
                warnings=[stop_reason],
            )
            result = {"step_count": 0, "messages": [], "tool_history": []}

        elapsed_ms = int((time.monotonic() - started_at) * 1000)
        self.logger.finish_run(total_time_ms=elapsed_ms, stop_reason=stop_reason)
        if trajectory_path:
            self.logger.save(trajectory_path)

        return {
            "run_id": run_id,
            "final": final.model_dump(),
            "steps": result.get("step_count", 0),
            "tool_history": result.get("tool_history", []),
            "elapsed_ms": elapsed_ms,
            "stop_reason": stop_reason,
            "messages": result.get("messages", []),
        }

    def run(self, query: str, **kwargs) -> dict:
        """Синхронний wrapper для звичайних Python-скриптів.

        У Jupyter/Colab краще викликати: await agent.run_async(...)
        """
        return asyncio.run(self.run_async(query, **kwargs))
