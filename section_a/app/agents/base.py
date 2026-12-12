"""Shared pieces for all agents: the case context and the LLM tool-use loop.

The LLM decides which tools to call, in which order and with which identifiers. Agents
keep an evidence record from tool results, and stop as soon as their deliverable is
complete (no extra "summary" LLM call). Numeric arguments that already exist in the shared
notes (quantities, prices, flags) are *grounded*: copied from the notes instead of trusting
the model to re-type them. Every grounding change is written to the trace.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from app.config import Config
from app.llm import LLM, Budget, BudgetExceeded, LLMError, LLMReply
from app.mcp_hub import MCPHub, ToolOutcome
from app.notes import CaseNotes
from app.trace import Timer, Tracer


@dataclass
class CaseContext:
    case_id: str
    cfg: Config
    llm: LLM
    hub: MCPHub
    tracer: Tracer
    notes: CaseNotes
    budget: Budget

    async def llm_call(self, agent: str, purpose: str, messages: list[dict], tools: list[dict] | None = None,
                       max_tokens: int = 1500) -> LLMReply:
        """Every LLM call is a `plan` event in the trace (the agent deciding what to do next)."""
        with Timer() as t:
            try:
                reply = await self.llm.chat(self.budget, messages, tools=tools, max_tokens=max_tokens)
            except (BudgetExceeded, LLMError) as e:
                self.tracer.log(agent, "error", args={"purpose": purpose, "llm_calls_used": self.budget.used},
                                status="error", error=str(e)[:300])
                raise
        self.tracer.log(agent, "plan", args={"purpose": purpose, "llm_call": self.budget.used},
                        latency_ms=t.ms, tool_calls=[c.name for c in reply.tool_calls],
                        content_preview=(reply.content or "")[:200])
        return reply


class AgentAbstain(Exception):
    """Raised inside an agent when the answer is not available; carries the reason."""


class BaseAgent:
    name = "agent"
    server = ""

    def __init__(self, ctx: CaseContext):
        self.ctx = ctx
        self.tools = ctx.hub.specs_for(self.server)
        self.allowed = {t["function"]["name"] for t in self.tools}
        self.tool_log: list[dict] = []      # (tool, args, outcome) in call order

    # --- hooks for subclasses -------------------------------------------------
    def is_complete(self) -> bool:
        raise NotImplementedError

    def missing(self) -> str:
        return "required information"

    def ground_args(self, tool: str, args: dict) -> tuple[dict, str | None]:
        """Return (args to send, error). An error is reported back to the LLM instead of calling."""
        return args, None

    def observe(self, tool: str, args: dict, out: ToolOutcome) -> None:
        pass

    # --- the loop -------------------------------------------------------------
    async def tool_loop(self, messages: list[dict], max_calls: int, purpose: str,
                        stop_early: Callable[[], bool] | None = None) -> LLMReply | None:
        """Run LLM -> tools rounds until complete, the model stops, or this agent's call cap is hit.
        Returns the last reply that had no tool calls (may hold a done/need_clarification JSON)."""
        nudges = 0
        last_text_reply = None
        calls = 0
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] += (f"\n\n(You have at most {min(max_calls, self.ctx.budget.remaining)} replies for this step: "
                                        "request every tool you need in as few replies as possible, several calls per reply.)")
        while calls < max_calls and not self.is_complete() and not (stop_early and stop_early()):
            if self.ctx.budget.remaining <= 0:
                break
            reply = await self.ctx.llm_call(self.name, purpose, messages, tools=self.tools)
            calls += 1
            if not reply.tool_calls:
                last_text_reply = reply
                done = (reply.data or {}).get("status") in ("need_clarification", "not_found")
                if done or nudges >= 2 or self.is_complete():
                    break
                nudges += 1
                messages.append({"role": "assistant", "content": reply.content or ""})
                messages.append({"role": "user", "content": f"Not finished yet. Still missing: {self.missing()}. "
                                                            "Call the tools needed (you may call several at once)."})
                continue
            messages.append({"role": "assistant", "content": reply.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                                            for c in reply.tool_calls]})
            for c in reply.tool_calls:
                if c.name not in self.allowed:
                    self.ctx.tracer.log(self.name, "tool_call", tool=c.name, args=c.args, status="rejected",
                                        error=f"{c.name} is not one of {self.name}'s tools")
                    content = {"error": f"tool {c.name} is not available here; use one of {sorted(self.allowed)}"}
                else:
                    args, err = self.ground_args(c.name, dict(c.args or {}))
                    if args != c.args and not err:
                        self.ctx.tracer.log(self.name, "tool_call", tool=c.name, args=args, status="grounded",
                                            llm_args=c.args)
                    if err:
                        self.ctx.tracer.log(self.name, "tool_call", tool=c.name, args=c.args, status="rejected",
                                            error=err)
                        content = {"error": err}
                    else:
                        out = await self.ctx.hub.call(c.name, args, self.ctx.tracer, self.name)
                        self.tool_log.append({"tool": c.name, "args": args, "ok": out.ok})
                        self.observe(c.name, args, out)
                        content = out.data if out.ok else {"error": out.error}
                messages.append({"role": "tool", "tool_call_id": c.id, "name": c.name,
                                 "content": _clip(json.dumps(content, ensure_ascii=False, default=str))})
            if not self.is_complete():   # tell the model the concrete next step (helps small models; no extra LLM call)
                messages.append({"role": "user", "content": f"Still needed: {self.missing()}. Make that call now."})
        return last_text_reply

    def tools_called(self) -> list[str]:
        return [t["tool"] for t in self.tool_log]


def _clip(s: str, n: int = 6000) -> str:
    return s if len(s) <= n else s[:n] + ' ..."[truncated]"'


def j(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
