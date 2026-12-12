"""Starts the three MCP servers over stdio and routes tool calls, with retries and reconnects."""
from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

import anyio
from mcp import ClientSession, StdioServerParameters, stdio_client

from app.config import ROOT, Config
from app.trace import Timer, Tracer

SERVERS = ("invoice_store", "erp_db", "ap_rules")


@dataclass
class ToolOutcome:
    ok: bool
    data: Any = None
    error: str | None = None
    attempts: int = 1


class MCPHub:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.sessions: dict[str, ClientSession] = {}
        self.stacks: dict[str, AsyncExitStack] = {}
        self.tool_server: dict[str, str] = {}
        self.tool_specs: dict[str, list[dict]] = {}   # server -> OpenAI function specs
        self._faults = dict(cfg.tool_faults)          # test-only: tool -> failures left
        self._devnull = open(os.devnull, "w")

    async def __aenter__(self):
        for s in SERVERS:
            await self._start(s)
        return self

    async def __aexit__(self, *exc):
        for s in list(self.stacks):
            await self._stop(s)
        self._devnull.close()

    def _params(self, server: str) -> StdioServerParameters:
        env = {"DATA_DB": self.cfg.data_db, "DOCS_DIR": self.cfg.docs_dir,
               "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        return StdioServerParameters(command=sys.executable, args=["-m", f"servers.{server}"], cwd=str(ROOT), env=env)

    async def _start(self, server: str) -> None:
        stack = AsyncExitStack()
        errlog = sys.stderr if os.environ.get("MCP_SERVER_STDERR") else self._devnull
        r, w = await stack.enter_async_context(stdio_client(self._params(server), errlog=errlog))
        session = await stack.enter_async_context(ClientSession(r, w))
        await session.initialize()
        tools = (await session.list_tools()).tools
        self.sessions[server], self.stacks[server] = session, stack
        specs = []
        for t in tools:
            self.tool_server[t.name] = server
            schema = dict(t.input_schema or {"type": "object", "properties": {}})
            schema.pop("title", None)
            specs.append({"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                           "parameters": schema}})
        self.tool_specs[server] = specs

    async def _stop(self, server: str) -> None:
        stack = self.stacks.pop(server, None)
        self.sessions.pop(server, None)
        if stack:
            try:
                await stack.aclose()
            except Exception:  # noqa: BLE001 - best effort shutdown
                pass

    def specs_for(self, server: str) -> list[dict]:
        return self.tool_specs.get(server, [])

    async def call(self, tool: str, args: dict, tracer: Tracer, agent: str) -> ToolOutcome:
        """Call a tool; retry up to cfg.tool_retries times; restart the server on transport errors.
        Never raises: failures come back as ToolOutcome(ok=False)."""
        server = self.tool_server.get(tool)
        if server is None:
            tracer.log(agent, "tool_call", tool=tool, args=args, status="error", error="unknown tool")
            return ToolOutcome(False, error=f"unknown tool {tool!r}", attempts=0)
        attempts = 1 + max(0, self.cfg.tool_retries)
        last = "unknown error"
        for attempt in range(1, attempts + 1):
            tracer.log(agent, "tool_call", tool=tool, args=args, status="started", attempt=attempt, server=server)
            t = Timer().__enter__()
            try:
                if self._faults.get(tool, 0) > 0:           # injected failure (tests only)
                    self._faults[tool] -= 1
                    raise RuntimeError("injected fault (TOOL_FAULTS)")
                if server not in self.sessions:
                    await self._start(server)
                with anyio.fail_after(self.cfg.tool_timeout_s):
                    res = await self.sessions[server].call_tool(tool, args)
                text = "".join(getattr(c, "text", "") for c in (res.content or []))
                if res.is_error:
                    raise ToolFailed(text or "tool returned an error")
                data = res.structured_content if res.structured_content is not None else _loads(text)
                if isinstance(data, dict) and set(data) == {"result"}:
                    data = data["result"]
                tracer.log(agent, "tool_result", tool=tool, args=args, status="ok", latency_ms=t.elapsed_ms,
                           attempt=attempt, result_preview=_preview(data))
                return ToolOutcome(True, data=data, attempts=attempt)
            except ToolFailed as e:
                last = str(e)
            except Exception as e:  # noqa: BLE001 - transport, timeout, injected
                last = f"{type(e).__name__}: {e}"
                if not isinstance(e, RuntimeError) or "injected" not in str(e):
                    await self._stop(server)                 # reconnect on next attempt
            tracer.log(agent, "tool_result", tool=tool, args=args, status="error", latency_ms=t.elapsed_ms,
                       attempt=attempt, error=last[:500])
            if attempt < attempts:
                await anyio.sleep(0.2 * attempt)
        tracer.log(agent, "error", tool=tool, args=args, status="error",
                   error=f"{tool} failed after {attempts} attempts: {last[:300]}")
        return ToolOutcome(False, error=f"{tool} failed after {attempts} attempts: {last}", attempts=attempts)


class ToolFailed(Exception):
    pass


def _loads(text: str):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


def _preview(data, n: int = 300) -> str:
    s = json.dumps(data, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + "..."
