"""OpenAI-compatible LLM client with a per-case call budget.

Works with any OpenAI-compatible endpoint (OpenAI, Groq, Together, vLLM, Ollama /v1, ...).
Tool calling uses native `tools` when the server supports it; otherwise (or when
LLM_TOOL_MODE=json) the tool catalogue goes into the prompt and the model answers with
{"tool_calls": [...]} JSON. Native replies that put such JSON in the text are also accepted.
"""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from app.config import Config


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    data: dict | None = None          # parsed JSON object from content, if any


@dataclass
class Budget:
    limit: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def take(self) -> int:
        if self.used >= self.limit:
            raise BudgetExceeded(f"LLM call budget of {self.limit} per case exhausted")
        self.used += 1
        return self.used


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str | None) -> str:
    return THINK_RE.sub("", text or "").strip()


def parse_json_obj(text: str | None) -> dict | None:
    """Return the first JSON object found in text (handles ```json fences and extra prose)."""
    t = strip_think(text)
    if not t:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip(), flags=re.M)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(t[start:i + 1])
                        if isinstance(v, dict):
                            return v
                    except json.JSONDecodeError:
                        break
                    break
        start = t.find("{", start + 1)
    return None


def _calls_from_json(obj: dict | None) -> list[ToolCall]:
    if not obj:
        return []
    raw = obj.get("tool_calls")
    if isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
        raw = [obj]
    out = []
    for c in raw or []:
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) else c
        name = fn.get("name")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args = parse_json_obj(args) or {}
        if isinstance(name, str):
            out.append(ToolCall(id=c.get("id") or f"call_{uuid.uuid4().hex[:8]}", name=name, args=args or {}))
    return out


def tool_catalog_text(tools: list[dict]) -> str:
    lines = []
    for t in tools:
        f = t["function"]
        props = f.get("parameters", {}).get("properties", {})
        req = set(f.get("parameters", {}).get("required", []))
        params = ", ".join(f"{k}{'' if k in req else '?'}: {v.get('type', 'any')}" for k, v in props.items())
        lines.append(f"- {f['name']}({params}): {f.get('description', '').strip()}")
    return "\n".join(lines)


JSON_TOOL_PROTOCOL = """
You can call these tools:
{catalog}

To call tools, reply with ONLY this JSON (several calls allowed in one reply):
{{"tool_calls": [{{"name": "<tool name>", "arguments": {{...}}}}]}}
When you need no more tools, reply with ONLY: {{"done": true, "status": "ok" | "need_clarification" | "not_found", "message": "<short reason or question>"}}
"""


class LLM:
    def __init__(self, cfg: Config):
        if not cfg.llm_model:
            raise LLMError("LLM_MODEL is not set")
        self.cfg = cfg
        self.client = AsyncOpenAI(base_url=cfg.llm_base_url, api_key=cfg.llm_api_key,
                                  timeout=cfg.llm_timeout_s, max_retries=0)
        self.mode = cfg.llm_tool_mode if cfg.llm_tool_mode in ("native", "json") else "auto"

    async def chat(self, budget: Budget, messages: list[dict], tools: list[dict] | None = None,
                   want_json: bool = False, max_tokens: int = 1500) -> LLMReply:
        """One LLM call (counted against the case budget). One retry on transport error,
        which also counts against the budget."""
        msgs = messages
        use_native = bool(tools) and self.mode in ("auto", "native")
        if tools and not use_native:
            msgs = self._inline_tools(messages, tools)
        last_err: Exception | None = None
        for attempt in range(2):
            budget.take()
            try:
                kwargs: dict[str, Any] = dict(model=self.cfg.llm_model, messages=msgs,
                                              temperature=self.cfg.llm_temperature, max_tokens=max_tokens)
                if self.cfg.llm_reasoning_effort:
                    kwargs["reasoning_effort"] = self.cfg.llm_reasoning_effort
                    kwargs["max_tokens"] = max_tokens + 4000   # thinking tokens count against the output limit
                if use_native:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                resp = await self._create(kwargs)
                return self._parse(resp)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001 - any provider error
                last_err = e
                msg = str(e).lower()
                if use_native and self.mode == "auto" and ("tool" in msg or "function" in msg) and \
                        any(s in msg for s in ("400", "not support", "unsupported", "invalid")):
                    # provider/model cannot do native tools: switch to the JSON protocol for the rest of the run
                    self.mode, use_native = "json", False
                    msgs = self._inline_tools(messages, tools or [])
                if budget.remaining <= 0:
                    break
        raise LLMError(f"LLM call failed: {last_err}")

    async def _create(self, kwargs: dict):
        """Provider call. A rate-limit rejection (HTTP 429) is waited out and re-sent inside the same
        attempt: the provider refused it, so it is not an extra LLM call for the case budget."""
        for n in range(8):
            try:
                return await self.client.chat.completions.create(**kwargs)
            except Exception as e:  # noqa: BLE001
                if "429" not in str(e) and "rate limit" not in str(e).lower():
                    raise
                if n == 7:
                    raise
                m = re.search(r"retry in ([\d.]+)s|retryDelay['\": ]+(\d+)s", str(e))
                wait = float(m.group(1) or m.group(2)) + 1 if m else 15.0 * (n + 1)
                await asyncio.sleep(min(wait, 65.0))

    def _inline_tools(self, messages: list[dict], tools: list[dict]) -> list[dict]:
        """Rewrite a native-tools conversation into plain messages for the JSON protocol."""
        out = []
        for m in messages:
            if m["role"] == "system":
                out.append({"role": "system", "content": m["content"] + JSON_TOOL_PROTOCOL.format(catalog=tool_catalog_text(tools))})
            elif m["role"] == "tool":
                out.append({"role": "user", "content": f"TOOL RESULT ({m.get('name', 'tool')}): {m['content']}"})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"] or "{}")}
                         for c in m["tool_calls"]]
                out.append({"role": "assistant", "content": json.dumps({"tool_calls": calls})})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        return out

    @staticmethod
    def _parse(resp) -> LLMReply:
        if not resp.choices:
            raise LLMError("empty response")
        msg = resp.choices[0].message
        content = strip_think(msg.content or "")
        calls = []
        for c in msg.tool_calls or []:
            fn = getattr(c, "function", None)
            if fn is None:
                continue
            args = fn.arguments
            if isinstance(args, str):
                args = parse_json_obj(args) or ({} if not args.strip() else {"_raw": args})
            calls.append(ToolCall(id=c.id or f"call_{uuid.uuid4().hex[:8]}", name=fn.name, args=args or {}))
        data = parse_json_obj(content)
        if not calls:
            calls = _calls_from_json(data)
        return LLMReply(content=content, tool_calls=calls, data=data)