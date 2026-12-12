"""Shared case notes and the JSON hand-off message format used between agents."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Handoff:
    """Work passed between agents: {"from", "to", "goal", "inputs"} (+ result on the reply)."""
    from_: str
    to: str
    goal: str
    inputs: dict[str, Any]

    def to_json(self) -> dict:
        return {"from": self.from_, "to": self.to, "goal": self.goal, "inputs": self.inputs}


@dataclass
class AgentResult:
    agent: str
    status: str                      # ok | needs_clarification | abstained
    data: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None        # for abstained
    question: str | None = None      # for needs_clarification

    def to_json(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, {})}


class CaseNotes:
    """Shared notebook for one case. Every agent reads and writes here; saved as JSON at the end."""

    def __init__(self, case_id: str, request_text: str):
        self.data: dict[str, Any] = {"case_id": case_id, "request": request_text, "messages": [],
                                     "facts": {}, "citations": []}

    def add_message(self, msg: dict) -> None:
        self.data["messages"].append(msg)

    def put(self, key: str, value: Any) -> None:
        self.data["facts"][key] = value

    def get(self, key: str, default=None):
        return self.data["facts"].get(key, default)

    def cite(self, *ids: str | None) -> None:
        for i in ids:
            if i and i not in self.data["citations"]:
                self.data["citations"].append(i)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
