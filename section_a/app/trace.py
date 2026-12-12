"""One JSONL trace file per case. Every line: step, agent, event, tool, args, status, latency_ms."""
from __future__ import annotations

import json
import time
from pathlib import Path

EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


class Tracer:
    def __init__(self, case_id: str, path: Path):
        self.case_id = case_id
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")
        self.step = 0
        self.records: list[dict] = []

    def log(self, agent: str, event: str, *, tool: str | None = None, args=None, status: str = "ok",
            latency_ms: float = 0.0, **extra) -> dict:
        assert event in EVENTS, event
        self.step += 1
        rec = {"step": self.step, "agent": agent, "event": event, "tool": tool, "args": args,
               "status": status, "latency_ms": round(float(latency_ms), 1)}
        rec.update(extra)
        self.records.append(rec)
        self._f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._f.flush()
        return rec

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000
