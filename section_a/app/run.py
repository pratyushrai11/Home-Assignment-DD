"""Entry point: python -m app.run --input cases.jsonl --output out/

Writes out/results.jsonl (one line per case), out/traces/<case_id>.jsonl and out/notes/<case_id>.json.
A failure in one case never stops the run: that case is answered as abstained with a reason.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import anyio

from app.agents.base import CaseContext
from app.agents.orchestrator import Orchestrator
from app.config import Config
from app.llm import LLM, Budget, LLMError
from app.mcp_hub import MCPHub
from app.notes import CaseNotes
from app.trace import Tracer


def read_cases(path: Path) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            c = json.loads(line)
        except json.JSONDecodeError as e:
            c = {"case_id": f"line{n}", "input": {"text": ""}, "_error": f"bad JSON on line {n}: {e}"}
        c.setdefault("case_id", f"line{n}")
        cases.append(c)
    return cases


def abstained_row(case_id: str, reason: str) -> dict:
    return {"case_id": case_id, "status": "abstained",
            "final_answer": {"match_status": None, "exception_codes": [], "payable_amount_inr": None, "tax_type": None,
                             "gstin_valid": None, "exception_note": f"Abstained: {reason}"[:600]},
            "citations": [], "reason": reason}


async def run_all(input_path: Path, out_dir: Path) -> list[dict]:
    cfg = Config.from_env()
    cases = read_cases(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "traces").mkdir(exist_ok=True)
    results: list[dict] = []
    res_f = (out_dir / "results.jsonl").open("w", encoding="utf-8")

    def emit(row: dict) -> None:
        results.append(row)
        res_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        res_f.flush()
        print(f"[{row['case_id']}] {row['status']}"
              + (f"  codes={row['final_answer'].get('exception_codes')} pay={row['final_answer'].get('payable_amount_inr')}"
                 if row["status"] == "answered" else f"  {row.get('reason') or row.get('question') or ''}"[:160]),
              file=sys.stderr)

    try:
        llm = LLM(cfg)
    except LLMError as e:
        llm, llm_err = None, str(e)
    try:
        async with MCPHub(cfg) as hub:
            for case in cases:
                cid = str(case["case_id"])
                text = str((case.get("input") or {}).get("text") or "")
                tracer = Tracer(cid, out_dir / "traces" / f"{cid}.jsonl")
                notes = CaseNotes(cid, text)
                try:
                    if case.get("_error"):
                        tracer.log("orchestrator", "error", status="error", error=case["_error"])
                        row = abstained_row(cid, case["_error"])
                    elif llm is None:
                        tracer.log("orchestrator", "error", status="error", error=llm_err)
                        row = abstained_row(cid, f"language model not configured: {llm_err}")
                    elif not text.strip():
                        tracer.log("orchestrator", "error", status="error", error="empty request text")
                        row = abstained_row(cid, "the request text is empty")
                    else:
                        ctx = CaseContext(cid, cfg, llm, hub, tracer, notes, Budget(cfg.max_llm_calls))
                        row = await Orchestrator(ctx).handle(text)
                except Exception as e:  # noqa: BLE001 - one case must never crash the run
                    tracer.log("orchestrator", "error", status="error", error=f"{type(e).__name__}: {e}",
                               traceback=traceback.format_exc()[-1500:])
                    row = abstained_row(cid, f"internal error: {type(e).__name__}: {e}")
                    tracer.log("orchestrator", "final", status="abstained", args={"reason": row["reason"]})
                finally:
                    tracer.close()
                    notes.save(out_dir / "notes" / f"{cid}.json")
                emit(row)
    except Exception as e:  # noqa: BLE001 - e.g. an MCP server cannot start
        done = {r["case_id"] for r in results}
        for case in cases:
            cid = str(case["case_id"])
            if cid in done:
                continue
            tr = Tracer(cid, out_dir / "traces" / f"{cid}.jsonl")
            tr.log("orchestrator", "error", status="error", error=f"system failure: {type(e).__name__}: {e}")
            row = abstained_row(cid, f"system failure: {type(e).__name__}: {e}")
            tr.log("orchestrator", "final", status="abstained", args={"reason": row["reason"]})
            tr.close()
            emit(row)
    finally:
        res_f.close()
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Vridhi Components invoice matching (multi-agent, MCP)")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args(argv)
    res = anyio.run(run_all, a.input, a.output)
    counts: dict[str, int] = {}
    for r in res:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"done: {len(res)} cases {counts} -> {a.output / 'results.jsonl'}", file=sys.stderr)


if __name__ == "__main__":
    main()
