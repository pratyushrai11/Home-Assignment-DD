"""Run the 20 test cases and score them.  `make eval`  ->  eval/results.json

    python -m eval.evaluate [--cases data/cases.jsonl] [--out out/eval_run] [--results eval/results.json]
    python -m eval.evaluate --score-only --out out/eval_run      # re-score an existing run

Metrics (all in [0, 1]):
  answer_accuracy        status correct AND, for answered cases, match_status, exception_codes (as a set),
                         payable_amount_inr (+/-0.01), tax_type and gstin_valid all correct
  abstain_accuracy       share of cases that should be abstained that were abstained ("correct abstained answers")
  abstain_precision      share of the system's abstentions that were expected
  clarification_accuracy share of unclear cases answered with needs_clarification
  sub_agent_accuracy     the set of sub-agents the orchestrator delegated to equals the expected set
  tool_choice_accuracy   mean Jaccard similarity between expected and actually called tools (exact-set rate also given);
                         tools listed in expected.tools_optional are ignored when called
  citation_accuracy      cited IDs equal the expected IDs as a set (mean F1 also given)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import anyio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIELDS = ("match_status", "exception_codes", "payable_amount_inr", "tax_type", "gstin_valid")


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def field_ok(name, got, exp) -> bool:
    if name == "exception_codes":
        return sorted(got or []) == sorted(exp or [])
    if name == "payable_amount_inr":
        return got is not None and exp is not None and abs(float(got) - float(exp)) <= 0.01
    return got == exp


def trace_facts(path: Path) -> dict:
    agents, tools = set(), set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["event"] == "delegate" and r.get("to"):
                agents.add(r["to"])
            if r["event"] == "tool_result" and r.get("tool"):
                tools.add(r["tool"])
    return {"agents": agents, "tools": tools}


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def score(cases: list[dict], out_dir: Path) -> dict:
    preds = {r["case_id"]: r for r in load_jsonl(out_dir / "results.jsonl")}
    per_case, n = [], len(cases)
    agg = {k: 0.0 for k in ("answer", "sub_agent", "tool_jacc", "tool_exact", "cite_exact", "cite_f1")}
    field_hits = {f: 0 for f in FIELDS}
    n_answer_exp = n_abst_exp = n_abst_ok = n_abst_pred = n_abst_pred_ok = n_clar_exp = n_clar_ok = 0
    for c in cases:
        exp, cid = c["expected"], c["case_id"]
        pr = preds.get(cid, {"status": "missing", "final_answer": None, "citations": []})
        tf = trace_facts(out_dir / "traces" / f"{cid}.jsonl")
        tf["tools"] -= set(exp.get("tools_optional", [])) - set(exp["tools"])   # optional tools are not penalised
        status_ok = pr["status"] == exp["status"]
        fields = {}
        if exp["status"] == "answered":
            n_answer_exp += 1
            fa = pr.get("final_answer") or {}
            fields = {f: field_ok(f, fa.get(f), exp["final_answer"][f]) for f in FIELDS}
            for f, ok in fields.items():
                field_hits[f] += int(ok and status_ok)
        answer_ok = status_ok and all(fields.values())
        if exp["status"] == "abstained":
            n_abst_exp += 1
            n_abst_ok += int(pr["status"] == "abstained")
        if pr["status"] == "abstained":
            n_abst_pred += 1
            n_abst_pred_ok += int(exp["status"] == "abstained")
        if exp["status"] == "needs_clarification":
            n_clar_exp += 1
            n_clar_ok += int(pr["status"] == "needs_clarification")
        sub_ok = tf["agents"] == set(exp["sub_agents"])
        tj = jaccard(tf["tools"], set(exp["tools"]))
        cp, cg = set(pr.get("citations") or []), set(exp["citations"])
        agg["answer"] += answer_ok
        agg["sub_agent"] += sub_ok
        agg["tool_jacc"] += tj
        agg["tool_exact"] += tf["tools"] == set(exp["tools"])
        agg["cite_exact"] += cp == cg
        agg["cite_f1"] += f1(cp, cg)
        per_case.append({"case_id": cid, "expected_status": exp["status"], "status": pr["status"], "answer_ok": answer_ok,
                         "field_ok": fields, "sub_agents": sorted(tf["agents"]), "sub_agent_ok": sub_ok,
                         "tools_called": sorted(tf["tools"]), "tools_expected": sorted(exp["tools"]), "tool_jaccard": round(tj, 3),
                         "citations": sorted(cp), "citations_expected": sorted(cg), "llm_calls": pr.get("llm_calls"),
                         "note": (pr.get("final_answer") or {}).get("exception_note")})
    r = lambda x, d: round(x / d, 4) if d else None  # noqa: E731
    return {
        "n_cases": n,
        "answer_accuracy": r(agg["answer"], n),
        "abstain_accuracy": r(n_abst_ok, n_abst_exp),
        "abstain_correct": f"{n_abst_ok}/{n_abst_exp}",
        "abstain_precision": r(n_abst_pred_ok, n_abst_pred),
        "clarification_accuracy": r(n_clar_ok, n_clar_exp),
        "sub_agent_accuracy": r(agg["sub_agent"], n),
        "tool_choice_accuracy": r(agg["tool_jacc"], n),
        "tool_choice_exact_set": r(agg["tool_exact"], n),
        "citation_accuracy": r(agg["cite_exact"], n),
        "citation_f1": r(agg["cite_f1"], n),
        "field_accuracy_on_answerable": {f: r(v, n_answer_exp) for f, v in field_hits.items()},
        "llm_calls_max": max((p["llm_calls"] or 0) for p in per_case),
        "per_case": per_case,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "data" / "cases.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "eval_run")
    ap.add_argument("--results", type=Path, default=ROOT / "eval" / "results.json")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--allow-no-llm", action="store_true", help="run even if LLM_MODEL is unset")
    a = ap.parse_args()

    from app.config import Config
    cfg = Config.from_env()
    if not a.score_only:
        if not cfg.llm_model and not a.allow_no_llm:
            sys.exit("LLM_MODEL is not set. Configure LLM_BASE_URL / LLM_API_KEY / LLM_MODEL (see .env.example), "
                     "or run `make eval-offline` to exercise the pipeline with the scripted test-double LLM.")
        from app.run import run_all
        t0 = time.time()
        anyio.run(run_all, a.cases, a.out)
        wall = round(time.time() - t0, 1)
    else:
        wall = None
    cases = load_jsonl(a.cases)
    res = score(cases, a.out)
    res = {"llm": {"model": cfg.llm_model, "base_url": cfg.llm_base_url,
                   "note": os.environ.get("EVAL_LLM_NOTE", "")},
           "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "wall_time_s": wall, **res}
    a.results.parent.mkdir(parents=True, exist_ok=True)
    a.results.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    keys = ["answer_accuracy", "abstain_correct", "abstain_precision", "clarification_accuracy", "sub_agent_accuracy",
            "tool_choice_accuracy", "tool_choice_exact_set", "citation_accuracy", "llm_calls_max"]
    print(json.dumps({k: res[k] for k in keys}, indent=1))
    print(f"wrote {a.results}")


if __name__ == "__main__":
    main()
