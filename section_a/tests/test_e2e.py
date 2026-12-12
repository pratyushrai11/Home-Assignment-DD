"""End-to-end tests: real MCP servers over stdio + the real OpenAI client talking to the scripted
test-double LLM (tests/fake_llm.py). They check plumbing and failure handling, not model quality."""
import json
import socket
from pathlib import Path

import anyio
import pytest

from app.run import run_all
from tests import fake_llm

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "data" / "cases.jsonl"
TRACE_KEYS = {"step", "agent", "event", "tool", "args", "status", "latency_ms"}
EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def llm_server():
    port = free_port()
    srv = fake_llm.serve(port, "native")
    yield port
    srv.shutdown()


@pytest.fixture
def env(monkeypatch, llm_server):
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{llm_server}/v1")
    monkeypatch.setenv("LLM_MODEL", "fake-scripted")
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_TOOL_MODE", "auto")
    monkeypatch.delenv("TOOL_FAULTS", raising=False)
    monkeypatch.setenv("DATA_DB", str(ROOT / "data" / "erp.db"))
    monkeypatch.setenv("DOCS_DIR", str(ROOT / "data" / "docs"))
    fake_llm.MODE["mode"] = "native"
    return monkeypatch


def subset(tmp_path: Path, ids: list[str]) -> Path:
    rows = [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines()]
    p = tmp_path / "cases.jsonl"
    p.write_text("\n".join(json.dumps({"case_id": r["case_id"], "input": r["input"]}, ensure_ascii=False)
                           for r in rows if r["case_id"] in ids) + "\n", encoding="utf-8")
    return p


def expected(cid: str) -> dict:
    for l in CASES.read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r["case_id"] == cid:
            return r["expected"]
    raise KeyError(cid)


def run(inp: Path, out: Path) -> dict:
    return {r["case_id"]: r for r in anyio.run(run_all, inp, out)}


def check_traces(out: Path, ids):
    for cid in ids:
        lines = (out / "traces" / f"{cid}.jsonl").read_text(encoding="utf-8").splitlines()
        assert lines, cid
        recs = [json.loads(l) for l in lines]
        for i, r in enumerate(recs, 1):
            assert TRACE_KEYS <= set(r), r
            assert r["event"] in EVENTS and r["step"] == i
        assert recs[-1]["event"] == "final"


def test_all_cases_native(env, tmp_path):
    res = run(CASES, tmp_path)
    assert len(res) == 20
    for cid, r in res.items():
        exp = expected(cid)
        assert r["status"] == exp["status"], (cid, r)
        assert r["llm_calls"] <= 10
        if exp["status"] == "answered":
            fa, e = r["final_answer"], exp["final_answer"]
            assert sorted(fa["exception_codes"]) == e["exception_codes"], cid
            assert abs(fa["payable_amount_inr"] - e["payable_amount_inr"]) <= 0.01, cid
            assert (fa["match_status"], fa["tax_type"], fa["gstin_valid"]) == (e["match_status"], e["tax_type"], e["gstin_valid"])
            assert len(fa["exception_note"].split()) <= 100
            assert set(r["citations"]) == set(exp["citations"])
    check_traces(tmp_path, res)
    notes = json.loads((tmp_path / "notes" / "c01.json").read_text())
    assert {m["to"] for m in notes["messages"] if m["from"] == "orchestrator"} == {"extractor_agent", "matcher_agent", "compliance_agent"}
    assert all({"from", "to", "goal", "inputs"} <= set(m) for m in notes["messages"])


def test_json_protocol_fallback(env, tmp_path):
    """Provider rejects `tools` (HTTP 400) -> client switches to the JSON tool protocol and still answers."""
    fake_llm.MODE["mode"] = "json"
    res = run(subset(tmp_path, ["c04", "c12", "c18"]), tmp_path / "o")
    assert res["c04"]["final_answer"]["exception_codes"] == ["E01"]
    assert res["c12"]["status"] == "answered" and res["c18"]["status"] == "needs_clarification"
    assert all(r["llm_calls"] <= 10 for r in res.values())


def test_budget_never_exceeded_with_one_tool_per_reply(env, tmp_path):
    fake_llm.MODE["mode"] = "single"
    res = run(CASES, tmp_path)
    assert len(res) == 20
    for r in res.values():
        assert r["llm_calls"] <= 10
        assert r["status"] in {"answered", "abstained", "needs_clarification"}
        if r["status"] == "abstained":
            assert r["reason"]
    check_traces(tmp_path, res)


def test_weak_model_that_stops_after_each_tool_still_answers(env, tmp_path):
    """'lazy' imitates a small local model: one call per reply, stops after every tool result unless told
    the next step. The next-step hints must carry it through within the 10-call budget."""
    fake_llm.MODE["mode"] = "lazy"
    res = run(subset(tmp_path, ["c01", "c06", "c07", "c12", "c13", "c18", "c20"]), tmp_path / "o")
    for cid, r in res.items():
        exp = expected(cid)
        assert r["status"] == exp["status"], (cid, r)
        assert r["llm_calls"] <= 10
        if exp["status"] == "answered":
            assert sorted(r["final_answer"]["exception_codes"]) == exp["final_answer"]["exception_codes"], cid
            assert abs(r["final_answer"]["payable_amount_inr"] - exp["final_answer"]["payable_amount_inr"]) <= 0.01


def test_garbage_model_abstains_without_crash(env, tmp_path):
    fake_llm.MODE["mode"] = "garbage"
    res = run(subset(tmp_path, ["c01", "c19"]), tmp_path / "o")
    assert all(r["status"] in {"abstained", "needs_clarification"} for r in res.values())
    assert all(r["status"] != "answered" for r in res.values())


def test_llm_down(env, tmp_path):
    fake_llm.MODE["mode"] = "down"
    res = run(subset(tmp_path, ["c01"]), tmp_path / "o")
    assert res["c01"]["status"] == "abstained" and "language model" in res["c01"]["reason"]
    assert res["c01"]["llm_calls"] <= 10


def test_tool_retry_then_success(env, tmp_path):
    env.setenv("TOOL_FAULTS", "po_get:1")
    res = run(subset(tmp_path, ["c04"]), tmp_path / "o")
    assert res["c04"]["status"] == "answered" and res["c04"]["final_answer"]["exception_codes"] == ["E01"]
    recs = [json.loads(l) for l in (tmp_path / "o" / "traces" / "c04.jsonl").read_text().splitlines()]
    po = [r for r in recs if r["tool"] == "po_get" and r["event"] == "tool_result"]
    assert [r["status"] for r in po] == ["error", "ok"]


def test_tool_keeps_failing_abstains_and_run_continues(env, tmp_path):
    env.setenv("TOOL_FAULTS", "grn_by_po:99")
    res = run(subset(tmp_path, ["c01", "c07", "c15"]), tmp_path / "o")
    assert res["c01"]["status"] == "abstained" and "grn_by_po" in res["c01"]["reason"]
    assert res["c07"]["status"] == "abstained"          # the GRN check itself keeps failing
    assert res["c15"]["status"] == "abstained"


def test_missing_database_does_not_crash(env, tmp_path):
    env.setenv("DATA_DB", str(tmp_path / "nope.db"))
    res = run(subset(tmp_path, ["c01", "c02"]), tmp_path / "o")
    assert [r["status"] for r in res.values()] == ["abstained", "abstained"]


def test_bad_input_line(env, tmp_path):
    p = tmp_path / "in.jsonl"
    p.write_text('{"case_id": "ok1", "input": {"text": "Process invoice INV-0002."}}\nnot json\n{"case_id": "empty", "input": {"text": ""}}\n')
    res = run(p, tmp_path / "o")
    assert res["ok1"]["status"] == "answered"
    assert res["line2"]["status"] == "abstained" and res["empty"]["status"] == "abstained"
