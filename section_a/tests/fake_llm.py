"""TEST DOUBLE ONLY - a scripted, OpenAI-compatible chat server that imitates a competent LLM.

It lets the whole pipeline (HTTP client, native tool calls, JSON-protocol fallback, MCP servers,
budgets, traces) run offline in CI. Its decisions are rule-based and tailored to *our* generated
documents, so results obtained with it say nothing about a real model's quality.

    python -m tests.fake_llm --port 8765 [--mode native|json|single|garbage|down]

  native  : tool calls in the OpenAI `tool_calls` field (parallel calls)
  json    : tool calls written as {"tool_calls": [...]} JSON in the message text
  single  : at most one tool call per reply (stresses the 10-call budget)
  garbage : replies with non-JSON prose (planner/extractor failures)
  lazy    : like a weak local model: one tool per reply, stops after every tool result and only
            continues when nudged (then makes the call the nudge names)
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = {"mode": "native"}
CALLS = {"n": 0}


# ----------------------------------------------------------------------------- helpers
def history(messages):
    """[(tool_name, args, result_dict)] in order, from assistant tool_calls + tool messages."""
    pending, out = {}, []
    for m in messages:
        if m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            if not calls and m.get("content"):
                try:
                    calls = [{"id": f"j{i}", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                             for i, c in enumerate(json.loads(m["content"]).get("tool_calls", []))]
                except (json.JSONDecodeError, AttributeError, KeyError, TypeError):
                    calls = []
            for c in calls:
                pending[c["id"]] = (c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
        elif m["role"] == "tool":
            name, args = pending.get(m.get("tool_call_id"), (m.get("name"), {}))
            out.append((name, args, _loads(m["content"])))
        elif m["role"] == "user" and str(m.get("content", "")).startswith("TOOL RESULT ("):
            name = m["content"][13:m["content"].index(")")]
            out.append((name, {}, _loads(m["content"].split("): ", 1)[1])))
    return out


def _loads(s):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return {"raw": s}


def last(hist, name):
    for n, a, r in reversed(hist):
        if n == name:
            return a, r
    return None, None


def first_user(messages):
    text = next(m["content"] for m in messages if m["role"] == "user")
    return text.split("\n\n(You have at most", 1)[0]   # drop the turn-budget hint


# ----------------------------------------------------------------------------- policies
def plan(messages):
    t = first_user(messages)
    inv = re.search(r"\bINV-\d{3,}\b", t)
    no = re.search(r"numbered\s+(\S+)", t)
    ven = re.search(r"\bfrom\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)", t) or re.search(r"the\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)+)\s+invoice", t)
    pasted = "GSTIN" in t.upper() and len(t) > 250
    in_scope = bool(re.search(r"invoice|बीजक|inv-", t, re.I))
    clear = bool(inv or no or ven or pasted)
    return {"intent": "process_invoice" if in_scope else "out_of_scope", "clear": clear,
            "clarifying_question": None if clear else "Which invoice do you mean? Please share the invoice ID or the vendor and invoice number.",
            "invoice_id": inv.group(0) if inv else None, "invoice_no": no.group(1).rstrip(".") if no else None,
            "vendor": ven.group(1) if ven else None, "contains_invoice_text": pasted,
            "plan": [{"agent": a, "goal": g} for a, g in [("extractor_agent", "read invoice"), ("matcher_agent", "match PO/GRN"),
                                                          ("compliance_agent", "apply rules")]]}


def locate(messages):
    hints = json.loads(re.search(r"Hints from the orchestrator: (\{.*\})", first_user(messages)).group(1))
    h = history(messages)
    a, txt = last(h, "invoice_get_text")
    _, vs = last(h, "vendor_search")
    la, il = last(h, "invoice_list")
    record = (txt or {}).get("record")
    if txt and not txt.get("found_in_register"):
        return {"done": True, "status": "not_found", "message": f"{a.get('invoice_id')} is not in the register"}
    if txt and txt.get("found_in_register") and not txt.get("doc_found"):
        return {"done": True, "status": "not_found", "message": "no scanned document"}
    if record:
        return {"done": True, "status": "ok", "message": "collected"}
    if hints.get("invoice_id") and not txt:
        return [("invoice_get_text", {"invoice_id": hints["invoice_id"]})]
    if not vs:
        q = hints.get("gstin_on_invoice") or hints.get("vendor")
        return [("vendor_search", {"query": q})] if q else {"done": True, "status": "need_clarification", "message": "Which invoice?"}
    vendors = vs.get("vendors", [])
    if len(vendors) > 1:
        names = ", ".join(f"{v['name']} ({v['vendor_id']})" for v in vendors)
        return {"done": True, "status": "need_clarification", "message": f"Which vendor do you mean: {names}?"}
    if not vendors:
        return {"done": True, "status": "not_found", "message": "no such vendor"}
    v = vendors[0]
    if not il:
        args = {"vendor_id": v["vendor_id"]}
        if hints.get("invoice_no"):
            args["invoice_no"] = hints["invoice_no"]
        return [("invoice_list", args)]
    invs = il.get("invoices", [])
    if len(invs) == 1:
        if hints.get("contains_invoice_text"):
            return {"done": True, "status": "ok", "message": "found"}
        return [("invoice_get_text", {"invoice_id": invs[0]["invoice_id"]})]
    opts = ", ".join(i["invoice_id"] for i in invs)
    return {"done": True, "status": "need_clarification", "message": f"{v['name']} has several invoices ({opts}). Which one?"}


def num(s):
    return float(s.replace(",", ""))


def extract(messages):
    text = first_user(messages).split("<<<", 1)[1].rsplit(">>>", 1)[0]
    up = text.upper()
    g = re.findall(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", up)
    no = re.search(r"(?:N[O0]\.?|#)\s*[:#]?\s*([A-Z0-9]+/\d{2}-\d{2}/\d+)", up)
    po = re.search(r"PO-\d{4}-\d{4}", up)
    dt = re.search(r"(\d{2})[-/.](\d{2})[-/.](\d{2,4})|(\d{4})-(\d{2})-(\d{2})", text)
    date = None
    if dt and dt.group(4):
        date = dt.group(0)
    elif dt:
        y = dt.group(3) if len(dt.group(3)) == 4 else "20" + dt.group(3)
        date = f"{y}-{dt.group(2)}-{dt.group(1)}"
    tax = "IGST" if re.search(r"IGST\s*@", up) else ("CGST_SGST" if "CGST" in up else None)
    rates = [float(r) for r in re.findall(r"IGST @ (\d+)%", up)] + [2 * float(r) for r in re.findall(r"CGST @ (\d+(?:\.\d+)?)%", up)]
    lines = []
    for ln in text.splitlines():
        m = re.match(r"^\|?\s*(\d{1,2})\s*\|\s*(.+?)\s*\|\s*(\d+)\s*\|\s*([\d,]+\.\d{2})\s*\|\s*(\d+)%\s*\|\s*([\d,]+\.\d{2})", ln)
        if m:
            lines.append({"line_no": int(m[1]), "item": m[2], "qty": int(m[3]), "unit_price": num(m[4]), "amount": num(m[6]), "gst_rate_pct": float(m[5])})
            continue
        m = re.match(r"^(\d{1,2})\s*\|\s*(.+?)\s*\|\s*(\d+)\s*\|\s*([\d,]+\.\d{2})\s*\|\s*([\d,]+\.\d{2})", ln) or \
            re.match(r"^(\d{1,2})\s+(.+?)\s+(\d+)\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})", ln)
        if m:
            lines.append({"line_no": int(m[1]), "item": m[2].strip(), "qty": int(m[3]), "unit_price": num(m[4]), "amount": num(m[5]), "gst_rate_pct": None})
    return {"vendor_name": None, "gstin": g[0] if g else None, "invoice_no": no.group(1) if no else None, "invoice_date": date,
            "po_ref": po.group(0) if po else None, "tax_charged": tax, "gst_rate_pct": rates[0] if len(set(rates)) == 1 else None,
            "lines": lines, "subtotal": None, "total": None}


def match(messages):
    u = first_user(messages)
    po = re.search(r"PO printed on the invoice: (\S+)", u).group(1)
    h = history(messages)
    done = {n for n, _, _ in h}
    _, pg = last(h, "po_get")
    if pg and not pg.get("found"):
        return {"done": True, "status": "ok", "message": "PO not found"}
    todo = [(t, {"po_id": po}) for t in ("po_get", "grn_by_po") if t not in done]
    return todo or {"done": True, "status": "ok", "message": "matched"}


def comply(messages):
    facts = json.loads(first_user(messages).split("Case facts:\n", 1)[1])
    done = {n for n, _, _ in history(messages)}
    todo = [("validate_gstin", {"gstin": facts["gstin"]})]
    if facts["lines"]:
        todo.append(("check_line_tolerance", {"lines": facts["lines"]}))
    todo.append(("classify_exception", {"po_found": facts["po_found"], "grn_found": facts["grn_found"], "lines": facts["lines"],
                                        "tax_charged": facts["tax_charged"], "vendor_state_code": facts["vendor_state_code"],
                                        "gstin": facts["gstin"], "duplicate_count": facts["duplicate_count"],
                                        "vendor_blocked": facts["vendor_blocked"]}))
    todo = [c for c in todo if c[0] not in done]
    return todo or {"done": True, "status": "ok", "message": "classified"}


POLICIES = {"orchestrator/plan": plan, "extractor_agent/locate": locate, "extractor_agent/extract": extract,
            "matcher_agent": match, "compliance_agent": comply}


def _after_tool(msgs) -> bool:
    last = msgs[-1]
    return last["role"] == "tool" or str(last.get("content", "")).startswith("TOOL RESULT")


def respond(body: dict) -> dict:
    CALLS["n"] += 1
    msgs = body["messages"]
    sysmsg = next((m["content"] for m in msgs if m["role"] == "system"), "")
    role = re.search(r"ROLE: (\S+)", sysmsg).group(1)
    mode = MODE["mode"]
    if mode == "garbage":
        return _msg("I am not sure what you mean, sorry.")
    if mode == "lazy" and role not in ("orchestrator/plan", "extractor_agent/extract") and _after_tool(msgs):
        return _msg(json.dumps({"done": True, "status": "ok", "message": "I think that is enough."}))
    out = POLICIES[role](msgs)
    if isinstance(out, list):
        if mode == "lazy":
            nudge = msgs[-1]["content"] if msgs[-1]["role"] == "user" else ""
            named = [c for c in out if c[0] + "(" in nudge]
            out = (named or out)[:1]
        if mode == "single":
            out = out[:1]
        if mode == "json" or not body.get("tools"):
            return _msg(json.dumps({"tool_calls": [{"name": n, "arguments": a} for n, a in out]}))
        return _msg("", [{"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                          "function": {"name": n, "arguments": json.dumps(a)}} for n, a in out])
    return _msg(json.dumps(out))


def _msg(content, tool_calls=None):
    m = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:10]}", "object": "chat.completion", "created": int(time.time()),
            "model": "fake-scripted", "choices": [{"index": 0, "message": m,
                                                    "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if MODE["mode"] == "down":
            self.send_response(503)
            self.end_headers()
            return
        if MODE["mode"] == "json" and body.get("tools"):
            payload, code = {"error": {"message": "400: this model does not support tools"}}, 400
        else:
            payload, code = respond(body), 200
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(port: int, mode: str = "native") -> ThreadingHTTPServer:
    MODE["mode"] = mode
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mode", default="native")
    a = ap.parse_args()
    serve(a.port, a.mode)
    print(f"fake LLM ({a.mode}) on http://127.0.0.1:{a.port}/v1", flush=True)
    while True:
        time.sleep(3600)
