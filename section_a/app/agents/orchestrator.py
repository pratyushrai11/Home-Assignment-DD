"""Orchestrator: reads the request, makes a plan, delegates to the 3 sub-agents, combines results."""
from __future__ import annotations

import re

from app.agents.base import AgentAbstain, CaseContext, j
from app.agents.compliance import ComplianceAgent
from app.agents.extractor import ExtractorAgent
from app.agents.matcher import MatcherAgent
from app.agents.signals import gstin_candidates
from app.llm import BudgetExceeded, LLMError
from app.notes import AgentResult, Handoff
from app.trace import Timer

AGENTS = ("extractor_agent", "matcher_agent", "compliance_agent")

PLAN_SYSTEM = """ROLE: orchestrator/plan
You are the orchestrator of the accounts-payable assistant of Vridhi Components (an auto-parts maker).
Your sub-agents: extractor_agent (finds the supplier invoice and reads its fields and lines),
matcher_agent (finds the purchase order and goods receipts and matches the lines), compliance_agent
(checks GSTIN, GST type and price/quantity rules and works out the amount to pay).
Read the user's request and reply with ONLY this JSON:
{"intent": "process_invoice" | "out_of_scope",
 "clear": true | false,
 "clarifying_question": string | null,
 "invoice_id": string | null, "invoice_no": string | null, "vendor": string | null,
 "contains_invoice_text": true | false,
 "plan": [{"agent": "extractor_agent", "goal": "..."}, {"agent": "matcher_agent", "goal": "..."},
          {"agent": "compliance_agent", "goal": "..."}]}
Rules: copy invoice_id / invoice_no / vendor exactly as written in the request (null if absent).
clear = true when the request gives an invoice id, an invoice number, a vendor name, or contains the
invoice text itself. clear = false only when it gives none of these (e.g. "the latest invoice"); then
write a short clarifying_question. contains_invoice_text = true when the request includes the scanned
invoice content. intent = out_of_scope for anything that is not about checking or paying a supplier invoice."""


def looks_like_invoice_text(text: str) -> bool:
    numeric_lines = sum(1 for ln in text.splitlines() if len(re.findall(r"\d[\d,]*\.?\d*", ln)) >= 3)
    return len(text) > 250 and (bool(gstin_candidates(text)) or numeric_lines >= 2) and numeric_lines >= 1


def words_cap(text: str, n: int = 100) -> str:
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n - 1]) + " …"


class Orchestrator:
    name = "orchestrator"

    def __init__(self, ctx: CaseContext):
        self.ctx = ctx

    # ------------------------------------------------------------------ helpers
    def _row(self, status: str, final_answer: dict | None, citations: list[str], **extra) -> dict:
        row = {"case_id": self.ctx.case_id, "status": status, "final_answer": final_answer,
               "citations": citations}
        row.update(extra)
        row["llm_calls"] = self.ctx.budget.used
        self.ctx.tracer.log(self.name, "final", status=status, args={"final_answer": final_answer, "citations": citations,
                                                                     **{k: v for k, v in extra.items()}})
        return row

    def _empty_answer(self, note: str) -> dict:
        return {"match_status": None, "exception_codes": [], "payable_amount_inr": None, "tax_type": None,
                "gstin_valid": None, "exception_note": words_cap(note)}

    def abstain(self, reason: str, citations: list[str] | None = None) -> dict:
        return self._row("abstained", self._empty_answer(f"Abstained: {reason}"), citations or [], reason=reason)

    def clarify(self, question: str) -> dict:
        fa = self._empty_answer(question)
        fa["question"] = question
        return self._row("needs_clarification", fa, [], question=question)

    async def delegate(self, agent_cls, goal: str, inputs: dict) -> AgentResult:
        agent = agent_cls(self.ctx)
        msg = Handoff(self.name, agent.name, goal, inputs).to_json()
        self.ctx.notes.add_message(msg)
        self.ctx.tracer.log(self.name, "delegate", args=msg, to=agent.name)
        with Timer() as t:
            try:
                res = await agent.run(msg)
            except AgentAbstain as e:
                res = AgentResult(agent.name, "abstained", reason=str(e))
        reply = {"from": agent.name, "to": self.name, "goal": goal, "inputs": {"tools_called": agent.tools_called()},
                 "result": res.to_json()}
        self.ctx.notes.add_message(reply)
        self.ctx.tracer.log(agent.name, "final", status=res.status, latency_ms=t.ms,
                            args={"reason": res.reason, "question": res.question} if res.status != "ok" else None,
                            tools_called=agent.tools_called())
        return res

    # ------------------------------------------------------------------ main
    async def handle(self, request_text: str) -> dict:
        try:
            return await self._handle(request_text)
        except BudgetExceeded as e:
            return self.abstain(f"{e}; the answer could not be completed within the limit")
        except LLMError as e:
            return self.abstain(f"language model unavailable: {e}")
        except AgentAbstain as e:
            return self.abstain(str(e))

    async def _handle(self, text: str) -> dict:
        ctx = self.ctx
        # 1) Plan (1 LLM call)
        reply = await ctx.llm_call(self.name, "plan", [{"role": "system", "content": PLAN_SYSTEM},
                                                       {"role": "user", "content": text[:6000]}], max_tokens=700)
        plan = reply.data or {}
        pasted = bool(plan.get("contains_invoice_text")) or looks_like_invoice_text(text)
        steps = [s.get("agent") for s in plan.get("plan", []) if isinstance(s, dict)]
        normalized = [a for a in AGENTS]  # the dependency order is fixed: extract -> match -> comply
        if plan.get("intent") == "process_invoice" and steps != list(AGENTS):
            ctx.tracer.log(self.name, "plan", status="normalized", args={"llm_plan": steps, "plan": normalized})
        ctx.notes.put("plan", {"llm": plan, "agents": normalized, "pasted_invoice": pasted})
        if not plan:
            ctx.tracer.log(self.name, "error", status="error", error="planner returned no JSON; using the standard plan")
        if plan.get("intent") == "out_of_scope" and not pasted:
            return self.abstain("the request is not about checking or paying a supplier invoice")
        hints = {"invoice_id": plan.get("invoice_id"), "invoice_no": plan.get("invoice_no"),
                 "vendor": plan.get("vendor"), "contains_invoice_text": pasted}
        if plan and plan.get("clear") is False and not pasted and not any(hints[k] for k in ("invoice_id", "invoice_no", "vendor")):
            return self.clarify(plan.get("clarifying_question") or
                                "Which invoice should I process? Please give the invoice ID, or the vendor and invoice number.")

        # 2) Extractor
        ex = await self.delegate(ExtractorAgent, "Find the invoice, its vendor and duplicate count, and read its fields and lines",
                                 {"request_text": text, "hints": hints, "reserve_llm_calls": 4})
        if ex.status == "needs_clarification":
            return self.clarify(ex.question)
        if ex.status != "ok":
            return self.abstain(ex.reason or "invoice could not be read")
        inv, vendor, f = ex.data["invoice"], ex.data["vendor"], ex.data["fields"]
        ctx.notes.cite(inv["invoice_id"])

        # 3) Matcher
        inv_lines = [{k: l.get(k) for k in ("line_no", "item", "qty", "unit_price", "gst_rate_pct")} for l in f["lines"]]
        mt = await self.delegate(MatcherAgent, "Find the PO and all GRNs and match the invoice lines",
                                 {"po_ref": f.get("po_ref"), "vendor_id": inv["vendor_id"], "invoice_lines": inv_lines,
                                  "reserve_llm_calls": 2})
        if mt.status != "ok":
            return self.abstain(mt.reason or "PO/GRN matching failed", ctx.notes.data["citations"])
        ctx.notes.cite(mt.data.get("po_id"), *mt.data.get("grn_ids", []))

        # 4) Compliance
        facts = {"invoice_id": inv["invoice_id"], "gstin": f.get("gstin"), "vendor_state_code": vendor.get("state_code"),
                 "vendor_blocked": bool(vendor.get("blocked")), "duplicate_count": ex.data["duplicate_count"],
                 "tax_charged": f.get("tax_charged"), "po_found": mt.data["po_found"], "grn_found": mt.data["grn_found"],
                 "lines": mt.data["lines"]}
        missing_rate = [l["line_no"] for l in mt.data["lines"] if l.get("gst_rate_pct") is None]
        if mt.data["grn_found"] and missing_rate:
            return self.abstain(f"GST rate could not be read for lines {missing_rate}, so the payable amount is not available",
                                ctx.notes.data["citations"])
        cp = await self.delegate(ComplianceAgent, "Apply GST, price and quantity rules and compute the amount to pay", facts)
        if cp.status != "ok":
            return self.abstain(cp.reason or "compliance checks failed", ctx.notes.data["citations"])

        # 5) Combine
        c, g = cp.data["classification"], cp.data["gstin"]
        answer = {
            "match_status": c["match_status"],
            "exception_codes": c["exception_codes"],
            "payable_amount_inr": round(float(c["payable_amount_inr"]), 2),
            "tax_type": c.get("tax_type") or c.get("tax_type_charged"),
            "gstin_valid": bool(g.get("valid")),
            "exception_note": self._note(inv, vendor, mt.data, c, f),
        }
        return self._row("answered", answer, list(ctx.notes.data["citations"]))

    def _note(self, inv, vendor, m, c, f) -> str:
        parts = []
        if not m["po_found"]:
            parts.append("PO " + (f"{f.get('po_ref')} not found in ERP." if f.get("po_ref") else "number missing on invoice."))
        elif not m["grn_found"]:
            parts.append(f"No GRN against {m['po_id']}.")
        for ln in c.get("lines", []):
            for code in ln.get("codes", []):
                src = next((x for x in m["lines"] if x["line_no"] == ln["line_no"]), {})
                if code == "E01":
                    dev = ln.get("price_deviation_pct")
                    parts.append(f"E01 line {ln['line_no']}: price {src.get('invoiced_unit_price')} vs PO {src.get('po_unit_price')}"
                                 + (f" ({dev:+.1f}%)." if dev is not None else " (not on PO)."))
                elif code == "E02":
                    parts.append(f"E02 line {ln['line_no']}: billed {src.get('invoiced_qty'):g}, received {src.get('received_qty'):g}.")
        texts = {"E03": None, "E04": f"E04: {c.get('tax_type')} due, invoice charges {c.get('tax_type_charged')}.",
                 "E05": f"E05: GSTIN {f.get('gstin')} invalid.", "E06": "E06: duplicate invoice number in this FY.",
                 "E07": f"E07: vendor {vendor.get('vendor_id')} blocked."}
        for code in c["exception_codes"]:
            if texts.get(code):
                parts.append(texts[code])
        if c.get("hold"):
            parts.append("Invoice on hold, pay 0.")
        else:
            parts.append(f"Pay INR {c['payable_amount_inr']:,.2f} incl. GST.")
        if not c["exception_codes"]:
            parts.insert(0, f"All lines match {m['po_id']} / {', '.join(m['grn_ids'])}.")
        return words_cap(" ".join(parts))
