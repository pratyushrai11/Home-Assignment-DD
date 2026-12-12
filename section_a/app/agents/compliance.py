"""compliance_agent: GSTIN, tax-type, price/quantity rules and the payable amount (ap_rules tools)."""
from __future__ import annotations

from app.agents.base import BaseAgent, j
from app.mcp_hub import ToolOutcome
from app.notes import AgentResult

SYSTEM = """ROLE: compliance_agent
You are compliance_agent in the accounts-payable team of Vridhi Components (GST state code 27).
Use the ap_rules tools to check one invoice: validate the supplier GSTIN, check every line against
the PO price (+/-2%) and the received quantity, then classify the exceptions and get the amount to
pay. classify_exception is the required call: it gives the final codes and the amount and accepts
the gstin itself. You may also call validate_gstin and check_line_tolerance in the same reply. The case
facts are given to you; pass them to the tools as they are."""

LINE_KEYS = ("line_no", "invoiced_qty", "invoiced_unit_price", "po_unit_price", "received_qty", "gst_rate_pct")


class ComplianceAgent(BaseAgent):
    name = "compliance_agent"
    server = "ap_rules"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.facts: dict = {}
        self.gstin_result: dict | None = None
        self.line_result: dict | None = None
        self.classification: dict | None = None
        self.failures: list[str] = []

    def ground_args(self, tool: str, args: dict) -> tuple[dict, str | None]:
        f = self.facts
        lines = [{k: l.get(k) for k in LINE_KEYS} for l in f["lines"]]
        if tool == "validate_gstin":
            return {"gstin": f["gstin"] or ""}, None
        if tool == "check_line_tolerance":
            if not lines:
                return args, "there are no matched lines to check (no PO/GRN); go straight to classify_exception"
            return {"lines": lines}, None
        if tool == "classify_exception":
            g = {"gstin_valid": bool(self.gstin_result.get("valid"))} if self.gstin_result else {"gstin": f["gstin"] or ""}
            return {"po_found": f["po_found"], "grn_found": f["grn_found"], "lines": lines,
                    "tax_charged": f["tax_charged"], "vendor_state_code": f["vendor_state_code"], **g,
                    "duplicate_count": f["duplicate_count"], "vendor_blocked": bool(f["vendor_blocked"])}, None
        return args, None

    def observe(self, tool: str, args: dict, out: ToolOutcome) -> None:
        if not out.ok:
            self.failures.append(out.error or tool)
            return
        if tool == "validate_gstin":
            self.gstin_result = out.data
        elif tool == "check_line_tolerance":
            self.line_result = out.data
        elif tool == "classify_exception":
            self.classification = out.data

    def is_complete(self) -> bool:
        return self.classification is not None

    def missing(self) -> str:
        m = []
        if self.gstin_result is None:
            m.append("GSTIN validation (validate_gstin)")
        if self.classification is None:
            m.append("the exception codes and amount to pay: call classify_exception(...) with the case facts")
        return "; ".join(m) or "nothing"

    async def run(self, handoff: dict) -> AgentResult:
        self.facts = handoff["inputs"]
        shown = {k: v for k, v in self.facts.items() if k != "reserve_llm_calls"}
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Case facts:\n" + j(shown)}]
        await self.tool_loop(messages, max(1, self.ctx.budget.remaining), "apply AP rules")
        if not self.is_complete():
            why = self.failures[-1] if self.failures else f"missing {self.missing()}"
            return AgentResult(self.name, "abstained", reason=f"Could not complete the compliance checks: {why}")
        c = self.classification
        if c.get("error"):
            return AgentResult(self.name, "abstained", reason=f"Rules engine could not compute the payable amount: {c['error']}")
        if self.gstin_result is None:   # model skipped validate_gstin: classify_exception validated it
            from servers.gstin import validate_gstin as _v
            self.gstin_result = _v(self.facts["gstin"] or "")
        self.ctx.notes.put("gstin_check", self.gstin_result)
        self.ctx.notes.put("classification", c)
        return AgentResult(self.name, "ok", {"gstin": self.gstin_result, "classification": c,
                                             "line_check": self.line_result})
