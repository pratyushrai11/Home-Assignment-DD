"""matcher_agent: finds the PO and GRNs (erp_db tools) and lines up invoice lines with PO lines."""
from __future__ import annotations

import difflib

from app.agents.base import BaseAgent, j
from app.mcp_hub import ToolOutcome
from app.notes import AgentResult

SYSTEM = """ROLE: matcher_agent
You are matcher_agent in the accounts-payable team of Vridhi Components. Use the erp_db tools to
collect, for the purchase order (PO) printed on the invoice: the PO header, its lines, every
goods-receipt note (GRN) recorded against it, and the received quantities of all those GRNs.
Call po_get and grn_by_po together, both with the PO number: po_get returns the PO header and its
lines, grn_by_po returns every GRN of the PO with its received quantities. That is all you need. Use only IDs from the inputs or
from tool results. If the PO does not exist, say so and stop: reply {"done": true, "status": "ok",
"message": "PO not found"}."""


class MatcherAgent(BaseAgent):
    name = "matcher_agent"
    server = "erp_db"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.po: dict | None = None
        self.po_checked = False
        self.po_lines: list[dict] | None = None
        self.grns: list[dict] | None = None
        self.grn_lines: dict[str, list[dict]] = {}
        self.grns_via_lines: list[str] | None = None
        self.po_ref: str | None = None
        self.failures: list[str] = []

    def observe(self, tool: str, args: dict, out: ToolOutcome) -> None:
        if not out.ok:
            self.failures.append(out.error or tool)
            return
        d = out.data if isinstance(out.data, dict) else {}
        if tool == "po_get":
            self.po_checked = True
            self.po = d.get("po") if d.get("found") else None
            if d.get("found") and "lines" in d:
                self.po_lines = d["lines"]
        elif tool == "po_lines":
            self.po_lines = d.get("lines", [])
        elif tool == "grn_by_po":
            self.grns = [{"grn_id": g["grn_id"]} for g in d.get("grns", [])]
            for g in d.get("grns", []):
                if "lines" in g:
                    self.grn_lines[g["grn_id"]] = [dict(l, grn_id=g["grn_id"]) for l in g["lines"]]
        elif tool == "grn_lines":
            if args.get("po_id") and not args.get("grn_ids") and self.grns is None and d.get("count", 0) >= 0:
                self.grns_via_lines = d.get("grn_ids", [])
            for gid in d.get("grn_ids", []):
                self.grn_lines.setdefault(gid, [])
            for l in d.get("lines", []):
                self.grn_lines.setdefault(l["grn_id"], [])
                if l not in self.grn_lines[l["grn_id"]]:
                    self.grn_lines[l["grn_id"]].append(l)

    def _grns(self) -> list[dict] | None:
        if self.grns is not None:
            return self.grns
        if self.grns_via_lines is not None:   # grn_lines(po_id=...) already listed every GRN of the PO
            return [{"grn_id": g} for g in self.grns_via_lines]
        return None

    def is_complete(self) -> bool:
        if self.po_checked and self.po is None:
            return True
        grns = self._grns()
        if self.po is None or self.po_lines is None or grns is None:
            return False
        return all(g["grn_id"] in self.grn_lines for g in grns)

    def missing(self) -> str:
        """Concrete next calls, so that small models can follow."""
        po = self.po_ref
        m = []
        if not self.po_checked or self.po_lines is None:
            m.append(f"call po_get(po_id=\"{po}\")")
        grns = self._grns()
        if grns is None:
            m.append(f"call grn_by_po(po_id=\"{po}\")")
        elif any(g["grn_id"] not in self.grn_lines for g in grns):
            m.append("call grn_lines(grn_ids=" + str([g["grn_id"] for g in grns if g["grn_id"] not in self.grn_lines]) + ")")
        return "; ".join(m) or "nothing"

    async def run(self, handoff: dict) -> AgentResult:
        inp = handoff["inputs"]
        po_ref = self.po_ref = inp.get("po_ref")
        if not po_ref:
            # Nothing to look up: the invoice prints no PO number, so no PO can be found.
            self.ctx.tracer.log(self.name, "final", status="ok", args={"po_found": False, "reason": "no PO reference on invoice"})
            return AgentResult(self.name, "ok", {"po_found": False, "grn_found": False, "po_id": None, "grn_ids": [],
                                                 "lines": [], "note": "The invoice does not show a PO number."})
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"PO printed on the invoice: {po_ref}\nInvoice vendor_id: {inp.get('vendor_id')}\n"
                                                f"Invoice lines: {j(inp.get('invoice_lines', []))}"}]
        cap = max(1, self.ctx.budget.remaining - inp.get("reserve_llm_calls", 2))
        await self.tool_loop(messages, cap, "match PO and GRN")
        if not self.is_complete():
            why = self.failures[-1] if self.failures else f"missing {self.missing()}"
            return AgentResult(self.name, "abstained", reason=f"Could not complete PO/GRN matching: {why}")
        po_found = self.po is not None
        grn_ids = [g["grn_id"] for g in (self._grns() or [])]
        data = {"po_found": po_found, "po_id": self.po["po_id"] if po_found else None,
                "grn_found": bool(grn_ids), "grn_ids": grn_ids, "lines": [], "notes": []}
        if po_found and self.po.get("vendor_id") != inp.get("vendor_id"):
            data["notes"].append(f"PO {self.po['po_id']} belongs to vendor {self.po.get('vendor_id')}, invoice is from {inp.get('vendor_id')}")
        if po_found:
            data["lines"] = self._match_lines(inp.get("invoice_lines", []))
        self.ctx.notes.put("po", self.po)
        self.ctx.notes.put("grns", grn_ids)
        self.ctx.notes.put("matched_lines", data["lines"])
        return AgentResult(self.name, "ok", data)

    def _match_lines(self, inv_lines: list[dict]) -> list[dict]:
        received: dict[int, float] = {}
        for lines in self.grn_lines.values():
            for l in lines:
                received[int(l["line_no"])] = received.get(int(l["line_no"]), 0.0) + float(l["qty_received"])
        po_by_no = {int(l["line_no"]): l for l in self.po_lines or []}
        used: set[int] = set()
        out = []
        for il in inv_lines:
            po_line = self._pick(il, po_by_no, used)
            if po_line:
                used.add(int(po_line["line_no"]))
            out.append({
                "line_no": il["line_no"], "item": il.get("item"),
                "invoiced_qty": il["qty"], "invoiced_unit_price": il["unit_price"],
                "po_line_no": int(po_line["line_no"]) if po_line else None,
                "po_item": po_line["item"] if po_line else None,
                "po_unit_price": float(po_line["unit_price_inr"]) if po_line else None,
                "received_qty": received.get(int(po_line["line_no"]), 0.0) if po_line else 0.0,
                "gst_rate_pct": il.get("gst_rate_pct"),
            })
        return out

    @staticmethod
    def _pick(il: dict, po_by_no: dict[int, dict], used: set[int]) -> dict | None:
        def sim(a, b):
            return difflib.SequenceMatcher(None, (a or "").lower(), (b or "").lower()).ratio()
        same = po_by_no.get(int(il["line_no"]))
        if same and int(same["line_no"]) not in used and (not il.get("item") or sim(il["item"], same["item"]) >= 0.6):
            return same
        best = max(((sim(il.get("item"), l["item"]), n, l) for n, l in po_by_no.items() if n not in used),
                   default=None, key=lambda x: x[0])
        if best and best[0] >= 0.6:
            return best[2]
        if same and int(same["line_no"]) not in used:
            return same
        return None
