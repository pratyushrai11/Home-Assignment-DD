"""extractor_agent: finds the invoice (invoice_store tools) and reads its fields and lines."""
from __future__ import annotations

from app.agents.base import AgentAbstain, BaseAgent, j
from app.agents.signals import ALLOWED_GST_RATES, gstin_candidates, po_ref_candidates, tax_signals, to_num
from app.mcp_hub import ToolOutcome
from app.notes import AgentResult
from servers.common import loose, norm_id
from servers.gstin import normalize_gstin

LOCATE_SYSTEM = """ROLE: extractor_agent/locate
You are extractor_agent in the accounts-payable team of Vridhi Components (an auto-parts maker).
Use the invoice_store tools to find the invoice the request is about.
- If you know the invoice ID (or only its invoice number), call invoice_get_text with it. That one call
  returns the scanned text, the register record, the vendor master record and the duplicate count.
- If you only know a vendor name, call vendor_search with the name, then invoice_list with the
  vendor_id (and invoice_no if given), then invoice_get_text for the invoice you found.
- If the request contains the scanned invoice itself, use vendor_search with its GSTIN or name and
  invoice_list with its invoice_no to find the invoice_id.
Never invent IDs: use only IDs from the request or from tool results. vendor_search takes a vendor
name, vendor_id or GSTIN, never an invoice ID.
If the request names a vendor but several vendors match, or the vendor has several invoices and the
request does not say which one, do not guess: reply {"done": true, "status": "need_clarification",
"message": "<a question that lists the options>"}.
If the invoice does not exist, reply {"done": true, "status": "not_found", "message": "<why>"}."""

EXTRACT_SYSTEM = """ROLE: extractor_agent/extract
You read messy scanned Indian GST supplier invoices. Labels may be English or Hindi (e.g. बीजक सं. =
invoice no, दिनांक = date, क्रय आदेश = purchase order, मात्रा = qty, दर = rate, राशि = amount) and the scan
has errors (0/O, 1/l, 5/S, stray characters). Reply with ONLY one JSON object:
{"vendor_name": str|null, "gstin": str|null, "invoice_no": str|null, "invoice_date": "YYYY-MM-DD"|null,
 "po_ref": str|null, "tax_charged": "CGST_SGST"|"IGST"|null, "gst_rate_pct": number|null,
 "lines": [{"line_no": int, "item": str, "qty": number, "unit_price": number, "amount": number|null,
            "gst_rate_pct": number|null}],
 "subtotal": number|null, "total": number|null}
Rules: gstin = the SUPPLIER's GSTIN (not the buyer Vridhi Components'). Numbers without commas or
currency signs. gst_rate_pct = total GST % (CGST% + SGST%, or IGST%), e.g. CGST 9% + SGST 9% -> 18.
tax_charged = "IGST" if IGST is charged, "CGST_SGST" if CGST and SGST are charged. Copy po_ref and
invoice_no exactly as printed. Use null for anything not in the text. If no line items can be read,
return "lines": []."""


class ExtractorAgent(BaseAgent):
    name = "extractor_agent"
    server = "invoice_store"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.record: dict | None = None
        self.text: str | None = None
        self.text_from_request = False
        self.lookups: dict[str, dict] = {}       # invoice_id -> invoice_get_text result
        self.vendor_candidates: list[dict] = []
        self.vendor: dict | None = None
        self.dup_count: int | None = None
        self.listed: list[dict] = []
        self.failures: list[str] = []
        self.fields: dict | None = None

    # ---------------------------------------------------------------- evidence
    def observe(self, tool: str, args: dict, out: ToolOutcome) -> None:
        if not out.ok:
            self.failures.append(out.error or f"{tool} failed")
            return
        d = out.data if isinstance(out.data, dict) else {}
        if tool == "invoice_get_text":
            self.lookups[norm_id(args.get("invoice_id"))] = d
            if d.get("candidates"):
                self.listed = d["candidates"]
            if d.get("found_in_register") and d.get("record"):
                if self.record is None or self.record["invoice_id"] == d["record"]["invoice_id"]:
                    self.record = d["record"]
                    if d.get("doc_found") and not self.text_from_request:
                        self.text = d.get("text")
                    v = d.get("vendor")
                    if v and v.get("vendor_id") == self.record.get("vendor_id"):
                        self.vendor = {k: v[k] for k in ("vendor_id", "name", "gstin", "state_code", "blocked") if k in v}
                    if d.get("duplicate_count"):
                        self.dup_count = int(d["duplicate_count"])
        elif tool == "vendor_search":
            self.vendor_candidates = d.get("vendors", []) or []
        elif tool == "invoice_list":
            invs = d.get("invoices", []) or []
            self.listed = invs
            if self.record is None and len(invs) == 1 and (args.get("invoice_id") or args.get("invoice_no")):
                self.record = invs[0]
            if self.record and (args.get("invoice_no") or (args.get("vendor_id") and len(args) <= 3)):
                r = self.record
                self.dup_count = sum(1 for x in invs if x["vendor_id"] == r["vendor_id"] and x["fy"] == r["fy"]
                                     and loose(x["invoice_no"]) == loose(r["invoice_no"]))
        if self.record and self.vendor is None:
            for v in self.vendor_candidates:
                if v.get("vendor_id") == self.record.get("vendor_id"):
                    self.vendor = {k: v[k] for k in ("vendor_id", "name", "gstin", "state_code", "blocked") if k in v}

    def is_complete(self) -> bool:
        return bool(self.record and self.text and self.vendor and self.dup_count)

    def missing(self) -> str:
        """What is still needed, written as the concrete next call(s) so that small models can follow."""
        r = self.record
        if r and not self.text and not self.text_from_request:
            return f"the invoice document: call invoice_get_text(invoice_id=\"{r['invoice_id']}\")"
        if r and (not self.vendor or not self.dup_count):
            return (f"the vendor record and duplicate check: call invoice_get_text(invoice_id=\"{r['invoice_id']}\") "
                    f"(it returns both)")
        if self.vendor_candidates and len(self.vendor_candidates) == 1:
            v = self.vendor_candidates[0]
            return f"the invoice of vendor {v['vendor_id']}: call invoice_list(vendor_id=\"{v['vendor_id']}\")"
        if len(self.listed) == 1:
            return f"the invoice document: call invoice_get_text(invoice_id=\"{self.listed[0]['invoice_id']}\")"
        return "the invoice: call invoice_get_text with the invoice ID or number, or vendor_search with the vendor name"

    # ---------------------------------------------------------------- run
    async def run(self, handoff: dict) -> AgentResult:
        inputs = handoff["inputs"]
        hints = inputs.get("hints", {})
        req = inputs["request_text"]
        if hints.get("contains_invoice_text"):
            self.text, self.text_from_request = req, True
        reserve = inputs.get("reserve_llm_calls", 4)

        # 1) With pasted invoice text, read it first so the lookup can use its invoice no / GSTIN.
        if self.text_from_request:
            self.fields = await self._extract(reserve)
            hints = dict(hints, invoice_no=hints.get("invoice_no") or self.fields.get("invoice_no"),
                         gstin_on_invoice=self.fields.get("gstin"), vendor=hints.get("vendor") or self.fields.get("vendor_name"))

        # 2) Locate the invoice and collect evidence with invoice_store tools.
        user = f"Request:\n{req if not self.text_from_request else '(the request contains the scanned invoice shown to you earlier)'}\n\n" \
               f"Hints from the orchestrator: {j({k: v for k, v in hints.items() if v})}"
        messages = [{"role": "system", "content": LOCATE_SYSTEM}, {"role": "user", "content": user}]
        cap = max(1, self.ctx.budget.remaining - reserve - (0 if self.fields else 1))
        last = await self.tool_loop(messages, cap, "locate invoice")
        if not self.is_complete():
            return self._not_located(last, hints)
        self.ctx.notes.put("invoice_record", self.record)
        self.ctx.notes.put("vendor", self.vendor)
        self.ctx.notes.put("duplicate_count", self.dup_count)

        # 3) Read the fields (one LLM call) unless done already, then verify them against the text.
        if self.fields is None:
            self.fields = await self._extract(reserve)
        fields, corrections = self._verify(self.fields)
        self.ctx.notes.put("extraction", fields)
        self.ctx.notes.put("extraction_corrections", corrections)
        data = {"invoice": self.record, "vendor": self.vendor, "duplicate_count": self.dup_count,
                "fields": fields, "corrections": corrections, "text_source": "request" if self.text_from_request else "invoice_store"}
        return AgentResult(self.name, "ok", data)

    def _not_located(self, last, hints) -> AgentResult:
        said = (last.data or {}) if last else {}
        if self.record:   # the invoice is known: a clarification request from the model is not justified
            said = {}
            d = next((x for x in self.lookups.values() if x.get("record")), None)
            if d is not None and not d.get("doc_found") and not self.text_from_request:
                return AgentResult(self.name, "abstained",
                                   reason=f"Invoice {self.record['invoice_id']} is in the register but no scanned document was found for it.")
            return AgentResult(self.name, "abstained",
                               reason=f"Found invoice {self.record['invoice_id']} but could not complete the checks: missing {self.missing()}.")
        hint_ids = {norm_id(hints.get("invoice_id"))} if hints.get("invoice_id") else set()
        for iid, d in self.lookups.items():
            if hint_ids and iid not in hint_ids:
                continue
            if not d.get("found_in_register") and not self.record:
                return AgentResult(self.name, "abstained", reason=f"Invoice {iid} is not in the invoice register.")
            if d.get("found_in_register") and not d.get("doc_found"):
                return AgentResult(self.name, "abstained",
                                   reason=f"Invoice {d['record']['invoice_id']} is in the register but no scanned document was found for it.")
        if self.failures and not self.record:
            return AgentResult(self.name, "abstained", reason=f"Could not read the invoice store: {self.failures[-1]}")
        named = {v["vendor_id"]: v["name"] for v in self.vendor_candidates}
        if said.get("status") == "need_clarification" or (len(named) > 1 and not self.record) or \
                (not self.record and len(self.listed) > 1):
            q = said.get("message") or ""
            if len(named) > 1 and not self.record:
                opts = "; ".join(f"{n} ({vid})" for vid, n in named.items())
                q = q or f"Several vendors match: {opts}. Which vendor and which invoice number do you mean?"
            elif len(self.listed) > 1:
                opts = "; ".join(f"{i['invoice_id']} (no. {i['invoice_no']}, FY {i['fy']})" for i in self.listed[:10])
                q = q or f"This vendor has several invoices: {opts}. Which one should I process?"
            return AgentResult(self.name, "needs_clarification", question=q or "Which invoice do you mean?",
                               data={"vendor_candidates": self.vendor_candidates, "invoices": self.listed[:10]})
        if said.get("status") == "not_found":
            return AgentResult(self.name, "abstained", reason=said.get("message") or "Invoice not found.")
        if self.record and self.text and not (self.vendor and self.dup_count):
            return AgentResult(self.name, "abstained",
                               reason=f"Found invoice {self.record['invoice_id']} but could not complete the checks: missing {self.missing()}.")
        if not self.vendor_candidates and hints.get("vendor") and not self.record:
            return AgentResult(self.name, "abstained", reason=f"No vendor matches '{hints.get('vendor')}' and no invoice was identified.")
        return AgentResult(self.name, "abstained", reason=f"Could not identify the invoice from the request (missing {self.missing()}).")

    async def _extract(self, reserve: int) -> dict:
        if self.ctx.budget.remaining < 1:
            raise AgentAbstain("not enough LLM budget left to read the invoice")
        msgs = [{"role": "system", "content": EXTRACT_SYSTEM},
                {"role": "user", "content": f"Invoice text:\n<<<\n{self.text}\n>>>"}]
        reply = await self.ctx.llm_call(self.name, "extract fields", msgs, max_tokens=2000)
        fields = reply.data or {}
        lines = [l for l in (fields.get("lines") or []) if isinstance(l, dict)
                 and to_num(l.get("qty")) and to_num(l.get("unit_price"))]
        bad = [l for l in lines if to_num(l.get("amount")) and
               abs(to_num(l["qty"]) * to_num(l["unit_price"]) - to_num(l["amount"])) > max(1.0, 0.01 * to_num(l["amount"]))]
        if bad and self.ctx.budget.remaining > reserve:
            msgs += [{"role": "assistant", "content": reply.content},
                     {"role": "user", "content": "These lines do not add up (qty x unit_price != amount): "
                      + j([{k: l.get(k) for k in ('line_no', 'qty', 'unit_price', 'amount')} for l in bad])
                      + ". Re-read them from the text and return the full corrected JSON."}]
            reply2 = await self.ctx.llm_call(self.name, "repair extraction", msgs, max_tokens=2000)
            if reply2.data and reply2.data.get("lines"):
                fields = reply2.data
        if not fields:
            raise AgentAbstain("the model did not return readable invoice fields")
        return fields

    def _verify(self, f: dict) -> tuple[dict, list[str]]:
        """Clean numbers and cross-check model output against simple text signals."""
        corr: list[str] = []
        text = self.text or ""
        sig = tax_signals(text)
        out = dict(f)
        lines = []
        for i, l in enumerate(f.get("lines") or []):
            if not isinstance(l, dict):
                continue
            q, p = to_num(l.get("qty")), to_num(l.get("unit_price"))
            if not q or not p:
                continue
            ln = to_num(l.get("line_no"))
            lines.append({"line_no": int(ln) if ln else i + 1, "item": str(l.get("item") or "").strip(), "qty": q,
                          "unit_price": p, "amount": to_num(l.get("amount")), "gst_rate_pct": to_num(l.get("gst_rate_pct"))})
        if not lines:
            raise AgentAbstain("no line items could be read from the invoice text (scan unreadable)")
        # tax type actually charged
        if sig["tax_charged"] and f.get("tax_charged") != sig["tax_charged"]:
            corr.append(f"tax_charged {f.get('tax_charged')} -> {sig['tax_charged']} (text shows only {sig['tax_charged']})")
            out["tax_charged"] = sig["tax_charged"]
        tax = out.get("tax_charged")
        # GST rate per line
        header = to_num(f.get("gst_rate_pct"))
        if header is not None and tax == "CGST_SGST" and header in sig["cgst_rates"] and 2 * header in ALLOWED_GST_RATES:
            corr.append(f"header gst_rate_pct {header} looked like the CGST half -> {2 * header}")
            header = 2 * header
        if header is None and len(sig["header_rates"]) == 1:
            header = sig["header_rates"][0]
        for l in lines:
            r = l["gst_rate_pct"]
            if r is not None and tax == "CGST_SGST" and r in sig["cgst_rates"] and 2 * r in sig["header_rates"] and r not in sig["header_rates"]:
                corr.append(f"line {l['line_no']} gst_rate_pct {r} -> {2 * r} (CGST half)")
                l["gst_rate_pct"] = r = 2 * r
            if r is None and header is not None:
                l["gst_rate_pct"] = header
        out["lines"] = lines
        # supplier GSTIN: prefer the vendor-master GSTIN when it is printed on the invoice
        cands = gstin_candidates(text)
        g = normalize_gstin(f.get("gstin"))
        master = normalize_gstin((self.vendor or {}).get("gstin"))
        if master and master in cands and g != master:
            corr.append(f"gstin {g or None} -> {master} (supplier GSTIN printed on invoice)")
            g = master
        if not g:
            others = [c for c in cands if c != master]
            g = master if master in cands else (others[0] if len(others) == 1 else master)
            corr.append(f"gstin missing in extraction -> {g}")
        out["gstin"] = g
        # PO reference
        po = norm_id(f.get("po_ref")) if f.get("po_ref") else None
        if not po:
            c = po_ref_candidates(text)
            if len(c) == 1:
                po = c[0]
                corr.append(f"po_ref null -> {po} (found after PO label)")
        out["po_ref"] = po
        return out, corr
