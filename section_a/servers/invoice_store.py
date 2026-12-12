"""MCP server `invoice_store`: invoice register, scanned invoice texts and vendor master (stdio)."""
from __future__ import annotations

import difflib
import re

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from servers.common import connect, docs_dir, loose, norm_id, rows

server = MCPServer("invoice_store", instructions=(
    "Supplier invoice register (invoices table), scanned invoice texts (<invoice_id>.txt) and vendor master."))


@server.tool()
def invoice_list(invoice_id: str | None = None, vendor_id: str | None = None, invoice_no: str | None = None,
                 fy: str | None = None, status: str | None = None, limit: int = 50) -> dict:
    """List invoices from the register, filtered by any of invoice_id, vendor_id, invoice_no
    (matching ignores spaces/punctuation/case), fy (e.g. 2026-27) and status. Use it to find an
    invoice's record, all invoices of a vendor, or to count how many times a vendor used the same
    invoice number in one financial year (duplicate check)."""
    if not any([invoice_id, vendor_id, invoice_no, fy, status]):
        raise ToolError("give at least one filter: invoice_id, vendor_id, invoice_no, fy or status")
    with connect() as con:
        sql, args = "SELECT invoice_id, vendor_id, invoice_no, fy, status FROM invoices WHERE 1=1", []
        if invoice_id:
            sql += " AND UPPER(invoice_id)=?"; args.append(norm_id(invoice_id))
        if vendor_id:
            sql += " AND UPPER(vendor_id)=?"; args.append(norm_id(vendor_id))
        if fy:
            sql += " AND fy=?"; args.append(str(fy).strip())
        if status:
            sql += " AND LOWER(status)=?"; args.append(str(status).strip().lower())
        found = rows(con, sql + " ORDER BY invoice_id", tuple(args))
    if invoice_no:
        key = loose(invoice_no)
        found = [r for r in found if loose(r["invoice_no"]) == key]
    return {"count": len(found), "invoices": found[: max(1, min(int(limit), 200))]}


@server.tool()
def invoice_get_text(invoice_id: str) -> dict:
    """Everything about one invoice in one call: the scanned text (file <invoice_id>.txt), the register
    record (vendor_id, invoice_no, fy, status), the vendor master record (name, gstin, state_code, blocked)
    and duplicate_count (register entries with the same vendor + invoice number + FY, this one included).
    If no invoice has this id, the value is also tried as an invoice *number*. text is null when no
    scanned document exists."""
    iid = norm_id(invoice_id)
    if not iid:
        raise ToolError("invoice_id is required")
    with connect() as con:
        rec = rows(con, "SELECT invoice_id, vendor_id, invoice_no, fy, status FROM invoices WHERE UPPER(invoice_id)=?", (iid,))
        matched_by = "invoice_id"
        if not rec:
            key = loose(invoice_id)
            cands = [r for r in rows(con, "SELECT invoice_id, vendor_id, invoice_no, fy, status FROM invoices")
                     if key and loose(r["invoice_no"]) == key]
            if len(cands) > 1:
                return {"invoice_id": iid, "found_in_register": False, "record": None, "doc_found": False, "text": None,
                        "candidates": cands, "note": "several invoices have this invoice number; give the invoice_id"}
            rec, matched_by = cands, "invoice_no"
        if not rec:
            return {"invoice_id": iid, "found_in_register": False, "record": None, "doc_found": False, "text": None}
        r = rec[0]
        vendor = rows(con, "SELECT vendor_id, name, gstin, state_code, blocked FROM vendors WHERE vendor_id=?", (r["vendor_id"],))
        same = [x for x in rows(con, "SELECT invoice_id, vendor_id, invoice_no, fy FROM invoices WHERE vendor_id=? AND fy=?",
                                (r["vendor_id"], r["fy"])) if loose(x["invoice_no"]) == loose(r["invoice_no"])]
    path = docs_dir() / f"{r['invoice_id']}.txt"
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else None
    return {"invoice_id": r["invoice_id"], "matched_by": matched_by, "found_in_register": True, "record": r,
            "vendor": vendor[0] if vendor else None, "duplicate_count": len(same),
            "duplicates": [x["invoice_id"] for x in same], "doc_found": text is not None, "text": text}


@server.tool()
def vendor_search(query: str, limit: int = 10) -> dict:
    """Search the vendor master by vendor_id, GSTIN or (part of) the vendor name. Returns
    vendor_id, name, gstin, state_code and blocked (1 = blocked) for each match, best first."""
    q = (query or "").strip()
    if not q:
        raise ToolError("query is empty")
    with connect() as con:
        allv = rows(con, "SELECT vendor_id, name, gstin, state_code, blocked FROM vendors")
    qn, ql = norm_id(q), q.lower()
    exact = [v for v in allv if norm_id(v["vendor_id"]) == qn or loose(v["gstin"]) == loose(q)]
    if exact:
        return {"count": len(exact), "vendors": exact, "match": "exact"}
    tokens = [t for t in re.findall(r"[a-z0-9]+", ql) if len(t) > 2 and t not in {"the", "pvt", "ltd", "and", "co"}]
    scored = []
    for v in allv:
        name = v["name"].lower()
        if ql in name:
            score = 1.0
        elif tokens and all(t in name for t in tokens):
            score = 0.9
        else:
            score = difflib.SequenceMatcher(None, ql, name).ratio()
            words = re.findall(r"[a-z0-9]+", name)
            hits = sum(1 for t in tokens if any(difflib.SequenceMatcher(None, t, w).ratio() > 0.85 for w in words))
            if tokens:
                score = max(score, 0.8 * hits / len(tokens))
        if score >= 0.6:
            scored.append((score, v))
    scored.sort(key=lambda x: -x[0])
    out = [dict(v, score=round(s, 2)) for s, v in scored[: max(1, min(int(limit), 50))]]
    return {"count": len(out), "vendors": out, "match": "fuzzy"}


if __name__ == "__main__":
    server.run("stdio")
