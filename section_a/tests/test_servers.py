"""Start each MCP server over stdio (as the app does) and call every tool."""
import json
import os
import sys
from pathlib import Path

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent


async def call(server: str, tool: str, args: dict):
    p = StdioServerParameters(command=sys.executable, args=["-m", f"servers.{server}"], cwd=str(ROOT),
                              env={"DATA_DB": str(ROOT / "data/erp.db"), "DOCS_DIR": str(ROOT / "data/docs"),
                                   "PYTHONPATH": str(ROOT)})
    with open(os.devnull, "w") as devnull:
        async with stdio_client(p, errlog=devnull) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                res = await s.call_tool(tool, args)
                text = res.content[0].text if res.content else ""
                return names, res.is_error, (json.loads(text) if not res.is_error else text)


def run(*a):
    return anyio.run(call, *a)


def test_invoice_store_tools():
    names, err, out = run("invoice_store", "invoice_get_text", {"invoice_id": "inv-0001"})
    assert names == {"invoice_list", "invoice_get_text", "vendor_search"}
    assert not err and out["doc_found"] and out["record"]["vendor_id"] == "V003" and "PO-2026-0001" in out["text"]
    assert out["vendor"]["vendor_id"] == "V003" and out["duplicate_count"] == 1
    _, _, out = run("invoice_store", "invoice_get_text", {"invoice_id": "INV-0014"})
    assert out["duplicate_count"] == 2 and set(out["duplicates"]) == {"INV-0013", "INV-0014"}
    _, _, out = run("invoice_store", "invoice_get_text", {"invoice_id": "rpi/26-27/417"})   # an invoice *number*, 2 matches
    assert out["found_in_register"] is False and len(out["candidates"]) == 2
    _, err, out = run("invoice_store", "invoice_get_text", {"invoice_id": "INV-9999"})
    assert not err and out["found_in_register"] is False and out["text"] is None
    _, err, out = run("invoice_store", "vendor_search", {"query": "Ganesh"})
    assert {v["vendor_id"] for v in out["vendors"]} == {"V001", "V002"}
    _, err, out = run("invoice_store", "invoice_list", {"vendor_id": "V014", "invoice_no": "rpi / 26-27/417 ", "fy": "2026-27"})
    assert out["count"] == 2


def test_erp_db_tools():
    names, err, out = run("erp_db", "po_get", {"po_id": "PO-2O26-0001"})  # OCR 'O' for zero
    assert names == {"po_get", "po_lines", "grn_by_po", "grn_lines"}
    assert out["found"] and out["po"]["vendor_id"] == "V003" and len(out["lines"]) == 3
    _, _, out = run("erp_db", "grn_by_po", {"po_id": "PO-2026-0014"})
    assert out["count"] == 2 and all(g["lines"] for g in out["grns"])
    _, _, out = run("erp_db", "grn_lines", {"grn_ids": ["GRN-2026-0013", "GRN-2026-0014"]})
    assert out["count"] >= 2
    _, err, out = run("erp_db", "po_get", {"po_id": ""})
    assert err


def test_ap_rules_tools():
    names, err, out = run("ap_rules", "validate_gstin", {"gstin": "27AAPFU0939F1ZV"})
    assert names == {"validate_gstin", "check_line_tolerance", "classify_exception"} and out["valid"]
    _, err, out = run("ap_rules", "classify_exception", {
        "po_found": True, "grn_found": True, "tax_charged": "IGST", "vendor_state_code": "27", "gstin_valid": True,
        "lines": [{"line_no": 1, "invoiced_qty": 10, "invoiced_unit_price": 50, "po_unit_price": 50,
                   "received_qty": 10, "gst_rate_pct": 18}]})
    assert out["exception_codes"] == ["E04"] and out["payable_amount_inr"] == 590.0
    _, err, out = run("ap_rules", "check_line_tolerance", {"lines": [{"line_no": 1}]})
    assert err  # missing fields -> tool error, not a crash
