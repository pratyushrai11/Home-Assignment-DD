"""MCP server `ap_rules`: GSTIN validation, line tolerance checks and exception classification (stdio)."""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from servers import rules
from servers.gstin import validate_gstin as _validate

server = MCPServer("ap_rules", instructions=(
    "Vridhi Components accounts-payable rules. Our GST state code is 27. Codes: " +
    "; ".join(f"{k} {v}" for k, v in rules.CODE_TEXT.items())))


@server.tool()
def validate_gstin(gstin: str) -> dict:
    """Validate a GSTIN: 15 characters, pattern, state code and mod-36 checksum. Returns valid,
    normalised gstin, its state_code and any problems."""
    return _validate(gstin)


@server.tool()
def check_line_tolerance(lines: list[dict[str, Any]], tolerance_pct: float = 2.0) -> dict:
    """Check each invoice line against its PO line and received quantity.
    Each line: {line_no, invoiced_qty, invoiced_unit_price, po_unit_price (null if not on PO),
    received_qty (sum over all GRNs), gst_rate_pct (optional)}. Flags E01 (price outside
    +/-tolerance_pct of PO price) and E02 (invoiced qty > received qty) per line and returns the
    payable quantity/price per line."""
    try:
        res = rules.check_lines(lines, tolerance_pct)
    except (ValueError, TypeError) as e:
        raise ToolError(str(e))
    for r in res:
        r.pop("_taxable_exact", None)
    return {"lines": res, "codes": sorted({c for r in res for c in r["codes"]})}


@server.tool()
def classify_exception(po_found: bool, grn_found: bool, lines: list[dict[str, Any]], tax_charged: str | None,
                       vendor_state_code: str, gstin_valid: bool | None = None, gstin: str | None = None,
                       duplicate_count: int = 1, vendor_blocked: bool = False) -> dict:
    """Apply all AP rules to one invoice and return exception_codes (E01-E07), hold flag,
    match_status (matched / partial / not_matched), required tax_type (CGST_SGST or IGST) and
    payable_amount_inr. lines use the same fields as check_line_tolerance and need gst_rate_pct.
    tax_charged is what the invoice charges (CGST_SGST or IGST). duplicate_count is how many
    register entries share this vendor + invoice number + FY. Give gstin_valid, or the supplier gstin
    (then it is validated here with the same check as validate_gstin)."""
    if gstin_valid is None:
        if gstin is None:
            raise ToolError("give gstin_valid or gstin")
        gstin_valid = _validate(gstin)["valid"]
    try:
        return rules.classify(po_found=po_found, grn_found=grn_found, lines=lines or [], tax_charged=tax_charged,
                              vendor_state_code=vendor_state_code, gstin_valid=gstin_valid,
                              duplicate_count=duplicate_count, vendor_blocked=vendor_blocked)
    except (ValueError, TypeError) as e:
        raise ToolError(str(e))


if __name__ == "__main__":
    server.run("stdio")
