"""Vridhi Components AP rules (pure functions; the ap_rules MCP server wraps these).

E01 unit price outside +/-2% of PO price      E02 invoiced qty > received qty
E03 no GRN found (also when the PO is missing) E04 wrong tax type for supplier state
E05 invalid GSTIN                             E06 duplicate invoice no. (vendor + FY)
E07 blocked vendor
Hold (pay 0) if any of E03, E05, E06, E07. Otherwise per line:
  min(invoiced qty, received qty) x min(invoiced price, PO price) x (1 + GST rate).
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

OUR_STATE_CODE = "27"
HOLD_CODES = {"E03", "E05", "E06", "E07"}
CODE_TEXT = {
    "E01": "unit price differs from PO price by more than 2%",
    "E02": "invoiced quantity is more than quantity received",
    "E03": "no goods receipt (GRN) found for the purchase order",
    "E04": "wrong GST type for the supplier's state",
    "E05": "supplier GSTIN is invalid",
    "E06": "same invoice number already submitted by this vendor in this financial year",
    "E07": "vendor is blocked",
}


def D(x) -> Decimal | None:
    if x is None or x == "":
        return None
    try:
        return Decimal(str(x).replace(",", "").replace("₹", "").strip())
    except InvalidOperation:
        raise ValueError(f"not a number: {x!r}")


def q2(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def required_tax_type(vendor_state_code: str | int | None) -> str | None:
    if vendor_state_code is None or str(vendor_state_code).strip() == "":
        return None
    return "CGST_SGST" if f"{int(str(vendor_state_code).strip()):02d}" == OUR_STATE_CODE else "IGST"


def normalize_tax_type(raw: str | None) -> str | None:
    if not raw:
        return None
    t = str(raw).upper().replace("+", "_").replace(" ", "_").replace("/", "_")
    if "IGST" in t:
        return "IGST"
    if "CGST" in t or "SGST" in t or "UTGST" in t:
        return "CGST_SGST"
    return None


def check_lines(lines: list[dict], tolerance_pct: float = 2.0) -> list[dict]:
    """Per-line E01/E02 check and payable base. Each line dict needs:
    line_no, invoiced_qty, invoiced_unit_price, po_unit_price (None if not on PO), received_qty;
    optional gst_rate_pct."""
    tol = D(tolerance_pct) / Decimal(100)
    out = []
    for ln in lines:
        inv_q, inv_p = D(ln.get("invoiced_qty")), D(ln.get("invoiced_unit_price"))
        if inv_q is None or inv_p is None:
            raise ValueError(f"line {ln.get('line_no')}: invoiced_qty and invoiced_unit_price are required")
        po_p, rec = D(ln.get("po_unit_price")), D(ln.get("received_qty")) or Decimal(0)
        codes = []
        if po_p is None:
            codes += ["E01", "E02"]
            pay_q, pay_p, price_dev = Decimal(0), Decimal(0), None
        else:
            price_dev = (inv_p - po_p) / po_p * 100 if po_p else None
            if abs(inv_p - po_p) > po_p * tol:
                codes.append("E01")
            if inv_q > rec:
                codes.append("E02")
            pay_q, pay_p = min(inv_q, rec), min(inv_p, po_p)
        taxable = pay_q * pay_p
        rate = D(ln.get("gst_rate_pct"))
        row = {
            "line_no": ln.get("line_no"),
            "codes": codes,
            "price_ok": "E01" not in codes,
            "qty_ok": "E02" not in codes,
            "price_deviation_pct": None if price_dev is None else float(round(price_dev, 3)),
            "payable_qty": float(pay_q),
            "payable_unit_price": float(pay_p),
            "taxable_value": float(q2(taxable)),
        }
        if rate is not None:
            row["gst_rate_pct"] = float(rate)
            row["line_payable_with_gst"] = float(q2(taxable * (1 + rate / 100)))
        row["_taxable_exact"] = taxable
        out.append(row)
    return out


def classify(*, po_found: bool, grn_found: bool, lines: list[dict], tax_charged: str | None,
             vendor_state_code, gstin_valid: bool, duplicate_count: int = 1,
             vendor_blocked: bool = False, tolerance_pct: float = 2.0) -> dict:
    codes: set[str] = set()
    reasons: list[str] = []
    line_results: list[dict] = []
    if not po_found or not grn_found:
        codes.add("E03")
        reasons.append("E03: " + ("purchase order not found" if not po_found else CODE_TEXT["E03"]))
    else:
        line_results = check_lines(lines, tolerance_pct)
        for r in line_results:
            for c in r["codes"]:
                codes.add(c)
                reasons.append(f"{c} on line {r['line_no']}: {CODE_TEXT[c]}")
    req = required_tax_type(vendor_state_code)
    charged = normalize_tax_type(tax_charged)
    if req and charged and req != charged:
        codes.add("E04")
        reasons.append(f"E04: supplier state {vendor_state_code} requires {req} but invoice charges {charged}")
    if not gstin_valid:
        codes.add("E05")
        reasons.append("E05: " + CODE_TEXT["E05"])
    if int(duplicate_count or 0) > 1:
        codes.add("E06")
        reasons.append(f"E06: invoice number appears {int(duplicate_count)} times for this vendor in this FY")
    if vendor_blocked:
        codes.add("E07")
        reasons.append("E07: " + CODE_TEXT["E07"])

    hold = bool(codes & HOLD_CODES)
    payable = Decimal(0)
    missing_rate = []
    if not hold:
        for r in line_results:
            rate = r.get("gst_rate_pct")
            if rate is None:
                missing_rate.append(r["line_no"])
                continue
            payable += r["_taxable_exact"] * (1 + D(rate) / 100)
    if "E03" in codes:
        match_status = "not_matched"
    elif codes & {"E01", "E02"}:
        match_status = "partial"
    else:
        match_status = "matched"
    for r in line_results:
        r.pop("_taxable_exact", None)
    result = {
        "exception_codes": sorted(codes),
        "hold": hold,
        "match_status": match_status,
        "tax_type": req,
        "tax_type_charged": charged,
        "payable_amount_inr": float(q2(payable)),
        "reasons": reasons,
        "lines": line_results,
    }
    if missing_rate and not hold:
        result["error"] = f"gst_rate_pct missing for lines {missing_rate}; payable cannot be computed"
    return result
