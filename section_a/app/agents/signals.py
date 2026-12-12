"""Deterministic text checks used to *verify* the LLM's extraction (never to replace tool choice)."""
from __future__ import annotations

import re

from servers.common import norm_id
from servers.gstin import normalize_gstin

ALLOWED_GST_RATES = {0.0, 0.1, 0.25, 1.0, 1.5, 3.0, 5.0, 6.0, 7.5, 12.0, 18.0, 28.0, 40.0}
GSTIN_FIND = re.compile(r"\b([0-9]{2}\s?[A-Z0-9]{5}\s?[0-9O]{4}\s?[A-Z0-9]{4})\b", re.I)


def tax_signals(text: str) -> dict:
    """Which GST heads appear with a percentage/amount, and the rates printed for them."""
    t = text.upper().replace("0F", "OF")
    igst = re.findall(r"IGST[^\n%]{0,20}?(\d{1,2}(?:\.\d+)?)\s*%", t)
    cgst = re.findall(r"CGST[^\n%]{0,20}?(\d{1,2}(?:\.\d+)?)\s*%", t)
    sgst = re.findall(r"(?:SGST|UTGST)[^\n%]{0,20}?(\d{1,2}(?:\.\d+)?)\s*%", t)
    has_igst = bool(igst) or bool(re.search(r"IGST\s*[:=]?\s*(?:RS\.?|₹|INR)?\s*[1-9][\d,]*\.?\d*", t))
    has_cgst = bool(cgst) or bool(re.search(r"CGST\s*[:=]?\s*(?:RS\.?|₹|INR)?\s*[1-9][\d,]*\.?\d*", t))
    charged = None
    if has_igst and not has_cgst:
        charged = "IGST"
    elif has_cgst and not has_igst:
        charged = "CGST_SGST"
    rates = sorted({float(r) for r in igst} | {2 * float(r) for r in cgst})
    return {"tax_charged": charged, "header_rates": rates, "cgst_rates": sorted({float(r) for r in cgst})}


def gstin_candidates(text: str) -> list[str]:
    out = []
    for m in GSTIN_FIND.findall(text.upper()):
        g = normalize_gstin(m)
        if len(g) == 15 and g not in out:
            out.append(g)
    return out


def po_ref_candidates(text: str) -> list[str]:
    pats = [r"(?:P\.?\s?O\.?\s*(?:NO|NUMBER|REF)?\.?|ORDER\s*REF|PURCHASE\s*ORDER(?:\s*NO)?|क्रय आदेश(?:\s*सं\.?)?)[^\n:#]{0,12}[:#]\s*([A-Z0-9][A-Z0-9\-/]{3,})"]
    out = []
    for p in pats:
        for m in re.findall(p, text.upper()):
            v = norm_id(m)
            if any(ch.isdigit() for ch in v) and v not in out:
                out.append(v)
    return out


def to_num(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).upper().replace("RS.", "").replace("RS", "").replace("₹", "").replace("INR", "")
    s = s.replace(",", "").replace(" ", "").replace("O", "0").rstrip("%")
    try:
        return float(s)
    except ValueError:
        return None
