"""Shared constants and helpers for Section B (dataset, training, prediction, evaluation).

Keeping the prompt and the JSON parsing in one place guarantees that the base model,
the fine-tuned model and the training data all use exactly the same format.
"""
from __future__ import annotations

import json
import re
from typing import Any

FIELDS = ["doc_type", "payment_mode", "vendor_name", "gstin", "invoice_date", "total_inr"]
DOC_TYPES = ["tax_invoice", "proforma_invoice", "credit_note", "debit_note",
             "delivery_challan", "bill_of_supply"]
PAYMENT_MODES = ["neft", "rtgs", "upi", "cheque", "cash", "credit"]

SYSTEM_PROMPT = (
    "You extract fields from the header of an Indian GST invoice. The text comes from a scan, "
    "so it may contain OCR errors and mixed Hindi and English labels.\n"
    "Return ONLY one JSON object with exactly these keys:\n"
    '  "doc_type": one of tax_invoice, proforma_invoice, credit_note, debit_note, '
    "delivery_challan, bill_of_supply\n"
    '  "payment_mode": one of neft, rtgs, upi, cheque, cash, credit\n'
    '  "vendor_name": the supplier (seller) name, not the buyer\n'
    '  "gstin": the supplier GSTIN, 15 characters, no spaces\n'
    '  "invoice_date": the document date as YYYY-MM-DD\n'
    '  "total_inr": the grand total payable as a number\n'
    "Use null for any field that is not in the text. Do not guess."
)


def build_messages(text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}]


def target_json(output: dict[str, Any]) -> str:
    """Canonical serialisation of a label (used as the training target)."""
    return json.dumps({k: output.get(k) for k in FIELDS}, ensure_ascii=False)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_model_output(raw: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse generated text into a dict. Returns (obj, strictly_valid_json).

    strictly_valid_json is True only if the whole answer (after removing an optional
    <think> block / code fence) is one JSON object. If that fails we still try to
    salvage the first {...} block so that one formatting slip does not lose every field.
    """
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj, False
                    except json.JSONDecodeError:
                        break
                    break
        start = text.find("{", start + 1)
    return None, False


def normalize_output(obj: dict[str, Any] | None) -> dict[str, Any]:
    """Coerce a (possibly messy) prediction into the 6-field schema."""
    out: dict[str, Any] = {k: None for k in FIELDS}
    if not obj:
        return out
    for k in FIELDS:
        v = obj.get(k)
        if v is None or (isinstance(v, str) and v.strip().lower() in {"", "null", "none", "n/a"}):
            continue
        if k == "total_inr":
            try:
                v = round(float(str(v).replace(",", "").replace("₹", "").strip()), 2)
            except ValueError:
                v = None
        elif k == "gstin":
            v = re.sub(r"[\s\-]", "", str(v)).upper()
        elif k in ("doc_type", "payment_mode"):
            v = str(v).strip().lower()
        else:
            v = str(v).strip()
        out[k] = v
    return out


# ---------------- GSTIN helpers (shared with the generator and validator) ----------------
GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_checksum(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        p = GST_CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        total += p // 36 + p % 36
    return GST_CHARS[(36 - total % 36) % 36]


GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def gstin_is_valid(g: str) -> bool:
    return bool(g) and bool(GSTIN_RE.match(g)) and gstin_checksum(g[:14]) == g[14]
