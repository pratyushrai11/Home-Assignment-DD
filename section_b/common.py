"""Shared prompt, output parsing and normalisation for train.py / predict.py / evaluate.py."""
from __future__ import annotations

import json
import re
from datetime import date

FIELDS = ("doc_type", "payment_mode", "vendor_name", "gstin", "invoice_date", "total_inr")
DOC_TYPES = ("tax_invoice", "proforma_invoice", "credit_note", "debit_note", "delivery_challan", "bill_of_supply")
PAY_MODES = ("neft", "rtgs", "upi", "cheque", "cash", "credit")

SYSTEM_PROMPT = (
    "You extract fields from the header of a scanned Indian GST document. The text has scan errors and may mix "
    "Hindi and English labels. Reply with ONLY a JSON object with exactly these keys:\n"
    '{"doc_type": one of "tax_invoice", "proforma_invoice", "credit_note", "debit_note", "delivery_challan", "bill_of_supply", '
    '"payment_mode": one of "neft", "rtgs", "upi", "cheque", "cash", "credit", '
    '"vendor_name": the supplier/seller name (not the buyer), '
    '"gstin": the supplier GSTIN (15 characters, no spaces; not the buyer GSTIN), '
    '"invoice_date": the date of this document as YYYY-MM-DD (not PO date, due date or an older invoice date), '
    '"total_inr": the grand total payable as a number}\n'
    "Use null for any field that is not in the text."
)


def build_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def target_json(output: dict) -> str:
    """Canonical, compact target string used for training."""
    return json.dumps({k: output.get(k) for k in FIELDS}, ensure_ascii=False)


def render_prompt(tokenizer, text: str) -> str:
    """Chat-formatted prompt ending where the assistant's answer starts. enable_thinking=False turns off
    Qwen3's thinking block; other templates ignore the flag."""
    return tokenizer.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def end_of_turn(tokenizer) -> str:
    vocab = tokenizer.get_vocab()
    for t in ("<|im_end|>", "<end_of_turn>", "<|eot_id|>"):
        if t in vocab:
            return t
    return tokenizer.eos_token or ""


# --------------------------------------------------------------------------- parsing
THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_json(text: str) -> dict | None:
    """First JSON object in the model output, or None (counts as invalid JSON)."""
    t = THINK.sub("", text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    return None


# --------------------------------------------------------------------------- normalisation
MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def _null(v):
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a", "na"))


def norm_doc_type(v):
    if _null(v):
        return None
    s = re.sub(r"[\s\-]+", "_", str(v).strip().lower())
    if s in DOC_TYPES:
        return s
    for key, lab in [("proforma", "proforma_invoice"), ("pro_forma", "proforma_invoice"), ("credit", "credit_note"),
                     ("debit", "debit_note"), ("challan", "delivery_challan"), ("supply", "bill_of_supply"),
                     ("tax_invoice", "tax_invoice"), ("invoice", "tax_invoice")]:
        if key in s:
            return lab
    return None


def norm_payment(v):
    if _null(v):
        return None
    s = str(v).strip().lower()
    for key, lab in [("neft", "neft"), ("rtgs", "rtgs"), ("upi", "upi"), ("cheque", "cheque"), ("check", "cheque"),
                     ("chq", "cheque"), ("cash", "cash"), ("credit", "credit")]:
        if key in s:
            return lab
    return None


def norm_gstin(v):
    if _null(v):
        return None
    return re.sub(r"[\s\-./]", "", str(v)).upper() or None


def norm_date(v):
    if _null(v):
        return None
    s = str(v).strip()
    try:
        return date.fromisoformat(s[:10]).isoformat()
    except ValueError:
        pass
    m = re.match(r"^(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{2,4})$", s)
    if m:
        d, mo, y = int(m[1]), int(m[2]), int(m[3])
        y += 2000 if y < 100 else 0
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            return None
    m = re.match(r"^(\d{1,2})[-/ ]([A-Za-z]{3})[A-Za-z]*[-/ ,]+(\d{4})$", s) or None
    if m and m[2].lower() in MONTHS:
        try:
            return date(int(m[3]), MONTHS[m[2].lower()], int(m[1])).isoformat()
        except ValueError:
            return None
    return None


def norm_amount(v):
    if _null(v) or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    s = re.sub(r"(?i)rs\.?|inr|₹|रु\.?|[,\s]", "", str(v))
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def norm_vendor(v):
    if _null(v):
        return None
    return re.sub(r"\s+", " ", str(v)).strip() or None


NORMALIZERS = {"doc_type": norm_doc_type, "payment_mode": norm_payment, "vendor_name": norm_vendor,
               "gstin": norm_gstin, "invoice_date": norm_date, "total_inr": norm_amount}


def normalize_output(obj: dict | None) -> dict:
    """Map a parsed model answer onto the exact output schema (unknown values -> null)."""
    obj = obj if isinstance(obj, dict) else {}
    return {k: NORMALIZERS[k](obj.get(k)) for k in FIELDS}
