"""Dataset format checks + unit tests for parsing, normalisation and metrics."""
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import DOC_TYPES, FIELDS, PAY_MODES, normalize_output, parse_json  # noqa: E402
from evaluate import score  # noqa: E402


def rows(split):
    return [json.loads(l) for l in (ROOT / "data" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_split_sizes_and_schema():
    sizes = {s: len(rows(s)) for s in ("train", "val", "test")}
    assert sizes["train"] >= 1500 and sizes["val"] >= 200 and sizes["test"] >= 200
    ids = set()
    for s in ("train", "val", "test"):
        for r in rows(s):
            assert set(r) == {"id", "input", "output"} and r["id"] not in ids
            ids.add(r["id"])
            o = r["output"]
            assert tuple(o) == FIELDS
            assert o["doc_type"] in DOC_TYPES + (None,) and o["payment_mode"] in PAY_MODES + (None,)
            assert o["total_inr"] is None or isinstance(o["total_inr"], float)
            assert o["invoice_date"] is None or date.fromisoformat(o["invoice_date"])
            assert o["gstin"] is None or re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]", o["gstin"])
            assert 80 <= len(r["input"].split()) <= 200


def test_labels_visible_in_text():
    for r in rows("test") + rows("val"):
        t, o = r["input"], r["output"]
        if o["vendor_name"]:
            assert o["vendor_name"] in t
        if o["gstin"]:
            assert o["gstin"] in re.sub(r"\s", "", t)


def test_mixed_hindi_english_present():
    hindi = sum(bool(re.search(r"[ऀ-ॿ]", r["input"])) for r in rows("train"))
    assert 0.3 < hindi / 1500 < 0.95


def test_parse_json_variants():
    assert parse_json('<think>x</think>\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": "b}"} trailing') == {"a": "b}"}
    assert parse_json("no json here") is None
    assert parse_json('{"a": [1, 2,}') is None


def test_normalize_output():
    o = normalize_output({"doc_type": "Tax Invoice", "payment_mode": "Cheque No. 1234", "vendor_name": "  Om  Traders ",
                          "gstin": "27 AAPFU0939F 1ZV", "invoice_date": "05/07/2024", "total_inr": "₹ 1,23,456.50",
                          "extra": 1})
    assert o == {"doc_type": "tax_invoice", "payment_mode": "cheque", "vendor_name": "Om Traders",
                 "gstin": "27AAPFU0939F1ZV", "invoice_date": "2024-07-05", "total_inr": 123456.5}
    assert normalize_output({"doc_type": "receipt", "payment_mode": "barter", "invoice_date": "31/02/2024"}) == \
        {k: None for k in FIELDS}
    assert normalize_output(None) == {k: None for k in FIELDS}


def test_metrics_hand_computed():
    g = [{"id": "a", "output": {"doc_type": "tax_invoice", "payment_mode": None, "vendor_name": "X Ltd", "gstin": None,
                                "invoice_date": "2024-01-01", "total_inr": 100.0}},
         {"id": "b", "output": {"doc_type": "credit_note", "payment_mode": "upi", "vendor_name": "Y", "gstin": None,
                                "invoice_date": None, "total_inr": 5.0}}]
    p = [{"id": "a", "output": dict(g[0]["output"], vendor_name="x  ltd")},                     # all correct
         {"id": "b", "output": dict(g[1]["output"], payment_mode=None, gstin="27AAPFU0939F1ZV", total_inr=5.004)}]
    raw = [{"id": "a", "raw": json.dumps(p[0]["output"]), "valid_json": True}, {"id": "b", "raw": "oops", "valid_json": False}]
    r = score(g, p, raw)
    assert r["valid_json"] == 0.5 and r["exact_match"] == 0.5
    pf = r["per_field"]
    assert pf["payment_mode"] == {"f1": 0.0, "accuracy": 0.5, "tp": 0, "fp": 0, "fn": 1}   # missed upi
    assert pf["gstin"]["fp"] == 1 and pf["gstin"]["f1"] == 0.0                              # predicted where gold is null
    assert pf["total_inr"]["f1"] == 1.0 and pf["vendor_name"]["f1"] == 1.0
    # micro: tp = doc 2 + vendor 2 + date 1 + total 2 = 7 ; fp = 1 (gstin) ; fn = 1 (payment)
    assert r["field_f1_micro"] == round(14 / 16, 4)
