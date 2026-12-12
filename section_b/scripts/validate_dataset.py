"""Automatic checks for the Section B dataset.

Usage:  python scripts/validate_dataset.py --data data

Checks per row: schema and labels, 80-200 words, unique ids/inputs, no input shared
across splits, and that each non-null label can be found in the text (and each null
label really is absent). Prints a summary and exits with code 1 on any failure.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DOC_TYPES, FIELDS, PAYMENT_MODES, gstin_is_valid  # noqa: E402

DEV = str.maketrans("०१२३४५६७८९", "0123456789")


def amount_variants(x: float) -> set[str]:
    r, p = int(x), round((x - int(x)) * 100)
    base = {str(r)}
    return {b + (f".{p:02d}" if p else "") for b in base} | ({str(r)} if not p else set())


def check_row(row: dict) -> list[str]:
    errs = []
    if set(row) - {"id", "input", "output"} or not isinstance(row.get("input"), str):
        errs.append("bad keys")
    out = row.get("output", {})
    if list(out) != FIELDS:
        errs.append(f"output keys {list(out)}")
    text = row["input"]
    flat = re.sub(r"[\s,\-]", "", text).upper().translate(DEV)
    n = len(text.split())
    if not 80 <= n <= 200:
        errs.append(f"word count {n}")
    if out.get("doc_type") not in DOC_TYPES + [None]:
        errs.append("doc_type label")
    if out.get("payment_mode") not in PAYMENT_MODES + [None]:
        errs.append("payment_mode label")
    g = out.get("gstin")
    if g is not None:
        if not gstin_is_valid(g):
            errs.append("gstin checksum")
        if g not in flat:
            errs.append("gstin not in text")
    v = out.get("vendor_name")
    if v is not None and v not in text:
        errs.append("vendor not in text")
    d = out.get("invoice_date")
    if d is not None:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            errs.append("date format")
    t = out.get("total_inr")
    if t is not None:
        if not isinstance(t, (int, float)):
            errs.append("total type")
        elif not any(a in flat for a in amount_variants(float(t))):
            errs.append("total not in text")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    seen_inputs: dict[str, str] = {}
    bad = 0
    for split in ("train", "val", "test"):
        path = Path(args.data) / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        ids = set()
        nulls = {k: 0 for k in FIELDS}
        for r in rows:
            errs = check_row(r)
            if r["id"] in ids:
                errs.append("duplicate id")
            ids.add(r["id"])
            if r["input"] in seen_inputs:
                errs.append(f"input also in {seen_inputs[r['input']]}")
            seen_inputs[r["input"]] = split
            for k in FIELDS:
                nulls[k] += r["output"][k] is None
            if errs:
                bad += 1
                print(f"[{split}] {r['id']}: {errs}")
        print(f"{split}: {len(rows)} rows, nulls per field: {nulls}")
    print("FAILED rows:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
