"""Score predictions against gold.

    python evaluate.py --gold data/test.jsonl --pred preds.jsonl [--name finetuned] [--out results/finetuned.json]

Metrics:
  valid_json   share of raw generations that parse as a JSON object (from <pred>.raw.jsonl; if that file is
               missing, every row is counted as valid)
  schema_valid share of raw JSON objects that have exactly the 6 keys with allowed values/types
  field F1     per field: TP = non-null prediction equal to a non-null gold value; FP = non-null prediction
               that is wrong or where gold is null; FN = non-null gold that is missed or wrong.
               F1 = 2TP / (2TP + FP + FN). field_f1_macro = mean over the 6 fields; field_f1_micro pools counts.
  exact_match  share of rows where all 6 fields equal gold (null must match null)
Comparison: vendor_name case/space-insensitive, total_inr within 0.01, other fields exact (after normalisation).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from common import DOC_TYPES, FIELDS, PAY_MODES, normalize_output


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def same(field, p, g) -> bool:
    if p is None or g is None:
        return p is None and g is None
    if field == "total_inr":
        return abs(float(p) - float(g)) <= 0.01
    if field == "vendor_name":
        return re.sub(r"\s+", " ", str(p)).strip().casefold() == re.sub(r"\s+", " ", str(g)).strip().casefold()
    return p == g


def schema_ok(obj) -> bool:
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return False
    ok = (obj["doc_type"] in DOC_TYPES or obj["doc_type"] is None) and \
         (obj["payment_mode"] in PAY_MODES or obj["payment_mode"] is None) and \
         (obj["total_inr"] is None or (isinstance(obj["total_inr"], (int, float)) and not isinstance(obj["total_inr"], bool)))
    for k in ("vendor_name", "gstin", "invoice_date"):
        ok &= obj[k] is None or isinstance(obj[k], str)
    return bool(ok)


def score(gold_rows, pred_rows, raw_rows=None) -> dict:
    preds = {r["id"]: normalize_output(r.get("output")) for r in pred_rows}
    raw = {r["id"]: r for r in (raw_rows or [])}
    counts = {f: {"tp": 0, "fp": 0, "fn": 0, "acc": 0} for f in FIELDS}
    exact, valid, schema, errors = 0, 0, 0, []
    for g in gold_rows:
        gid, gold = g["id"], normalize_output(g["output"])
        pred = preds.get(gid, normalize_output(None))
        if gid in raw:
            valid += bool(raw[gid]["valid_json"])
            from common import parse_json
            schema += schema_ok(parse_json(raw[gid]["raw"]))
        else:
            valid += gid in preds
            schema += gid in preds
        wrong = []
        for f in FIELDS:
            p, t = pred[f], gold[f]
            ok = same(f, p, t)
            c = counts[f]
            c["acc"] += ok
            if p is not None and t is not None and ok:
                c["tp"] += 1
            else:
                if p is not None:
                    c["fp"] += 1
                if t is not None:
                    c["fn"] += 1
            if not ok:
                wrong.append(f)
        exact += not wrong
        if wrong:
            errors.append({"id": gid, "wrong_fields": wrong, "gold": {f: gold[f] for f in wrong},
                           "pred": {f: pred[f] for f in wrong}})
    n = len(gold_rows)
    per = {}
    for f, c in counts.items():
        d = 2 * c["tp"] + c["fp"] + c["fn"]
        per[f] = {"f1": round(2 * c["tp"] / d, 4) if d else 1.0, "accuracy": round(c["acc"] / n, 4), **{k: c[k] for k in ("tp", "fp", "fn")}}
    tp, fp, fn = (sum(c[k] for c in counts.values()) for k in ("tp", "fp", "fn"))
    return {"n": n, "valid_json": round(valid / n, 4), "schema_valid": round(schema / n, 4),
            "field_f1_macro": round(sum(v["f1"] for v in per.values()) / len(per), 4),
            "field_f1_micro": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else 1.0,
            "exact_match": round(exact / n, 4), "per_field": per, "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--raw", default=None, help="default: <pred>.raw.jsonl if it exists")
    ap.add_argument("--name", default="model")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raw_path = Path(a.raw or a.pred + ".raw.jsonl")
    res = score(load(a.gold), load(a.pred), load(raw_path) if raw_path.exists() else None)
    res = {"name": a.name, "pred_file": a.pred, **res}
    summary = {k: res[k] for k in ("name", "n", "valid_json", "schema_valid", "field_f1_macro", "field_f1_micro", "exact_match")}
    summary["per_field_f1"] = {f: v["f1"] for f, v in res["per_field"].items()}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
