"""Score predictions against gold labels.

    python evaluate.py --gold data/test.jsonl --pred results/preds_finetuned.jsonl \
        --name finetuned --out results/metrics_finetuned.json

Metrics
* valid_json   share of rows whose raw generation was one strict JSON object
               (read from <pred>.raw.jsonl written by predict.py).
* field_f1     micro F1 over the 6 fields. A non-null prediction is a "positive":
               TP = non-null and correct, FP = non-null and wrong (or gold is null),
               FN = gold non-null and prediction null or wrong. Per-field F1 too.
* field_acc    per-field accuracy where predicting null for a null gold counts as correct.
* exact_match  share of rows where all 6 fields are correct.
Comparison: vendor_name case/space/punctuation-insensitive, total_inr within 0.01,
everything else exact after normalisation.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIELDS, normalize_output  # noqa: E402


def _norm_name(s: str) -> str:
    return re.sub(r"[\s.,]+", " ", s).strip().casefold()


def same(field: str, gold, pred) -> bool:
    if gold is None or pred is None:
        return gold is None and pred is None
    if field == "total_inr":
        try:
            return abs(float(gold) - float(pred)) <= 0.01
        except (TypeError, ValueError):
            return False
    if field == "vendor_name":
        return _norm_name(str(gold)) == _norm_name(str(pred))
    return str(gold) == str(pred)


def score(gold_rows: list[dict], pred_rows: dict[str, dict], raw_valid: dict[str, bool] | None) -> dict:
    tp = {f: 0 for f in FIELDS}
    fp = dict(tp)
    fn = dict(tp)
    acc = dict(tp)
    exact = 0
    errors = []
    for g in gold_rows:
        gold = normalize_output(g["output"])
        pred = normalize_output(pred_rows.get(g["id"], {}).get("output"))
        row_ok = True
        for f in FIELDS:
            ok = same(f, gold[f], pred[f])
            acc[f] += ok
            row_ok &= ok
            if pred[f] is not None:
                tp[f] += ok
                fp[f] += not ok
            if gold[f] is not None and not ok:
                fn[f] += 1
        exact += row_ok
        if not row_ok:
            errors.append({"id": g["id"], "gold": gold, "pred": pred,
                           "wrong_fields": [f for f in FIELDS if not same(f, gold[f], pred[f])]})
    n = len(gold_rows)

    def f1(t, p, m):
        return 0.0 if t == 0 else 2 * t / (2 * t + p + m)

    T, P, M = sum(tp.values()), sum(fp.values()), sum(fn.values())
    if raw_valid is not None:
        valid = sum(raw_valid.get(g["id"], False) for g in gold_rows) / n
    else:
        valid = sum(g["id"] in pred_rows for g in gold_rows) / n
    return {
        "n": n,
        "valid_json": round(valid, 4),
        "field_f1_micro": round(f1(T, P, M), 4),
        "field_f1": {f: round(f1(tp[f], fp[f], fn[f]), 4) for f in FIELDS},
        "field_acc": {f: round(acc[f] / n, 4) for f in FIELDS},
        "exact_match": round(exact / n, 4),
        "errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gold = [json.loads(line) for line in open(args.gold, encoding="utf-8") if line.strip()]
    preds = {}
    for line in open(args.pred, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            preds[r["id"]] = r
    raw_path = Path(args.pred + ".raw.jsonl")
    raw_valid = None
    if raw_path.exists():
        raw_valid = {}
        for line in raw_path.open(encoding="utf-8"):
            r = json.loads(line)
            raw_valid[r["id"]] = bool(r["valid_json"])
    res = score(gold, preds, raw_valid)
    res["name"] = args.name
    summary = {k: v for k, v in res.items() if k != "errors"}
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
