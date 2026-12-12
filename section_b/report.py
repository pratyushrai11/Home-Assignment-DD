"""Build the README results table and pick wrong examples from evaluate.py outputs.

    python report.py --base results/base.json --finetuned results/finetuned.json --gold data/test.jsonl --n-errors 5
Prints Markdown you can paste into README.md (and writes results/report.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--finetuned", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--n-errors", type=int, default=5)
    ap.add_argument("--out", default="results/report.md")
    a = ap.parse_args()
    b, f = json.loads(Path(a.base).read_text()), json.loads(Path(a.finetuned).read_text())
    gold = {json.loads(l)["id"]: json.loads(l) for l in Path(a.gold).read_text(encoding="utf-8").splitlines() if l.strip()}
    L = ["| Model | Valid JSON | Schema-valid | Field F1 (macro) | Field F1 (micro) | Exact match |", "|---|---|---|---|---|---|"]
    for name, r in [(b["name"], b), (f["name"], f)]:
        L.append(f"| {name} | {r['valid_json']:.1%} | {r['schema_valid']:.1%} | {r['field_f1_macro']:.3f} | "
                 f"{r['field_f1_micro']:.3f} | {r['exact_match']:.1%} |")
    L += ["", "| Field F1 | " + " | ".join(r["name"] for r in (b, f)) + " |", "|---|---|---|"]
    for fld in b["per_field"]:
        L.append(f"| {fld} | {b['per_field'][fld]['f1']:.3f} | {f['per_field'][fld]['f1']:.3f} |")
    L += ["", f"## Fine-tuned model errors ({len(f['errors'])} of {f['n']} rows have at least one wrong field)", ""]
    by_field = {}
    for e in f["errors"]:
        for w in e["wrong_fields"]:
            by_field[w] = by_field.get(w, 0) + 1
    L.append("Wrong fields: " + ", ".join(f"{k} {v}" for k, v in sorted(by_field.items(), key=lambda x: -x[1])))
    # pick a varied set: prefer errors on different fields
    picked, seen = [], set()
    for e in sorted(f["errors"], key=lambda e: (len(e["wrong_fields"]), e["id"])):
        key = tuple(e["wrong_fields"])
        if key not in seen:
            picked.append(e)
            seen.add(key)
        if len(picked) == a.n_errors:
            break
    for e in f["errors"]:
        if len(picked) >= a.n_errors:
            break
        if e not in picked:
            picked.append(e)
    for i, e in enumerate(picked, 1):
        L += ["", f"### Error {i}: {e['id']} - wrong: {', '.join(e['wrong_fields'])}", "", "```text",
              gold[e["id"]]["input"].strip(), "```",
              f"* gold: `{json.dumps(e['gold'], ensure_ascii=False)}`",
              f"* predicted: `{json.dumps(e['pred'], ensure_ascii=False)}`", "* why: _fill in after reading the text_"]
    md = "\n".join(L) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
