"""Build the base-vs-fine-tuned results table and the 5 error examples from real metric files.

    python scripts/make_report.py --base results/metrics_base.json \
        --ft results/metrics_finetuned.json --test data/test.jsonl --out results/report.md

Paste results/report.md into README.md (section "Results").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ["doc_type", "payment_mode", "vendor_name", "gstin", "invoice_date", "total_inr"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--hub", default=None, help="metrics of the model re-downloaded from Hugging Face")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--out", default="results/report.md")
    ap.add_argument("--n-errors", type=int, default=5)
    args = ap.parse_args()
    runs = [("Base (no fine-tuning)", json.load(open(args.base))), ("Fine-tuned (LoRA)", json.load(open(args.ft)))]
    if args.hub:
        runs.append(("Fine-tuned, loaded from HF Hub", json.load(open(args.hub))))
    texts = {json.loads(line)["id"]: json.loads(line)["input"] for line in open(args.test, encoding="utf-8")}

    lines = ["| Model | Valid JSON | Field F1 (micro) | Exact match |", "|---|---|---|---|"]
    for name, m in runs:
        lines.append(f"| {name} | {m['valid_json']:.1%} | {m['field_f1_micro']:.3f} | {m['exact_match']:.1%} |")
    lines += ["", "Per-field F1:", "", "| Model | " + " | ".join(FIELDS) + " |",
              "|---|" + "---|" * len(FIELDS)]
    for name, m in runs:
        lines.append(f"| {name} | " + " | ".join(f"{m['field_f1'][f]:.3f}" for f in FIELDS) + " |")
    ft_errors = runs[1][1]["errors"]
    lines += ["", f"Fine-tuned model: {len(ft_errors)} of {runs[1][1]['n']} test rows have at least one wrong field.",
              "", f"## {args.n_errors} examples where the fine-tuned model was wrong", ""]
    for e in ft_errors[:args.n_errors]:
        lines += [f"### {e['id']}  (wrong: {', '.join(e['wrong_fields'])})", "", "```text",
                  texts.get(e["id"], "")[:1200], "```", ""]
        for f in e["wrong_fields"]:
            lines.append(f"- `{f}`: gold = `{e['gold'][f]}`, predicted = `{e['pred'][f]}`")
        lines += ["- Why: _(fill in after reading the text)_", ""]
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print("... written to", args.out)


if __name__ == "__main__":
    main()
