# Section B: fine-tuning a small LLM for GST invoice header extraction

**Task.** Input: the OCR text of an invoice header (80–200 words, scan errors, mixed Hindi and
English labels). Output: JSON with `doc_type`, `payment_mode`, `vendor_name`, `gstin`,
`invoice_date` (YYYY-MM-DD) and `total_inr` (number), with `null` for anything not in the text.

**Model.** `Qwen/Qwen3-0.6B`, LoRA (r=16, alpha=32, dropout 0.05) on
q/k/v/o/gate/up/down, trained in fp16 on a free Colab T4.
**Adapter on Hugging Face:** `https://huggingface.co/<your-hf-user>/qwen3-0.6b-gst-header-lora` ← _fill in after upload_

## Folder layout

```
section_b/
  data/train.jsonl (1500)  val.jsonl (200)  test.jsonl (200)
  data/manual_review.csv   data/manual_review_ids.json    # 100 hand-checked rows
  common.py          prompt, JSON parsing, normalisation, GSTIN checksum (shared by all scripts)
  train.py           LoRA fine-tuning (plain PyTorch loop + PEFT, fp16 AMP, loss curve)
  predict.py         python predict.py --model-dir <folder or HF repo> --input x.jsonl --output preds.jsonl
  evaluate.py        valid-JSON share, field F1, per-field accuracy, exact match
  scratch.py         LoRALinear from scratch (44 lines)  + tests/test_scratch.py
  answers.md         Q1–Q4 with working
  notebooks/train_colab.ipynb   the whole GPU run (baseline → train → eval → upload → re-test from Hub)
  scripts/           generate_dataset.py, validate_dataset.py, make_report.py,
                     make_tiny_model.py (offline smoke test), verify_answers.py, sample_for_review.py
  results/           metrics_*.json, preds_*.jsonl, loss_log.csv, loss_curve.png, report.md
```

## Install (Python 3.11)

```bash
cd section_b
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Colab/Kaggle: pip install -r requirements-colab.txt
```

## Run and test

```bash
python scripts/generate_dataset.py --out data --train 1500 --val 200 --test 200 --seed 7   # re-creates the data exactly
python scripts/validate_dataset.py --data data          # automatic checks, must print FAILED rows: 0
python -m pytest -q tests/                              # LoRALinear tests (11 tests)
python scripts/verify_answers.py                        # numeric check of answers.md

# offline smoke test of the full pipeline on CPU (random tiny model, ~1 min, results meaningless)
python scripts/make_tiny_model.py --out /tmp/tiny-qwen3
python train.py --model /tmp/tiny-qwen3 --out /tmp/tiny-adapter --results /tmp/tiny-results --max-steps 10
python predict.py --model-dir /tmp/tiny-adapter --input data/test.jsonl --output /tmp/p.jsonl --limit 8

# real run (GPU): open notebooks/train_colab.ipynb in Colab or Kaggle with a T4 and run all cells, or:
python predict.py  --model-dir Qwen/Qwen3-0.6B --input data/test.jsonl --output results/preds_base.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_base.jsonl --name base --out results/metrics_base.json
python train.py    --model Qwen/Qwen3-0.6B --out outputs/qwen3-0.6b-gst-lora --epochs 2
python predict.py  --model-dir outputs/qwen3-0.6b-gst-lora --input data/test.jsonl --output results/preds_finetuned.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_finetuned.jsonl --name finetuned --out results/metrics_finetuned.json
python predict.py  --model-dir <hf-user>/qwen3-0.6b-gst-header-lora --input data/test.jsonl --output results/preds_hub.jsonl
python scripts/make_report.py --base results/metrics_base.json --ft results/metrics_finetuned.json --hub results/metrics_hub.json
```

`predict.py` detects a LoRA adapter (folder or Hub repo with `adapter_config.json`), loads the
base model named in it, applies and merges the adapter, and decodes greedily in batches. It
uses CUDA, then Apple MPS, then CPU. It writes exactly one `{"id", "output"}` line per input row,
in input order, even if a batch fails. A side file `<output>.raw.jsonl` keeps the raw text.

## How the data was made

There was no LLM to call, so the data comes from a **seeded, label-first generator**
(`scripts/generate_dataset.py`) rather than from free LLM generation. That gives us control
over label correctness and the null rate.

1. **Sample the label first.** Doc type (6 classes, tax_invoice ~40%), payment mode (6 classes,
   ~18% null), supplier name, a GSTIN with a **valid checksum** and a real state code, a date
   between Apr 2024 and Dec 2026, and amounts (taxable + GST at 0/5/12/18/28%; IGST for other
   states, CGST+SGST for state 27; sometimes rounded off). Each field is set to `null` on
   purpose 4–18% of the time, and then it is **really absent** from the text.
2. **Render a header that states exactly those facts**, with realistic **distractors**: the
   buyer's name and GSTIN, PO date and due date, taxable value and tax amounts next to the grand
   total, amount in words, bank account and IFSC, e-way bill and vehicle numbers, terms, CIN/PAN.
3. **Mix languages and formats.** Captions come in English, Hindi (Devanagari) and Hinglish
   (`कर बीजक`, `दिनांक`, `कुल राशि`, `जीएसटीआईएन`, `उधार`, `नकद`…). About 6% of vendor names are in
   Devanagari. There are 11 date formats, including Devanagari digits (`१४/०५/२०२६`), and
   amounts in Indian or western grouping with `Rs.`, `₹`, `INR`, `रु.` and `/-`.
4. **Add OCR noise** (0–5% of characters): `O→0`, `l→1`, `S→5`, `rn↔m`, doubled letters, merged
   words, case flips, stray `|`, odd line breaks, and numbers split by a space. Noise never
   touches the characters of a target value, apart from reversible formatting (spaces or
   hyphens inside a GSTIN, split digits). So every label can be recovered from the text.
5. **Length and splits.** Filler lines bring each header to a random 80–200 words (mean ~140).
   About 60% of test vendors use name prefixes that never appear in training, plus some
   held-out name cores, so the test set measures generalisation. No input appears in two splits.

**Checks.** `validate_dataset.py` checks the schema, label values, word count, unique ids,
cross-split leakage, the GSTIN checksum, and that each non-null GSTIN, vendor name and total
appears in the text. Result: **0 failing rows** in all 1,900.
**Manual check.** 100 rows (60 train, 20 val, 20 test; fixed seed, ids in
`data/manual_review_ids.json`) were read one by one against their labels, with every null
confirmed absent from the text. All 100 were correct; the log with notes on hard cases is in
`data/manual_review.csv`. Hard cases found: a bare "Credit" token as the only payment cue;
totals missing while the taxable value and tax are present (label null, the model must not add
them up); OCR noise corrupting non-target numbers such as "IGST @122%". This review was done by
the AI assistant that built the generator. Re-check a sample yourself before relying on it.

## How the models were tested

Both models get **the same prompt** (`common.SYSTEM_PROMPT`, chat template with
`enable_thinking=False`), greedy decoding and up to 160 new tokens, on the same 200-row test set.
- **Valid JSON:** share of raw generations that are one strict JSON object (after removing an
  optional code fence). Salvaged objects are scored for fields but do not count as valid.
- **Field F1 (micro):** a non-null predicted field is a positive (TP if correct, FP if wrong or
  if gold is null); a gold non-null field that is missed or wrong is an FN. Comparison: vendor
  name ignores case, spaces and `.`/`,`; total within ₹0.01; the rest is exact after
  normalisation (GSTIN without spaces, lower-case enums).
- **Exact match:** all 6 fields correct, nulls included.
- **Hugging Face test:** after upload, the notebook deletes the local cache, runs
  `predict.py --model-dir <hf-repo>` so the adapter is downloaded from the Hub, and scores it
  again (`metrics_hub.json`). This must match the local adapter's score.

## Results

> **To fill in from the real run.** Run `scripts/make_report.py` after the notebook and paste
> `results/report.md` here. Do not edit the numbers by hand.

| Model | Valid JSON | Field F1 (micro) | Exact match |
|---|---|---|---|
| Qwen3-0.6B base (no fine-tuning) | _tbd_ | _tbd_ | _tbd_ |
| Qwen3-0.6B + LoRA (ours) | _tbd_ | _tbd_ | _tbd_ |
| Same adapter loaded from HF Hub | _tbd_ | _tbd_ | _tbd_ |

Loss curve: `results/loss_curve.png` (train loss every 5 steps, val loss every 25 steps).

### 5 examples where the fine-tuned model was wrong, and why

_Filled from `results/report.md` (first 5 rows of `errors` in `metrics_finetuned.json`)._

## LoRALinear from scratch (`scratch.py`)

`LoRALinear(base, r, alpha)`: the base `nn.Linear` is frozen. `lora_A` (r × in) uses Kaiming
uniform init and `lora_B` (out × r) starts at zero, so the layer starts identical to `base`.
`forward = base(x) + (alpha/r)·x@Aᵀ@Bᵀ`, with no dropout. `merge()` adds `(alpha/r)·B@A` into
`base.weight` once and sets `merged=True`; a merged forward does not add the update again.
`unmerge()` subtracts it. Both are idempotent. The tests cover shapes and init, the formula
with extra batch dims, which parameters train, gradient flow, merge→unmerge round-trip within
1e-5 (with and without bias), the merged weight value, dtype, and invalid rank.

## Theory questions

See `answers.md`. Q1 total = **9,232,384** trainable parameters (329,728 per layer), checked
with PEFT on the meta device.
