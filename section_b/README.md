# Section B — Fine-tuning a small LLM for GST invoice-header extraction

Task: from the scanned text of an invoice header (80–200 words, scan errors, mixed Hindi and English
labels) produce JSON with `doc_type`, `payment_mode`, `vendor_name`, `gstin`, `invoice_date`
(YYYY-MM-DD) and `total_inr`, using `null` for anything not in the text.

**Model: `Qwen/Qwen3-1.7B` + LoRA (r = 16, α = 32, all attention and MLP projections), fp16 on a free
Colab/Kaggle T4.** Fine-tuned adapter: **https://huggingface.co/YOUR_HF_USER/qwen3-1.7b-gst-header-lora**
_(replace after upload)_.

## Install and test (Python 3.11)

```bash
cd section_b
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # exact versions; Colab/Kaggle use requirements-colab.txt
python -m pytest -q tests                  # 19 tests: LoRALinear, dataset format, parsing, metrics
```

## Files

| File | Purpose |
|---|---|
| `data/generate_dataset.py` | builds `train.jsonl` (1,500), `val.jsonl` (200), `test.jsonl` (200) |
| `data/manual_review.md`, `data/review_sample.jsonl` | the 100 hand-checked rows and what was found |
| `scratch.py` | **LoRALinear from scratch** (45 lines, plain PyTorch); tests in `tests/test_scratch.py` |
| `common.py` | prompt, JSON parsing, output normalisation (shared by all scripts) |
| `train.py` | LoRA / QLoRA training loop (PEFT + PyTorch, fp16 autocast + GradScaler, loss curve) |
| `predict.py` | `python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl` |
| `evaluate.py`, `report.py` | metrics, results table and error examples |
| `notebooks/section_b_colab_kaggle.ipynb` | the whole GPU run: base eval → train → eval → upload → re-test from HF |
| `answers.md` | Q1–Q4 with working |
| `results/`, `runs/` | metrics, predictions, loss curve and training log from the GPU run |

## How the data was made

`python data/generate_dataset.py` (deterministic; seeds 11/22/33). The generator uses templates, not an
LLM, so every label is known exactly and can be checked automatically.

* **Documents:** the six document types, each with several title styles in English, Hindi or both
  (e.g. `कर बीजक / TAX INVOICE`, `जमा पत्र (CREDIT NOTE)`, `CHALLAN (NOT A TAX INVOICE)`, `बिल ऑफ सप्लाई`).
* **Labels:** three label styles per document: English, Hindi only, or bilingual
  (`दिनांक / Date`, `भुगतान विधि / Payment Mode`, `कुल राशि / Grand Total`).
* **Formats:** nine date formats, including Hindi month names (`11 सितंबर 2026`) and two-digit years.
  Amounts appear with Indian grouping (`1,23,456.00`), western grouping, spaces or none, and `₹ / Rs. / INR / रु.`.
  GSTINs are valid (mod-36 checksum), sometimes printed with spaces.
* **Scan errors:** applied to labels and filler at a per-document rate of 0–9%: O/0, l/1, S/5, B/8, rn/m, stray `~ | ' .` marks.
* **Distractors:** the buyer's name and GSTIN; PO date, due date and "Against Invoice … dated …" on
  credit and debit notes; taxable value, CGST/SGST/IGST amounts and round-off next to the grand total;
  item lines that add up exactly to the taxable value; bank details (never mentioning NEFT or RTGS);
  "Credit Note" titles versus credit as a payment mode.
* **Nulls:** fields left out on purpose: doc_type 4%, payment_mode 22%, vendor 4%, GSTIN 10%,
  date 4–5%, total 5–6%. A null field is really absent; the generator asserts this for payment, date and total.
* **Length:** 81–200 words, mean about 154 (padded with realistic footer text towards a random target length).
* **Generalisation:** 8 of the 40 vendor-name stems appear only in val/test.

**Checks:** automatic checks run for every row (each non-null label is visible in the text, absent fields are
absent, 80–200 words, no duplicate vendor/date/total across splits). Then 100 rows (40 train, 30 val, 30 test) were
read by hand against their labels; see `data/manual_review.md`. The review found one labelling rule to fix
(a missing title while "Credit Note No" was printed: now labelled with that type, 12 rows changed) and two
realism problems, which were fixed before the final data was produced. After the fixes, all 100 reviewed rows were
correct.

## How both models are tested

Base and fine-tuned models go through **the same script and the same prompt** (`common.SYSTEM_PROMPT`,
Qwen3 chat template, `enable_thinking=False`, greedy decoding, max 160 new tokens):

```bash
# base model, no fine-tuning (zero-shot)
python predict.py --model-dir Qwen/Qwen3-1.7B --input data/test.jsonl --output results/preds_base.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_base.jsonl --name "Qwen3-1.7B base" --out results/base.json
# fine-tune (T4, fp16)
python train.py --model Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-gst-lora
# fine-tuned, from the local folder and again from Hugging Face after upload
python predict.py --model-dir runs/qwen3-1.7b-gst-lora --input data/test.jsonl --output results/preds_finetuned.jsonl
python predict.py --model-dir YOUR_HF_USER/qwen3-1.7b-gst-header-lora --input data/test.jsonl --output results/preds_finetuned_from_hf.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_finetuned.jsonl --name "Qwen3-1.7B + LoRA" --out results/finetuned.json
python report.py --base results/base.json --finetuned results/finetuned.json --gold data/test.jsonl --n-errors 5
```

`predict.py` detects a PEFT adapter (local folder or Hugging Face repo with `adapter_config.json`),
loads its base model and merges the adapter. A plain model id (the base model) is run as is.
**Testing on Hugging Face:** after uploading, the notebook deletes the local cache, runs `predict.py`
with the Hub repo id (a fresh download), and checks that the scores match the local run
(`results/finetuned_from_hf.json`).

**Metrics** (`evaluate.py`):
* **Valid JSON:** share of raw generations that parse as a JSON object.
* **Field F1:** per field, TP = a correct non-null value; FP = a non-null prediction that is wrong or where the gold is null; FN = a non-null gold value that is missed or wrong. F1 = 2TP/(2TP+FP+FN). Reported as the macro average over the 6 fields, plus micro.
* **Exact match:** all six fields right, including nulls.

Outputs are normalised the same way for both models before scoring: label spelling, date and amount
formats, GSTIN spaces. Valid JSON is measured on the raw text, before normalisation.

## Results (test set, 200 rows)

> Filled from `results/report.md` after the GPU run. Numbers below are placeholders until then.

| Model | Valid JSON | Field F1 (macro) | Exact match |
|---|---|---|---|
| Qwen3-1.7B base (zero-shot) | _tbd_ | _tbd_ | _tbd_ |
| Qwen3-1.7B + LoRA (ours) | _tbd_ | _tbd_ | _tbd_ |

Per-field F1: _paste the second table from `results/report.md`._
Loss curve: `runs/qwen3-1.7b-gst-lora/loss_curve.png` (train loss per step, validation loss every 25 steps).
Training setup: 2 epochs, effective batch 16 (4 × 4 accumulation), lr 2e-4 cosine with 5% warm-up,
LoRA dropout 0.05, max length 1,024 tokens, gradient checkpointing, fp16 autocast with dynamic loss
scaling (LoRA weights kept in fp32), AdamW.

### Five examples where the fine-tuned model was wrong

_`report.py` prints five varied errors with the input text, gold and prediction. Paste them here and write
one line on why each went wrong (e.g. picked the due date, took the buyer GSTIN, read the taxable value
instead of the total, OCR-damaged label, credit note vs credit payment)._

## Implementation notes

* **Loss** only on the answer tokens: prompt tokens are masked with -100, and the end-of-turn token is included so the model learns to stop.
* **fp16 on T4:** the base model is loaded in fp16 and the trainable LoRA weights are cast to fp32 so that `GradScaler` can unscale them. If a model overflows in fp16, the run stops with a clear message; `--base-dtype fp32` keeps fp16 autocast but stores the frozen weights in fp32.
* **QLoRA:** `--qlora` loads the base in 4-bit NF4 with double quantization and fp16 compute (needed for models over 2B). This path needs a CUDA GPU and was not run in my CPU-only sandbox; the default LoRA path is the one used for the results.
* **What was verified without a GPU:** the training, prediction, evaluation and report code was run end to end on CPU with a tiny randomly initialised Qwen3-architecture model and a BPE tokenizer trained on this data (the real weights could not be downloaded in that sandbox). Over-fitting 8 rows gave 100% exact match through `predict.py`, which confirms that prompt masking, the end-of-turn token, decoding and parsing line up.
