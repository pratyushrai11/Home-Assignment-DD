---
base_model: Qwen/Qwen3-0.6B
library_name: peft
license: apache-2.0
tags: [lora, information-extraction, gst, invoice, hindi]
---
# Qwen3-0.6B LoRA: GST invoice header extraction

A LoRA adapter (r=16, alpha=32, all attention and MLP projections) trained on 1,500 synthetic,
OCR-noised Indian GST invoice headers with mixed Hindi and English labels. Given the header
text, it returns JSON with `doc_type`, `payment_mode`, `vendor_name`, `gstin`,
`invoice_date` (YYYY-MM-DD) and `total_inr`, using null for missing fields.

Usage (from the project's section_b folder):

```bash
python predict.py --model-dir <this-repo-id> --input test.jsonl --output preds.jsonl
```

The prompt format is in `common.py` (system prompt + chat template, thinking disabled).
All training data is synthetic; the companies are made up. Test metrics are in
`metrics_base.json` and `metrics_finetuned.json`; the loss curve is in `loss_curve.png`.
