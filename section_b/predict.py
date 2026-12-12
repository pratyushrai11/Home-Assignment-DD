"""Predict header fields.

    python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl

--model-dir can be: a LoRA adapter (folder or HF repo with adapter_config.json; its base model is loaded
and the adapter merged), a full model folder/repo, or a base model id such as Qwen/Qwen3-1.7B (zero-shot).
Writes one line per input row, same order: {"id": ..., "output": {...}}. The raw generations are also
saved next to the output as <output>.raw.jsonl (used by evaluate.py for the valid-JSON share).
Set PREDICT_DTYPE=fp32 to run in fp32 if a model misbehaves in fp16.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from common import normalize_output, parse_json, render_prompt


def load_model(model_dir: str, load_4bit: bool, base_override: str | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    mps = not cuda and torch.backends.mps.is_available()          # Apple silicon
    half = (cuda or mps) and os.environ.get("PREDICT_DTYPE", "fp16") == "fp16"
    kw = {"dtype": torch.float16 if half else torch.float32}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    adapter_cfg = None
    try:
        from peft import PeftConfig
        adapter_cfg = PeftConfig.from_pretrained(model_dir)
    except Exception:  # noqa: BLE001 - not an adapter: treat as a full model
        adapter_cfg = None
    if adapter_cfg is not None:
        from peft import PeftModel
        base_id = base_override or adapter_cfg.base_model_name_or_path
        tok_src = model_dir
        try:
            tok = AutoTokenizer.from_pretrained(tok_src)
        except Exception:  # noqa: BLE001
            tok = AutoTokenizer.from_pretrained(base_id)
        model = AutoModelForCausalLM.from_pretrained(base_id, **kw)
        model = PeftModel.from_pretrained(model, model_dir)
        if not load_4bit:
            model = model.merge_and_unload()
        kind = f"LoRA adapter on {base_id}"
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
        kind = "full model"
    if not load_4bit:
        model.to("cuda" if cuda else "mps" if mps else "cpu")
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok, kind


@torch.no_grad()
def generate(model, tok, texts, batch_size, max_new_tokens):
    device = next(model.parameters()).device
    outs = []
    for i in range(0, len(texts), batch_size):
        prompts = [render_prompt(tok, t) for t in texts[i:i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--load-4bit", action="store_true", help="load the base model in 4-bit (for big models)")
    ap.add_argument("--base-model", default=None, help="override the adapter's base model id/path")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in Path(a.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    t0 = time.time()
    model, tok, kind = load_model(a.model_dir, a.load_4bit, a.base_model)
    print(f"loaded {a.model_dir} ({kind}) in {time.time() - t0:.0f}s; {len(rows)} rows", flush=True)
    t1 = time.time()
    raw = generate(model, tok, [r["input"] for r in rows], a.batch_size, a.max_new_tokens)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f, Path(str(out) + ".raw.jsonl").open("w", encoding="utf-8") as fr:
        for r, txt in zip(rows, raw):
            parsed = parse_json(txt)
            f.write(json.dumps({"id": r["id"], "output": normalize_output(parsed)}, ensure_ascii=False) + "\n")
            fr.write(json.dumps({"id": r["id"], "raw": txt, "valid_json": parsed is not None}, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(rows)} rows, {time.time() - t1:.0f}s generation)")


if __name__ == "__main__":
    main()
