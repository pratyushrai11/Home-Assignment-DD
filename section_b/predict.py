"""Run a (base or fine-tuned) model on a JSONL file and write predictions.

    python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl

--model-dir can be:
  * a LoRA adapter folder or Hugging Face repo (has adapter_config.json): the base model
    named in the adapter config is loaded and the adapter is applied;
  * a full model folder or Hugging Face repo (e.g. Qwen/Qwen3-0.6B for the baseline).

Output: one line per input row, same order: {"id": ..., "output": {6 fields}}.
A side file <output>.raw.jsonl keeps the raw generation and whether it was valid JSON
(used by evaluate.py for the "valid JSON" metric).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_messages, normalize_output, parse_model_output  # noqa: E402


def pick_device(name: str) -> tuple[str, torch.dtype]:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return name, (torch.float16 if name in ("cuda", "mps") else torch.float32)


def is_adapter(model_dir: str) -> bool:
    if os.path.isdir(model_dir):
        return os.path.exists(os.path.join(model_dir, "adapter_config.json"))
    try:
        from huggingface_hub import file_exists
        return file_exists(model_dir, "adapter_config.json")
    except Exception:  # offline or not a repo id
        return False


def load(model_dir: str, device: str, dtype: torch.dtype):
    if is_adapter(model_dir):
        from peft import PeftConfig, PeftModel
        cfg = PeftConfig.from_pretrained(model_dir)
        base_id = cfg.base_model_name_or_path
        tok_src = model_dir if (os.path.isdir(model_dir) and
                                os.path.exists(os.path.join(model_dir, "tokenizer_config.json"))) else base_id
        tok = AutoTokenizer.from_pretrained(tok_src)
        model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
        model = PeftModel.from_pretrained(model, model_dir)
        model = model.merge_and_unload()  # faster inference, identical outputs
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, model.to(device).eval()


def render_prompt(tok, text: str) -> str:
    return tok.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


@torch.no_grad()
def generate_batch(tok, model, texts: list[str], device: str, max_new_tokens: int) -> list[str]:
    prompts = [render_prompt(tok, t) for t in texts]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(gen, skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (debugging)")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    device, dtype = pick_device(args.device)
    tok, model = load(args.model_dir, device, dtype)
    print(f"model={args.model_dir} device={device} dtype={dtype} rows={len(rows)}", file=sys.stderr)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(args.output, "w", encoding="utf-8") as f_out, \
            open(args.output + ".raw.jsonl", "w", encoding="utf-8") as f_raw:
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            try:
                raws = generate_batch(tok, model, [r["input"] for r in batch], device, args.max_new_tokens)
            except Exception as e:  # never lose the whole file because of one batch
                print(f"batch {i} failed: {e}", file=sys.stderr)
                raws = [""] * len(batch)
            for r, raw in zip(batch, raws):
                obj, strict = parse_model_output(raw)
                f_out.write(json.dumps({"id": r["id"], "output": normalize_output(obj)}, ensure_ascii=False) + "\n")
                f_raw.write(json.dumps({"id": r["id"], "raw": raw, "valid_json": strict}, ensure_ascii=False) + "\n")
            print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}  {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
