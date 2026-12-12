"""LoRA fine-tuning for GST header extraction (plain PyTorch loop + PEFT).

Colab/Kaggle T4 (fp16):
    python train.py --model Qwen/Qwen3-0.6B --train data/train.jsonl --val data/val.jsonl \
        --out outputs/qwen3-0.6b-gst-lora --epochs 2

Only the assistant answer (the JSON) contributes to the loss; the prompt tokens are masked.
Writes: <out>/adapter_model.safetensors + adapter_config.json + tokenizer files,
        results/loss_log.csv, results/loss_curve.png, <out>/train_config.json.
Optional: --push-repo user/name pushes the adapter to Hugging Face (needs HF_TOKEN).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_messages, target_json  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def encode(tok, row: dict, max_len: int) -> dict | None:
    prompt = tok.apply_chat_template(build_messages(row["input"]), tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    answer = target_json(row["output"]) + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_len:
        return None
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):  # right padding for training
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        lab[i, :L] = torch.tensor(b["labels"])
        att[i, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


@torch.no_grad()
def eval_loss(model, loader, device, amp_dtype) -> float:
    model.eval()
    tot, cnt = 0.0, 0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = model(**b).loss
        ntok = (b["labels"] != -100).sum().item()
        tot += loss.item() * ntok
        cnt += ntok
    model.train()
    return tot / max(cnt, 1)


def plot(log_path: Path, png_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(log_path.open()))
    tr = [(int(r["step"]), float(r["train_loss"])) for r in rows if r["train_loss"]]
    va = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["val_loss"]]
    plt.figure(figsize=(7, 4))
    if tr:
        plt.plot(*zip(*tr), label="train loss")
    if va:
        plt.plot(*zip(*va), "o-", label="val loss")
    plt.xlabel("optimizer step")
    plt.ylabel("cross-entropy (answer tokens)")
    plt.title("LoRA fine-tuning loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="outputs/qwen3-0.6b-gst-lora")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--push-repo", default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # T4 has no bf16: base weights in fp16, LoRA weights kept in fp32 by PEFT, fp16 autocast + GradScaler.
    load_dtype = torch.float16 if device == "cuda" else torch.float32
    amp_dtype = torch.float16 if device == "cuda" else None

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype).to(device)
    model.config.use_cache = False
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                      target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    for n, p in model.named_parameters():  # make sure trainable params are fp32 for GradScaler
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    tr_rows, va_rows = load_rows(args.train), load_rows(args.val)
    tr = [e for e in (encode(tok, r, args.max_len) for r in tr_rows) if e]
    va = [e for e in (encode(tok, r, args.max_len) for r in va_rows) if e]
    print(f"train {len(tr)}/{len(tr_rows)}  val {len(va)}/{len(va_rows)} (rows over max_len dropped)")
    print("max train length:", max(len(e["input_ids"]) for e in tr))
    tr_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                           collate_fn=lambda b: collate(b, tok.pad_token_id))
    va_loader = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                           collate_fn=lambda b: collate(b, tok.pad_token_id))

    steps_per_epoch = math.ceil(len(tr_loader) / args.grad_accum)
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is not None)

    res_dir = Path(args.results)
    res_dir.mkdir(parents=True, exist_ok=True)
    log_path = res_dir / "loss_log.csv"
    log_f = log_path.open("w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["step", "epoch", "train_loss", "val_loss", "lr", "elapsed_s"])
    writer.writerow([0, 0, "", f"{eval_loss(model, va_loader, device, amp_dtype):.4f}", args.lr, 0])

    model.train()
    step, micro, running, t0 = 0, 0, [], time.time()
    done = False
    while not done:
        for batch in tr_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            running.append(loss.item() * args.grad_accum)
            micro += 1
            if micro % args.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            val = ""
            if step % args.eval_every == 0 or step == total_steps:
                val = f"{eval_loss(model, va_loader, device, amp_dtype):.4f}"
            if step % args.log_every == 0 or val:
                tl = sum(running) / len(running)
                running = []
                writer.writerow([step, f"{step / steps_per_epoch:.2f}", f"{tl:.4f}", val,
                                 f"{sched.get_last_lr()[0]:.2e}", f"{time.time() - t0:.0f}"])
                log_f.flush()
                print(f"step {step}/{total_steps} train {tl:.4f} val {val or '-'} {time.time() - t0:.0f}s")
            if step >= total_steps:
                done = True
                break
    log_f.close()
    plot(log_path, res_dir / "loss_curve.png")

    out = Path(args.out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_config.json").write_text(json.dumps(vars(args), indent=2))
    print("saved adapter to", out)
    if args.push_repo:
        token = os.environ.get("HF_TOKEN")
        model.push_to_hub(args.push_repo, token=token)
        tok.push_to_hub(args.push_repo, token=token)
        print("pushed to https://huggingface.co/" + args.push_repo)


if __name__ == "__main__":
    main()
