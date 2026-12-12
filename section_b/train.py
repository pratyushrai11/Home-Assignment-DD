"""LoRA / QLoRA fine-tuning for GST header extraction (plain PyTorch loop + PEFT).

Colab/Kaggle T4 (fp16, no bf16):
    python train.py --model Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-lora
    python train.py --model Qwen/Qwen3-1.7B --qlora --out runs/qwen3-1.7b-qlora     # 4-bit NF4 base
Outputs in --out: adapter_model.safetensors + adapter_config.json (PEFT), tokenizer files, train_log.json,
loss_curve.png, run_config.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from common import end_of_turn, render_prompt, target_json

HERE = Path(__file__).resolve().parent


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


class SFTData(Dataset):
    """Prompt tokens are masked with -100, so the loss is only on the JSON answer + end-of-turn token."""

    def __init__(self, rows, tok, max_len):
        self.items, self.truncated = [], 0
        eot = end_of_turn(tok)
        for r in rows:
            p = tok(render_prompt(tok, r["input"]), add_special_tokens=False)["input_ids"]
            a = tok(target_json(r["output"]) + eot, add_special_tokens=False)["input_ids"]
            ids = p + a
            if len(ids) > max_len:
                self.truncated += 1
                ids = ids[:max_len]
            labels = ([-100] * len(p) + a)[:max_len]
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(pad_id):
    def f(batch):
        n = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ids[i, :len(x)], lab[i, :len(y)], att[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


@torch.no_grad()
def evaluate_loss(model, loader, device, use_amp):
    model.eval()
    tot, n = 0.0, 0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(**b)
        k = int((b["labels"][:, 1:] != -100).sum())
        tot += float(out.loss) * k
        n += k
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--train", default=str(HERE / "data/train.jsonl"))
    ap.add_argument("--val", default=str(HERE / "data/val.jsonl"))
    ap.add_argument("--out", default=str(HERE / "runs/qwen3-1.7b-lora"))
    ap.add_argument("--qlora", action="store_true", help="load the base model in 4-bit NF4 (QLoRA)")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--base-dtype", choices=["fp16", "fp32"], default="fp16",
                    help="dtype of the frozen base weights (LoRA mode). fp32 + fp16 autocast avoids fp16 overflow, uses ~2x memory")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    use_amp = cuda                          # fp16 autocast on GPU (T4 has no bf16); fp32 on CPU smoke tests
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kw = {"dtype": torch.float16 if (cuda and a.base_dtype == "fp16") else torch.float32}
    if a.qlora:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        load_kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(a.model, **load_kw)
    if not a.qlora:
        model.to(device)
    model.config.use_cache = False
    if a.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not a.no_grad_ckpt)
    elif not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for p in model.parameters():            # trainable LoRA weights in fp32 so GradScaler can unscale them
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_ds = SFTData(load_jsonl(a.train), tok, a.max_len)
    val_ds = SFTData(load_jsonl(a.val), tok, a.max_len)
    lens = [len(x) for x, _ in train_ds.items]
    print(f"train {len(train_ds)} rows, tokens/row mean {sum(lens) / len(lens):.0f} max {max(lens)}, truncated {train_ds.truncated}")
    train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, collate_fn=collate(tok.pad_token_id))
    val_dl = DataLoader(val_ds, batch_size=a.batch * 2, shuffle=False, collate_fn=collate(tok.pad_token_id))

    steps_per_epoch = math.ceil(len(train_dl) / a.accum)
    total = a.max_steps or int(steps_per_epoch * a.epochs)
    warm = max(1, int(total * a.warmup))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log = {"train": [], "val": [], "config": vars(a), "total_steps": total}
    step, micro, run_loss, run_n, t0 = 0, 0, 0.0, 0, time.time()
    log["val"].append({"step": 0, "loss": evaluate_loss(model, val_dl, device, use_amp)})
    print(f"step 0 val_loss {log['val'][-1]['loss']:.4f}")
    model.train()
    done = False
    while not done:
        for b in train_dl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**b).loss / a.accum
            scaler.scale(loss).backward()
            run_loss += float(loss.detach()) * a.accum
            run_n += 1
            micro += 1
            if micro % a.accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if not math.isfinite(run_loss / run_n) and scaler.get_scale() < 1e-4:
                raise SystemExit("loss is not finite even at a tiny loss scale: the model overflows in fp16. "
                                 "Re-run with --base-dtype fp32 (still fp16 autocast, allowed on a T4).")
            log["train"].append({"step": step, "loss": run_loss / run_n, "lr": sched.get_last_lr()[0],
                                 "epoch": round(micro / len(train_dl), 3), "elapsed_s": round(time.time() - t0, 1)})
            run_loss, run_n = 0.0, 0
            if step % 5 == 0:
                print(f"step {step}/{total} loss {log['train'][-1]['loss']:.4f} lr {log['train'][-1]['lr']:.2e} "
                      f"{time.time() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == total:
                log["val"].append({"step": step, "loss": evaluate_loss(model, val_dl, device, use_amp)})
                print(f"step {step} val_loss {log['val'][-1]['loss']:.4f}", flush=True)
            if step >= total:
                done = True
                break

    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    (out / "run_config.json").write_text(json.dumps({**vars(a), "trainable_params": sum(p.numel() for p in params),
                                                     "train_time_s": round(time.time() - t0, 1),
                                                     "device": torch.cuda.get_device_name(0) if cuda else "cpu"}, indent=1))
    plot(log, out / "loss_curve.png")
    print(f"saved adapter to {out}")


def plot(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([x["step"] for x in log["train"]], [x["loss"] for x in log["train"]], label="train loss", lw=1.2)
    ax.plot([x["step"] for x in log["val"]], [x["loss"] for x in log["val"]], "o-", label="validation loss", lw=1.5)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy (answer tokens)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(f"{Path(log['config']['model']).name} {'QLoRA' if log['config']['qlora'] else 'LoRA'} r={log['config']['r']}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
