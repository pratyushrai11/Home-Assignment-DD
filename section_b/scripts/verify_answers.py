"""Numerically verify answers.md Q1-Q3 (builds the architecture on the meta device, no download)."""
import math

import torch
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

cfg = Qwen2Config(hidden_size=1536, num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2,
                  intermediate_size=8960, vocab_size=1000)
with init_empty_weights():
    model = Qwen2ForCausalLM(cfg)
lcfg = LoraConfig(r=8, lora_alpha=16, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lcfg)
total = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
layer0 = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and ".layers.0." in n)
print("Q1 per layer:", layer0, " total:", total)
print("Q2 alpha/r =", 16 / 8, " alpha/sqrt(r) =", round(16 / math.sqrt(8), 4))
torch.manual_seed(0)
q, k = torch.randn(200000, 128), torch.randn(200000, 128)
dots = (q * k).sum(-1)
print("Q3 empirical std of q.k:", round(dots.std().item(), 3), " theory sqrt(128) =", round(math.sqrt(128), 3),
      " after /sqrt(d_k):", round((dots / math.sqrt(128)).std().item(), 3))
