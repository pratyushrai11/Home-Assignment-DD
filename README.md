# Digital Darwin — Home Assignment

| Section | Folder | Contents |
|---|---|---|
| A | `section_a/` | Multi-agent invoice matching with 3 MCP servers (`mcp` 2.3.0, stdio), data, 20 test cases, eval: see `section_a/README.md` |
| B | `section_b/` | GST header-extraction dataset, LoRA fine-tune of Qwen3-1.7B, `scratch.py` LoRALinear, `answers.md`: see `section_b/README.md` |
| C | `section_c/` | System design (Word): `Ishan_section_c.docx` (+ the script and diagram source that built it) |

Python 3.11 for both code sections; each has its own `requirements.txt` (exact versions) and `.env.example`.
Model weights (LoRA adapter) are on Hugging Face, not in this repo: https://huggingface.co/pratyush1106/qwen3-1.7b-gst-header-lora
