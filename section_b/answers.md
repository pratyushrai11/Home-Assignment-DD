# Section B: Answers to Q1–Q4

Model: hidden size d = 1536, 28 layers, 12 query heads, 2 key/value heads, head size 128,
MLP size 8,960, LoRA r = 8, alpha = 16, applied to q, k, v, o, gate, up and down (no biases).

All numbers below were checked with `python scripts/verify_answers.py`. That script builds this
exact architecture on PyTorch's meta device, applies PEFT LoRA and counts the parameters. It prints
`Q1 per layer: 329728  total: 9232384`.

## Q1. Trainable LoRA parameters

A LoRA adapter on a linear layer `W (out × in)` adds `A (r × in)` and `B (out × r)`, so it has
**r · (in + out)** parameters.

Projection shapes (in → out):

| Module | in | out | r·(in+out) |
|---|---|---|---|
| q_proj | 1536 | 12 × 128 = 1536 | 8 × 3072 = **24,576** |
| k_proj | 1536 | 2 × 128 = 256 | 8 × 1792 = **14,336** |
| v_proj | 1536 | 2 × 128 = 256 | 8 × 1792 = **14,336** |
| o_proj | 1536 | 1536 | 8 × 3072 = **24,576** |
| gate_proj | 1536 | 8960 | 8 × 10496 = **83,968** |
| up_proj | 1536 | 8960 | 8 × 10496 = **83,968** |
| down_proj | 8960 | 1536 | 8 × 10496 = **83,968** |

Per layer: 24,576 + 14,336 + 14,336 + 24,576 + 3 × 83,968 = 77,824 + 251,904 = **329,728**.

Total: 329,728 × 28 = **9,232,384 trainable parameters** (about 9.2 M). That is roughly 0.6% of a
~1.5 B-parameter model with these dimensions.

## Q2. Scaling factors

- LoRA scaling: alpha / r = 16 / 8 = **2.0**
- rsLoRA scaling: alpha / √r = 16 / √8 = 16 / 2.828 = **5.657**

The rsLoRA factor keeps the size of the update stable as r grows. With alpha/r, the update
shrinks like 1/r, so high-rank adapters learn slower.

## Q3. Why divide attention scores by √d_k?

If the components of q and k are independent, with mean 0 and variance 1, then
q·k = Σᵢ qᵢkᵢ is a sum of d_k terms. Each term has mean 0 and variance 1, so

Var(q·k) = d_k  →  std(q·k) = √d_k = √128 ≈ **11.31**.

Without scaling, the logits have a spread of about ±11. Softmax then saturates: one key gets
almost all the weight, and the gradients for the other keys become close to 0. Dividing by
√d_k brings the variance back to 1, so softmax works in its sensitive range and training stays
stable whatever the head size. A simulation in `verify_answers.py` gives std 11.29 before
scaling and 0.998 after.

## Q4. QLoRA: what is 4-bit, what is 16-bit, NF4, double quantization

- **Stored in 4-bit:** the frozen weights of the pretrained base model's linear layers
  (attention and MLP projections), in NF4. They are never updated. For each matmul they are
  dequantized on the fly to the 16-bit compute dtype. Small parts such as layer norms (and
  usually the embeddings and LM head) stay in 16-bit, but they are frozen too.
- **Trained in 16-bit:** only the LoRA adapter matrices A and B. Activations and the
  computation run in BF16 or FP16; on a T4 that means FP16. Gradients flow *through* the
  dequantized 4-bit weights into A and B. Paged optimizers move optimizer state to CPU memory
  when GPU memory spikes.
- **NF4 (4-bit NormalFloat):** pretrained weights are roughly normally distributed. NF4 places
  its 16 levels at the quantiles of a standard normal distribution, so each level is used about
  equally often. That is information-theoretically optimal for normal data, and more accurate
  than uniform INT4 or FP4. Weights are quantized in blocks of 64: each block is scaled by its
  absmax into [-1, 1] and mapped to the nearest NF4 level. Zero is represented exactly.
- **Double quantization:** the per-block absmax constants are themselves quantized. Normally
  there is one FP32 constant per 64 weights, which costs 32/64 = 0.5 bit per parameter. QLoRA
  quantizes these constants to 8-bit FP, in blocks of 256 with one FP32 second-level constant
  per block. The cost becomes 8/64 + 32/(64·256) ≈ 0.127 bit per parameter, a saving of about
  **0.37 bit per parameter** (about 3 GB for a 65 B model).
