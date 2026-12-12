# Section B — Questions

Model: hidden size d = 1536, 28 layers, 12 query heads, 2 key/value heads, head size 128,
MLP size 8,960, LoRA r = 8, alpha = 16, on q, k, v, o, gate, up, down (no biases).
(This is the shape of Qwen2.5-1.5B.) The numbers below were also checked with a short Python script.

## Q1. Trainable LoRA parameters

A LoRA adapter on a linear layer W (out × in) adds A (r × in) and B (out × r), so it trains
**r · (in + out)** parameters.

Projection sizes:
* q: 1536 → 12 × 128 = 1536
* k, v: 1536 → 2 × 128 = 256 (grouped-query attention: only 2 KV heads)
* o: 1536 → 1536
* gate, up: 1536 → 8960;  down: 8960 → 1536

| module | in → out | r · (in + out) |
|---|---|---|
| q_proj | 1536 → 1536 | 8 × 3072 = 24,576 |
| k_proj | 1536 → 256 | 8 × 1792 = 14,336 |
| v_proj | 1536 → 256 | 8 × 1792 = 14,336 |
| o_proj | 1536 → 1536 | 8 × 3072 = 24,576 |
| gate_proj | 1536 → 8960 | 8 × 10496 = 83,968 |
| up_proj | 1536 → 8960 | 8 × 10496 = 83,968 |
| down_proj | 8960 → 1536 | 8 × 10496 = 83,968 |
| **per layer** | | **329,728** |

Attention: 24,576 + 14,336 + 14,336 + 24,576 = 77,824. MLP: 3 × 83,968 = 251,904.
Per layer: 77,824 + 251,904 = **329,728**.
Total: 329,728 × 28 = **9,232,384 ≈ 9.23 M** trainable parameters.

For scale: these seven projections hold 46,792,704 frozen weights per layer (1.31 B over 28 layers),
so LoRA trains about 0.70% of them.

## Q2. Scaling factors

* LoRA: alpha / r = 16 / 8 = **2.0**
* rsLoRA: alpha / √r = 16 / √8 = 16 / 2.828 = **5.657**

The update is ΔW = scale · B A. rsLoRA uses √r so that the size of the update does not shrink as r
grows. With alpha / r, a higher rank gets a smaller effective learning rate.

## Q3. Why divide attention scores by √d_k

For one query q and key k with d_k independent entries, each with mean 0 and variance 1:
q·k = Σ qᵢkᵢ, and each term has mean 0 and variance E[qᵢ²]E[kᵢ²] = 1·1 = 1. The terms are
independent, so Var(q·k) = d_k.

With d_k = 128: Var = 128, so **std(q·k) = √128 ≈ 11.31**.

Scores with a spread of about ±11 push softmax into saturation. One key gets almost all the
weight, the softmax output is nearly one-hot, and its gradients become tiny (the softmax Jacobian
p(1−p) is close to 0), so training is slow and unstable. Dividing by √d_k = 11.31 brings the scores
back to variance 1 for any head size. Softmax then stays in a range where it is smooth and has
useful gradients, and the same learning-rate and initialisation choices work for different head
sizes.

## Q4. QLoRA: what is 4-bit, what is 16-bit, NF4 and double quantization

* **Stored in 4-bit (NF4), frozen:** the pretrained weights of the base model's linear layers
  (attention and MLP projections). For each matmul they are dequantized on the fly to the 16-bit
  compute dtype. Gradients flow *through* them to the input, but they are never updated and have no
  optimizer state.
* **Trained in 16-bit:** the LoRA adapters A and B (bf16, or fp16 on a T4; in practice the master
  copy is often kept in fp32 with fp16 autocast). Only these get gradients and optimizer state (the
  paper uses paged optimizers to avoid out-of-memory spikes). Small layers such as norms and
  embeddings are usually left unquantized.
* **NF4 (4-bit NormalFloat):** pretrained weights are roughly normally distributed. NF4 has 16
  levels placed at quantiles of a standard normal (with an exact 0), so each level covers about the
  same share of the weights. That is information-theoretically optimal for normal data and more
  accurate than uniform INT4 or FP4. Weights are split into blocks of 64, each block is divided by
  its absolute maximum so it lies in [−1, 1], and each value is stored as the 4-bit index of the
  nearest NF4 level.
* **Double quantization:** each block of 64 weights needs one fp32 scale, i.e. 32/64 = 0.5 extra
  bits per parameter. Double quantization quantizes these scales again to 8-bit, in blocks of 256
  scales with one fp32 constant each: 8/64 + 32/(64·256) = 0.127 bits per parameter. That saves
  about 0.37 bits per parameter, roughly 3 GB on a 65B model.
