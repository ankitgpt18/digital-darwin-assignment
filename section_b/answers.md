# Section B: Conceptual & Quantitative Questions

**Given Model Specification:**
- Hidden size ($d_{\text{model}}$) = $1536$
- Layers ($L$) = $28$
- Query heads ($n_q$) = $12$, Key/Value heads ($n_{kv}$) = $2$, Head size ($d_k$) = $128$
  - Note: $n_q \times d_k = 12 \times 128 = 1536$, and $n_{kv} \times d_k = 2 \times 128 = 256$.
- MLP intermediate size ($d_{\text{ff}}$) = $8960$
- LoRA rank $r = 8$, $\alpha = 16$, applied to `q`, `k`, `v`, `o`, `gate`, `up`, and `down` projections (no biases).

---

## Q1. Trainable LoRA Parameters (Per Layer & Total)

For a linear projection $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, a rank-$r$ LoRA adapter adds two matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$, so the number of trainable parameters for that projection is:
$$\text{Params}(d_{\text{in}}, d_{\text{out}}, r) = r \cdot (d_{\text{in}} + d_{\text{out}})$$

Computing each projection in one transformer layer ($r = 8$):

| Projection | $d_{\text{in}}$ | $d_{\text{out}}$ | Formula $8 \times (d_{\text{in}} + d_{\text{out}})$ | LoRA Params |
| :--- | :---: | :---: | :---: | :---: |
| `q_proj` | $1536$ | $1536$ | $8 \times 3072$ | $24,576$ |
| `k_proj` | $1536$ | $256$ | $8 \times 1792$ | $14,336$ |
| `v_proj` | $1536$ | $256$ | $8 \times 1792$ | $14,336$ |
| `o_proj` | $1536$ | $1536$ | $8 \times 3072$ | $24,576$ |
| `gate_proj` | $1536$ | $8960$ | $8 \times 10496$ | $83,968$ |
| `up_proj` | $1536$ | $8960$ | $8 \times 10496$ | $83,968$ |
| `down_proj` | $8960$ | $1536$ | $8 \times 10496$ | $83,968$ |

- **Trainable LoRA parameters per layer:**
  $$24{,}576 + 14{,}336 + 14{,}336 + 24{,}576 + 83{,}968 + 83{,}968 + 83{,}968 = \mathbf{329{,}728}$$
- **Total trainable LoRA parameters across all 28 layers:**
  $$28 \times 329{,}728 = \mathbf{9{,}232{,}384} \quad (\approx 9.23\text{M parameters})$$

---

## Q2. LoRA Scaling Factor vs. rsLoRA Scaling Factor

- **Standard LoRA scaling factor:**
  $$s_{\text{LoRA}} = \frac{\alpha}{r} = \frac{16}{8} = \mathbf{2.0}$$
- **Rank-Stabilized LoRA (rsLoRA) scaling factor:**
  $$s_{\text{rsLoRA}} = \frac{\alpha}{\sqrt{r}} = \frac{16}{\sqrt{8}} = \frac{16}{2\sqrt{2}} = 4\sqrt{2} \approx \mathbf{5.6569}$$

*(Why rsLoRA uses $\alpha/\sqrt{r}$: Standard $\alpha/r$ causes adapter updates and gradients to shrink too aggressively as rank $r$ increases, limiting the benefit of higher ranks; scaling by $\alpha/\sqrt{r}$ preserves stable output variance and gradient norms across ranks.)*

---

## Q3. Why Divide Attention Scores by $\sqrt{d_k}$, and Standard Deviation at $d_k = 128$

1. **Variance & Standard Deviation of $q \cdot k$:**
   Suppose the components $q_i, k_i$ ($i = 1, \dots, d_k$) are independent random variables with mean $0$ and unit variance ($\operatorname{Var}(q_i) = \operatorname{Var}(k_i) = 1$). Then for each product term:
   $$\mathbb{E}[q_i k_i] = \mathbb{E}[q_i]\mathbb{E}[k_i] = 0, \qquad \operatorname{Var}(q_i k_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - (\mathbb{E}[q_i k_i])^2 = 1 \cdot 1 - 0 = 1$$
   Summing over $d_k$ independent terms:
   $$\operatorname{Var}(q \cdot k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k \implies \sigma(q \cdot k) = \sqrt{d_k}$$
   At $d_k = 128$:
   $$\sigma(q \cdot k) = \sqrt{128} = 8\sqrt{2} \approx \mathbf{11.3137}$$

2. **Why divide by $\sqrt{d_k}$:**
   Without scaling, the dot-product logits have standard deviation $\approx 11.31$, meaning many scores take large positive or negative magnitudes. Feeding large-magnitude logits into $\operatorname{softmax}$ pushes it into saturated regimes where softmax outputs approach $0$ or $1$ and the Jacobian $\operatorname{diag}(p) - pp^\top$ produces **vanishingly small gradients**, stalling learning. Dividing by $\sqrt{d_k}$ normalizes the attention score variance back to $1$, keeping gradients healthy.

---

## Q4. QLoRA Weight Precision, NF4, and Double Quantization

- **Stored in 4-bit (frozen) vs. Trained in 16-bit:**
  - **4-bit (NF4, frozen):** All quantized pretrained base model linear weights ($W_0$) are stored in 4-bit NF4 in GPU VRAM and dequantized on-the-fly to 16-bit (`fp16`/`bf16`) during matrix multiplications.
  - **16-bit (trainable):** The low-rank LoRA adapter weights ($A$ and $B$), their activations/gradients, and non-quantized norms/embeddings (if any) are maintained and updated in 16-bit (`fp16` on T4, or `bf16` on Ampere+). Gradients backpropagate through the dequantized base weights only to update the 16-bit LoRA adapters.
- **NF4 (4-bit NormalFloat):**
  - An information-theoretically optimal 4-bit quantization format designed for weights drawn from a zero-centered normal distribution $\mathcal{N}(0, \sigma^2)$.
  - Instead of uniformly spaced buckets (like INT4), NF4 computes 16 quantization levels from equal-probability quantiles of $\mathcal{N}(0, 1)$ (normalized to $[-1, 1]$), so every bin represents an equal expected fraction of weights, minimizing average quantization distortion.
- **Double Quantization (DQ):**
  - Blockwise 4-bit quantization (typically block size $64$) stores one 32-bit float (`fp32`) scaling factor per block, adding $32/64 = 0.5$ bits per parameter of metadata overhead.
  - Double quantization applies a **second quantization** step to those `fp32` scaling factors themselves, quantizing them to 8-bit floats (`fp8`) in blocks of $256$, which reduces scale overhead from $0.5$ bits/param to $8/64 + 32/(64 \times 256) \approx \mathbf{0.127}$ bits/param (saving $\approx 0.373$ bits per parameter).
