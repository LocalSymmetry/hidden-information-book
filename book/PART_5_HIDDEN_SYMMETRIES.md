# PART V — HOW TO CHANGE A NEURAL NETWORK WITHOUT LOSING WHAT MATTERS

In Parts I–IV, we studied how data models and neural networks preserve, learn, and certify hidden information. Now we look *inside* a trained neural network and ask the dual engineering question: **how much of what a network stores in its weights and intermediate states is genuine computation, and how much can we reshape, quantize, or reuse across repeated passes without breaking the answers that matter?**

Part V bridges continuous linear algebra (gauges and Schur complements) to discrete real-world deployment — culminating in two discoveries from live LLM experiments: the **$0.0004\%$ attention-sink quantization collapse** (Chapter 17) and **equal-storage paired codebooks & finite loop horizons** (Chapter 18).

---

## Chapter 15 — Different Parameters, the Same Computation
### *Operator-Quotient Gauges, $\mathrm{GL}_d$ Hankel Balancing, and Exact Latent Truncation*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Two neural networks compute the exact same floating-point function, yet one loses $5{,}000\%$ more accuracy than the other when compressed or truncated.
> - **Hidden Cause:** Invertible internal coordinate changes $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ leave exact real arithmetic untouched while radically distorting activation scales relative to downstream loss sensitivity.
> - **Core Law (`Q.3 / Q.3b` Hankel Balancing):** Across all invertible gauges $M \in \mathrm{GL}_d$, per-channel and per-row continuous risk obeys the exact lower bound $\frac{1}{d}(\sum_j \sigma_j)^2$, attained by $M^* = H_d M_{\mathrm{bal}}$ where $\sigma_j = \sqrt{\lambda_j(PQ)}$ are the gauge-invariant Hankel singular values; dropping modes $j > r$ in the balanced basis incurs exact MSE $\sum_{j>r}\sigma_j^2$.
> - **5-Minute Check:** Verify that a candidate gauge strictly commutes with every nonlinearity, normalization, RoPE rotation, and tied weight before claiming exact functional equivalence.

#### Opening Failure & Intuition

Compare two tiny 1D two-layer networks computing $y = w_2 (w_1 x)$:
- **Network A:** $w_1 = 1000$, $w_2 = 0.001$.
- **Network B:** $w_1 = 1$, $w_2 = 1$.

In exact real arithmetic, both compute $y = x$ identically. Now add coarse rounding noise $+0.05$ to every weight:
- **Network B:** $1.05 \times 1.05 = 1.1025$ (10% error).
- **Network A:** $1000 \times 0.05 = 50.0$ — a **$5{,}000\%$ explosion!**

Both models lived in the same exact function-equivalence fiber, yet Network A picked a catastrophic internal coordinate system.

#### Exact Mathematics Built From Basics

For any bilinear bridge $Y = W_2\,\mathcal{A}(W_1 X)$, whenever an invertible matrix $M \in \mathrm{GL}_d(\mathbb{R})$ commutes with $\mathcal{A}$, replacing $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ leaves $Y$ mathematically identical with **zero extra FLOPs and zero extra parameters** at inference time. This is an exact **gauge symmetry**.

Where do exact gauges survive inside modern Transformers?
1. **Attention `V–O` Bridge (Full $\mathrm{GL}_{d_v}$):** Because attention computes a weighted sum $O_h \sum_i p_i(W_{V,h} x_i) = (O_h M^{-1})\sum_i p_i(M W_{V,h} x_i)$, **every** invertible $d_v \times d_v$ matrix $M$ is exact — unobstructed by RoPE, QK-Norm, GQA, or FlashAttention!
2. **RMSNorm Fan-Out Positive Diagonal:** Positive diagonal scalings pushed out of RMSNorm into adjacent projections.
3. **SwiGLU Neuron Permutations & Inverse Diagonals:** Reordering and inversely scaling `(W_up, W_down)` preserves SwiGLU identically.
4. **RoPE Pair Centralizer:** Inside Rotary Position Embeddings, each 2D frequency pair commutes only with $\mathbb{R}_{>0}\cdot\mathrm{SO}(2)$ (not general $\mathrm{GL}_d$!).

To choose the optimal continuous coordinate system on a $\mathrm{GL}_d$ bridge, measure activation covariance $P := \mathbb{E}[v v^\top]$ and downstream output sensitivity $Q := W_2^\top \Gamma W_2$. Under $M$, they transform oppositely ($\widetilde P = M P M^\top$, $\widetilde Q = M^{-\top} Q M^{-1}$), so $\widetilde P \widetilde Q = M(PQ)M^{-1}$ preserves the **Hankel singular values** $\sigma_j := \sqrt{\lambda_j(PQ)}$.

> **Theorem 15.1 (Optimal $\mathrm{GL}_d$ Balanced-Hadamard Gauge & Exact Latent Truncation — `Q.3 / Q.3b`).**
> 1. *Global Continuous Lower Bound:* For every $M \in \mathrm{GL}_d(\mathbb{R})$, both per-channel risk $J_{\mathrm{chan}}(M) = \sum_j \widetilde P_{jj}\widetilde Q_{jj}$ and per-row risk $J_{\mathrm{row}}(M) = \frac{1}{d}\operatorname{Tr}(\widetilde P)\operatorname{Tr}(\widetilde Q)$ satisfy
>    $$J_{\mathrm{chan}}(M),\; J_{\mathrm{row}}(M) \;\ge\; \frac{1}{d}\left(\sum_{j=1}^d \sigma_j\right)^2,$$
>    attained by diagonalizing $P^{1/2} Q P^{1/2} = U \Sigma^2 U^\top$, setting $M_{\mathrm{bal}} := \Sigma^{1/2} U^\top P^{-1/2}$ (so $\widetilde P = \widetilde Q = \Sigma$), and rotating by any flat orthogonal Hadamard matrix $H_d$: $M^* = H_d M_{\mathrm{bal}}$.
> 2. *Why Pure Orthogonal Rotations Can Lose:* An orthogonal rotation alone gives $\frac{1}{d}\operatorname{Tr}(P)\operatorname{Tr}(Q)$, losing by $\frac{\operatorname{Tr}(P)\operatorname{Tr}(Q)}{(\sum \sigma_j)^2} \ge 1$ whenever large activation outliers sit in low-sensitivity directions!
> 3. *Exact Latent Truncation (`Q.3b`):* Dropping channels $j > r$ in the balanced basis $M_{\mathrm{bal}}$ reduces stored value width $d_v \to r$ with exact downstream MSE $\mathcal{E}_{\mathrm{trunc}}(r) = \sum_{j=r+1}^d \sigma_j^2$.

#### When This Works — and Where It Breaks
- **Strengths:** Exploits exact zero-FLOP coordinate freedom on `V–O` bridges and delivers optimal continuous latent truncation (used directly for KV-cache compression in Chapter 20!).
- **Limitations & Failure Boundaries:** (1) **Never assume a gauge is legal without checking every architectural seam** — nonlinearities, RMSNorm $\epsilon$, RoPE rotations, and tied input/output embeddings break arbitrary $\mathrm{GL}_d$ maps. (2) **Crucial warning (proved next in Chapter 16):** Continuous gauge optimality does **NOT** automatically carry over to fixed discrete vector-quantization codebooks!

#### Practitioner Checklist & Next Bridge
- **Verify exact pre-quantization logit identity** (max abs error, mean KL, top-1 agreement — not just perplexity!) whenever fusing a gauge into model weights, and never accidentally untie `lm_head`.
- *Next:* What happens when continuous weights actually meet a **discrete finite codebook**? Chapter 16 derives conditional least-squares quantization (`Q.2`) and proves why equivalent real-valued networks quantize completely differently (`Q.DISC-A`).

---

## Chapter 16 — Quantization Is a Discrete Decision Problem
### *Schur Complements, 2D Kronecker-GPTQ, Compensation-Shadow Inversion, and Why Equivalent Models Quantize Differently*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Applying theoretically "lossless" Hadamard rotations or norm-folding gauges before stock `llama.cpp` IQ quantization **destroys** perplexity (`+288%` to `+1,362%`), even though the exact same idea *improved* PyTorch GPTQ (`-3.97%`).
> - **Hidden Cause:** Discrete projection onto a fixed codebook $\mathcal{C}$ is gauge-equivariant **only** if the codebook transforms as $\mathcal{C}' = G\mathcal{C}$ (`Q.DISC-A`); meanwhile uncompensated Round-To-Nearest wastes bits on correlated layers that conditional least squares (Schur complements) absorb almost for free.
> - **Core Law (`Q.2` & `Q.DISC-A`):** Exact 2D causal error propagation satisfies $\operatorname{Tr}(\Gamma(W-Q)H(W-Q)^\top) = \sum_{i,j}\tilde S_i S_j \delta_{ij}^2$ (Schur conditional variances $S_j = \operatorname{Var}(x_j \mid x_{>j})$); gauge utility is strictly conditional on the discrete codebook and encoder.
> - **5-Minute Check:** Optimize the *encoder* inside the native target codebook space first; never transplant a PyTorch rotation blindly into a fixed GGUF superblock quantizer.

#### Opening Failure & Intuition

Two correlated inputs $(x_1, x_2)$ have covariance $H = \begin{pmatrix} 1 & 0.99 \\ 0.99 & 1 \end{pmatrix}$. You round weight $w_1$ with error $\delta_1 = w_1 - q_1$. Independent Round-To-Nearest (RTN) eats full marginal variance $1.0\,\delta_1^2$. Yet $w_2$ has not been rounded yet! Shifting $w_2$ by $\Delta_2^* = -\frac{H_{12}}{H_{22}}\delta_1 = -0.99\,\delta_1$ slashes the squared output error from $1.0\,\delta_1^2$ to $(1 - 0.99^2)\delta_1^2 = \mathbf{0.0199\,\delta_1^2}$ — a **$50\times$ drop**! That surviving conditional variance $S_1 = H_{11} - H_{12} H_{22}^{-1} H_{21} = \operatorname{Var}(x_1 \mid x_2)$ is the **Schur complement**.

Now witness a stunning real-world failure from our `Qwen/Qwen3-4B` native GGUF quantization benchmarks (relative to untouched BF16 `A_raw`, `WT103 PPL = 14.0373`):

| Pre-Quantization Gauge Transform | Stock Native `IQ2_XS` PPL Change | Stock Native `IQ3_XXS` PPL Change | Interpretation |
|---|---:|---:|---|
| SwiGLU permutation | `+7.84%` | `+2.10%` | Worse |
| F1 weight-RMS equalization | `+0.43%` | `+0.038%` | Practical null |
| F2 AWQ-style scaling | — | `+2.62%` | Worse |
| Norm folding *(+0.778 GB untied confound)* | `+288.7%` | `+88.8%` | Catastrophic |
| Signed Paley *(+0.778 GB confound)* | `+283.3%` | `+66.4%` | Catastrophic |
| Block Hadamard *(+0.778 GB confound)* | **`+1362.6%`** | `+137.7%` | Catastrophic |
| *Contrast: PyTorch Orthogonal Hadamard + 1D `PA-GPTQ` (`3.0 bpw`)* | *`13.569 → 13.030` (`-3.97%`)* | — | *Improved in PyTorch!* |

How could a gauge that preserved BF16 perplexity (and helped compensated PyTorch!) catastrophically wreck stock native `llama.cpp` IQ quantization?

#### Exact Mathematics Built From Basics

##### 1. Exact Classification of Gauge-Equivariant Discrete Projection (`Q.DISC-A`)
Let $\mathcal{C} \subset \mathbb{R}^n$ be a finite nonempty codebook, $M \succ 0$ a curvature metric, and $P_{\mathcal{C}, M}(w) := \arg\min_{c \in \mathcal{C}}(w - c)^\top M(w - c)$ the optimal discrete encoder. For invertible $G$, transport the metric as $M' = G^{-\top} M G^{-1}$.

> **Theorem 16.1 (Gauge-Equivariant Discrete Projection — `Q.DISC-A`).**
> *Discrete projection commutes with the gauge — $P_{\mathcal{C}', M'}(Gw) = G P_{\mathcal{C}, M}(w)$ for every $w \in \mathbb{R}^n$ — **if and only if** the codebook itself transforms as*
> $$\mathcal{C}' = G\,\mathcal{C}.$$

*Whiteboard proof (4 lines) + 1-line Counterexample:* If $\mathcal{C}' = G\mathcal{C}$, distances match identically: $(Gw - Gc)^\top M'(Gw - Gc) = (w - c)^\top M(w - c)$. Conversely, evaluating at every $w \in \mathcal{C}$ forces unique zero-distance minimizer $Gw \in \mathcal{C}'$, and applying $G^{-1}$ gives $\mathcal{C}' = G\mathcal{C}$. $\square$
**One-dimensional counterexample:** On $\mathcal{C} = \{-1, 0, 1\}$, $Q(0.4) = 0$, yet scaling by $G = 2$ gives $Q(2 \cdot 0.4)/2 = Q(0.8)/2 = \mathbf{0.5 \neq 0}$!

In stock `llama.cpp`, `IQ2_XS` uses fixed 256-weight superblocks, shared FP16 scales, and discrete vector lattice grids — **$\mathcal{C}$ stays fixed while $G$ rotates $W$!** Meanwhile diagonal `imatrix` statistics are blind to rotated correlations. The lesson is sharp: **gauge utility is conditional on the discrete codebook and encoder.**

##### 2. 2D Kronecker-GPTQ & Compensation-Shadow Inversion (`Q.2`, `Q.2b`, `Q.8`)
With inverse Cholesky factors $U^\top U = H^{-1}$ (input columns) and $V^\top V = \Gamma^{-1}$ (output rows), conditional Schur variances $S_j = U_{jj}^{-2}$ and $\tilde S_i = V_{ii}^{-2}$ yield:
1. **Exact 2D Causal Kronecker-GPTQ (`Q.2`, `[FORMALIZED]`):** Propagating both column errors rightward and row errors downward obeys $W - Q = V^\top E U$ and
   $$\operatorname{Tr}\!\bigl(\Gamma(W - Q)H(W - Q)^\top\bigr) = \sum_{i=1}^m \sum_{j=1}^n \tilde S_i\, S_j\, \delta_{ij}^2$$
   identically for ANY rounding grid (`1.26e-14` relative error in FP64, cutting loss `56%` below 1D-GPTQ and `84%` below RTN).
2. **Compensation-Shadow Inversion (`Q.2b`, `[FORMALIZED]`):** Because $\sum_j H_{jj} = \operatorname{Tr}(H)$ while $\prod_j S_j = \det(H)$, strongly correlated/spiky layers have $\sum S_j \ll \operatorname{Tr}(H)$ (GPTQ absorbs their rounding error almost for free!), whereas isotropic high-entropy layers have $S_j = H_{jj}$ (uncompensable!). Naive RTN/`imatrix` bit allocation prices $\operatorname{Tr}(H)$, wasting bits on spiky layers and suffering **`4.50×` worse** actual GPTQ error at matched `2.50 bpw`.
3. **Balanced-GMD (`Q.8`, `[FORMALIZED]`):** Equalizing conditional pivots via Geometric-Mean Decomposition (`R_GMD`) improves the continuous compensated surrogate floor from arithmetic mean to geometric mean by $(\mathrm{AM}(\sigma)/\mathrm{GM}(\sigma))^2$ — though again, discrete shared-scale codebooks must be tested directly on actual packed error!

#### When This Works — and Where It Breaks
- **Strengths:** Explains *both* why conditional least squares slashes quantization distortion AND why real-arithmetic gauges fail when mismatched to fixed discrete vector codebooks.
- **Limitations & Failure Boundaries:** (1) `Q.2` is exact for the *local quadratic surrogate* $\operatorname{Tr}(\Gamma E H E^\top)$, NOT exact for end-to-end model KL! (2) Even continuous post-quantization ridge repair (`PA-AM` on SwiGLU `down_proj`) regressed slightly (`0.35524 → 0.39048` on `V`) once projected back onto discrete 2-bit GGML codebooks.

#### Practitioner Checklist & Next Bridge
- **Keep the original BF16 parameterization as your default starting point for stock native GGUF quantization**; optimize the *encoder* inside the native codebook space first.
- **Price compensated bit allocation by post-compensation Schur residual, never raw `Tr(H)`.**
- *Next:* What happens when you build the optimal native-codebook Hessian-compensated encoder (`encE`) — it cuts local reconstruction error by **52.7%** across every tensor — and **explodes full-model KL by `+18.4%`**? Chapter 17 solves the crime scene.

---

## Chapter 17 — The Token That Was Almost Invisible
### *The $0.0004\%$ Attention-Sink Collapse, Stratified Trace-Normalized Curvature, Matched-Byte Wins, MILP Regret, and KL vs. Decision Margins*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A native Hessian-compensated `IQ2_XS` quantizer cuts calibration reconstruction error by **$-52.7\%$** (all `252/252` tensors) and unseen validation reconstruction error by **$-46.9\%$**, **yet blows up full-model validation KL by $+18.4\%$ and perplexity from `20.82 → 32.55`!**
> - **Hidden Cause:** Token position $t = 0$ (the attention sink) accounted for only $13/32{,}768 = 0.04\%$ of calibration tokens AND had $10\times$ smaller RMS — receiving just **`0.0004%` of unweighted $H_0$'s trace** while holding massive downstream attention influence amplified by per-head RMSNorm ($1/r(k)$).
> - **Core Law (`Q.2-SINK`, `Q.RD`, `Q.KL-FLIP`):** Reweighting strata by trace-normalized downstream sensitivity ($\omega_g^\star = L_g / \sum L_j$) rescues `attn_k` with **zero extra data** and slashes matched-byte KL by **`21%–38%`**; simultaneously, `Q.RD` ($L(\widehat a) \le \min L + 2\epsilon$) explains why noisy MILP reallocation regresses, and `Q.KL-FLIP` proves why lower KL never automatically guarantees higher multiple-choice accuracy.
> - **5-Minute Check:** Isolate failing projections via single-suffix swaps, stratify calibration Hessians by prefix position ($t = 0$, $t = 1..3$, body), and always track **both** KL and downstream decision margins (`MMLU-Pro`).

#### Opening Failure & Intuition

If you take away only one empirical story from this entire book, make it this one.

We built a GPU-accelerated, native-GGML Hessian-compensated encoder (`encE` with `Block-256 + Rank-32` Woodbury compensation + subgroup refinement) targeting `Qwen/Qwen3-4B` at **exact zero extra bytes** (`1,348,143,104 B`) against stock `llama-quantize --imatrix` (`L_IQ2_XS`) on the exact same frozen 32,768-token 5-domain calibration stream `C`.

On our very first run using the textbook unweighted token-average Hessian $H_0 = \frac{1}{N}\sum_t x_t x_t^\top$, something baffling happened:
- Calibration reconstruction error under $H_0(C)$: **`-52.7%`** (won on **`252 / 252`** tensors!).
- *Unseen* validation reconstruction error under $H_0(V_{\mathrm{short}})$: **`-46.9%`** (won on **`7 / 7`** tensor types!).
- **Full-model `V_short` KL:** **exploded `+18.4%`** (`0.57246 → 0.67791`), and `WT103/test` PPL crashed from **`20.82 → 32.55`**!

Notice why this was **NOT** ordinary calibration overfitting: **our encoder beat stock `L` by 46.9% even on unseen reconstruction data — it was faithfully minimizing the WRONG objective!**

Single-suffix causal swaps isolated the culprit to **one single tensor family (`attn_k`, just `1.5%` of weights!)**:
- Removing `attn_k` flipped `encE` immediately to **`-21.09%`** KL (`0.43787` vs. `V` baseline `0.55493`).
- Swapping ONLY `attn_k` blew up `V_short` KL by **`+26.52%`**!

Layer microscopy (`L = 32..35`) revealed the exact crime scene. On tokens $t > 0$, `encE` beat stock `L` cleanly (`pre_relErr 0.233 → 0.179`, `postNorm_cos 0.9697 → 0.9820`). **At token $t = 0$ (the attention-sink token)**, there were only `13` sequence starts out of `32,768` calibration tokens (`0.04%`) AND `t = 0` had $\sim 10\times$ smaller RMS:
$$\frac{13 \times (0.1)^2}{32{,}755 + 13 \times (0.1)^2} \;\approx\; 3.97 \times 10^{-6} \;=\; \mathbf{0.0004\%\text{ of }\operatorname{Tr}(H_0)!!}$$
*(Precision note: `t = 0` contributed `0.0004%` of $H_0$'s trace — do not sloppily call that a literal mathematical nullspace!)* Because `t = 0` barely registered in $H_0$, the encoder happily sacrificed `K(t = 0)` to shave tiny error off the other `99.96%` of tokens, spiking `K(t = 0)` error `2.3×` (`postNorm_cos 0.982 → 0.849`). Because *every downstream token* $t = 1 \dots T-1$ attends heavily to `K(t = 0)` — amplified by per-head `k_norm` — corrupting that `0.0004%`-energy direction poisoned the entire sequence!

<!-- FIG:fig06_attention_sink -->

#### Exact Mathematics Built From Basics

##### 1. Downstream Pullback & Attention-Key Sensitivity (`Q.2-PULLBACK`)
For teacher probabilities $p_u = \operatorname{softmax}(z_u(W))$ and perturbation $e = \operatorname{vec}(E)$ with Fisher matrix $F_u = \operatorname{diag}(p_u) - p_u p_u^\top$, second-order Taylor expansion gives:
$$\sum_u w_u D_{\mathrm{KL}}\bigl(p_u \,\|\, \operatorname{softmax}(z_u(W+E))\bigr) = \frac{1}{2} e^\top \left(\sum_u w_u J_u^\top F_u J_u\right) e + O(\|e\|^3), \qquad J_u e = \sum_t B_{ut} E x_t.$$
For a single attention head $o_u = \sum_{t \le u} \alpha_{ut} v_t$, differentiating with respect to key $k_t$ gives the exact identity:
$$\frac{\partial o_u}{\partial k_t} = \frac{\alpha_{ut}}{\sqrt{d}}(v_t - o_u) q_u^\top.$$
Now recall **Chapter 10's RMSNorm Jacobian** $DN(k) = \frac{I}{r(k)} - \frac{kk^\top}{d r(k)^3}$: tangential key errors get multiplied by **$1/r(k)$**! Put both equations together: when token $t = 0$ has tiny pre-norm RMS $r(k_0)$ (so $0.0004\%$ of $H_0$'s trace!) AND receives large attention mass $\alpha_{u,0}$ across hundreds of later positions $u \ge 1$ with $v_0 \neq o_u$, its downstream leverage is enormous despite vanishingly small input energy!

##### 2. Stratified Trace-Normalized Curvature (`Q.2-SINK-A/B`)
Partition calibration tokens into strata $g$ (here: body, $t = 0$ starts, and $t = 1..3$ early prefixes — sliced from the **exact same 32,768 tokens `C`**, zero new data!), compute $H_g = \frac{1}{N_g}\sum_{t \in g} x_t x_t^\top$, and trace-normalize each stratum to reference trace $\tau = \operatorname{Tr}(H_{\mathrm{body}})$:
$$H_\omega := \sum_g \omega_g \frac{\tau}{\operatorname{Tr}(H_g)} H_g \quad \Longrightarrow \quad \operatorname{Tr}(E H_\omega E^\top) = \sum_g \omega_g \tau \frac{\sum_{t \in g}\|Ex_t\|^2}{\sum_{t \in g}\|x_t\|^2}.$$
**`Q.2-SINK-A` (Trace Conservation):** $H_\omega$ preserves $\operatorname{Tr}(H_\omega) = \tau$ and measures a weighted sum of **stratum-relative reconstruction errors**!

> **Theorem 17.1 (Downstream Response Certificate — `Q.2-SINK-B`).** *If the linearized downstream response splits by stratum as $Ae = \sum_g A_g e$ with $\|A_g e\| \le L_g \sqrt{h_g(e)}$, then by Cauchy–Schwarz,*
> $$\|Ae\|^2 \;\le\; \left(\sum_g \frac{L_g^2}{\omega_g}\right)\left(\sum_g \omega_g h_g(e)\right),$$
> *whose prefactor is uniquely minimized at $\omega_g^\star = L_g / \sum_j L_j$ (value $(\sum_g L_g)^2$).*

In our fixed `Gnomon v2.1` intervention (weights `(0.65, 0.25, 0.10)` + fixed-intensity `80%/20%` diagonal shrinkage $H_{\mathrm{reg}} = 0.80 H_{\mathrm{sink}} + 0.20\operatorname{diag}(H_{\mathrm{sink}})$ — an empirical surrogate inspired by `Q.2-SINK-B`, not a claim that `(0.65, 0.25, 0.10)` is universally optimal!):
- Testing ONLY `attn_k` flipped `+26.52%` disaster immediately to **`-15.90%` `V` KL** (`0.46670` vs. `0.55493`, `-6.46%` WT103)!
- Applied uniformly across all 36 layers, `Block-256 + Rank-32` Nyström Woodbury recovered **`88.59%`** of Full-H's validation KL improvement (`(0.55493 - 0.35524)/(0.55493 - 0.32951)`) at `8.9×–33.8×` smaller metric memory.

##### 3. Locked 100K 5-Domain Certification — Wins AND Honest Failure Boundaries (`Qwen/Qwen3-4B`)
Evaluated on untouched `100,000` next-token positions (`T`: code, math, multilingual, prose, scientific) + `WT103/test` + `MMLU-Pro-500` (exact mean per-item answer log-prob margin difference $\Delta\bar m$):

| Format | Comparator | Byte Delta | Mean KL Impr. $I_{\mathrm{KL}}$ | `WT103` PPL | `MMLU-Pro` ($\Delta\text{acc}$, $\Delta\bar m$) | Gate |
|---|---|---:|---:|---:|---:|---|
| `IQ2_XXS` | Stock `L` (`1.241 GB`) | **`0 B`** | **`+37.96%`** `[33.0, 42.9]` | `-20.55%` | **`+4.4 pp`** (`43–21`, `+7.18 nats`) | **PASS** |
| `IQ2_XS` | Stock `L` (`1.348 GB`) | **`0 B`** | **`+25.00%`** `[23.4, 26.7]` | `-6.90%` | **`+6.6 pp`** (`49–16`, `+5.30 nats`) | **PASS** |
| `Q4_K_M` | Stock `L` (`2.491 GB`) | **`0 B`** | **`+21.47%`** `[19.0, 23.9]` | `-4.00%` | **`+3.8 pp`** (`25–6`, `+0.75 nats`) | **PASS** |
| **`IQ3_XXS`** | **Stock `L` (`1.664 GB`)** | **`0 B`** | **`+25.10%`** `[23.6, 26.6]` | `-3.71%` | **`-3.6 pp`** (`30–48`, `-1.17 nats`) | **`FAIL`** |
| `IQ2_XXS` | Unsloth `U` | `-8.7 MB` | **`+40.11%`** `[34.8, 45.3]` | `-25.92%` | `+3.2 pp` (`55–39`, `+10.73 nats`) | **PASS** |
| `IQ3_XXS` | Unsloth `U` | `-4.2 MB` | **`+30.83%`** `[29.5, 32.2]` | `-8.96%` | `+1.2 pp` (`29–23`, `+0.71 nats`) | **PASS** |
| `Q4_K_M` | Unsloth `U` (`Q4_K_XL`) | `-49.1 MB` | **`+16.01%`** `[13.3, 18.7]` | `-1.83%` | `+1.0 pp` (`18–13`, `+0.52 nats`) | **PASS** |

##### 4. Two Essential Failure Laws Every Practitioner Must Know
1. **Why Lower KL Does Not Guarantee Higher Accuracy (`Q.MARGIN` & `Q.KL-FLIP`):** Look at row 4 (`IQ3_XXS` vs. Stock `L`): KL dropped **`-25.10%`** across all 5 domains and `WT103` dropped `-3.71%`, **yet `MMLU-Pro` lost `-3.6 pp`** (`30` gains vs. `48` losses, two-sided sign test `p = 0.0535`, failing our preregistered guardrail!). Why is that not a paradox?
   > **Theorem 17.2 (Exact KL Threshold to Flip an Argmax — `Q.KL-FLIP`).** *For a distribution $p$ with leader $p_1 > p_2$ (runner-up), the smallest forward KL allowing any competitor to tie or beat the leader is*
   > $$\min_{q:\,\exists j>1,\, q_j \ge q_1} D_{\mathrm{KL}}(p \| q) = p_1\log\frac{2p_1}{p_1+p_2} + p_2\log\frac{2p_2}{p_1+p_2}.$$
   For $p = (0.52, 0.45, 0.03)$, flipping the top choice takes just **`0.00253` nats** of KL! (And option-margin perturbation obeys $|\Delta m| \le \max_j\delta_j - \min_j\delta_j \le 2\|\delta\|_\infty$, `Q.MARGIN`.) Lower average token KL is a valuable fidelity metric, never a universal guarantee of discrete decision accuracy.
2. **Why a Better Optimizer Cannot Repair a Noisy Surrogate (`Q.RD` & `Q.JOINT`):** When we ran our rate–distortion MILP allocator (`Gnomon-RD`) on top of `Gnomon v2.1` at exact matched `L_IQ2_XS` bytes, held-out `T` KL **increased by `+9.16%`** (`0.45781 → 0.49972`, i.e., $I_{\mathrm{KL}} = -9.16\%$) — echoing our `27B` 3-tier reallocation regression (`+12.9%` to `+16.9%`)! Why?
   > **Theorem 17.3 (Uniform Surrogate Regret — `Q.RD`).** *If $\sup_{a \in \mathcal{A}_B} |L(a) - \widehat L(a)| \le \epsilon$, minimizing $\widehat L$ achieves $L(\widehat a) \le \min_{a \in \mathcal{A}_B} L(a) + 2\epsilon$; without uniform accuracy (or when separable surrogates omit cross-tensor interaction terms $2\sum_{i<j}\langle J_i e_i, J_j e_j\rangle$ in `Q.JOINT`), the optimizer systematically selects configurations whose apparent advantage is estimation noise!*
   *(Related systems fact from our `35B` MoE suite: `Gnomon-KL-IQ1M-10.82 GB` ran **`+20.98%` faster prefill** and **`+5.85%` faster decode** than smaller `10.34 GB` `IQ1_M` — proving nominal bit-width is never a valid proxy for speed!)*

#### Worked Example & Executable Python Lab (Lab 1 — The `0.0004%` Sink Rescue)

```python
import numpy as np

# 2501 tokens: token 0 (attention sink) has 10x smaller norm -> 0.0004% of total trace!
X = np.tile([0.0, 1.0], (2501, 1))
X[0] = [0.1, 0.0]
w = np.array([1.0, -1.0])
# Two discrete 2-bit candidate codewords:
#   cand 0 matches body [0,1] perfectly (0 body err) but FLIPS sink [0.1,0]!
#   cand 1 perturbs body slightly (-1.1 vs -1.0) while PRESERVING sink!
C = np.array([[-1.0, -1.0], [1.0, -1.1]])

def H_cov(z): return z.T @ z / len(z)
B, S, E = map(H_cov, (X[4:], X[:1], X[1:4]))
M = 0.65 * B + 0.25 * S / np.trace(S) + 0.10 * E / np.trace(E)
M = 0.8 * M + 0.2 * np.diag(np.diag(M))

def pick(G):
    d = C - w
    return C[np.argmin(((d @ G) * d).sum(axis=1))]

def read_attn(v):
    k, s = X @ v, X.sum(axis=1)
    a = np.exp(6.0 * np.sqrt(2.0) * k / np.hypot(k, s))  # RMSNorm + causal softmax
    return a[0] / np.cumsum(a)

y, unweighted, rescued = map(read_attn, (w, pick(H_cov(X)), pick(M)))
sink_pct = 100.0 * (X[0] @ X[0]) / np.sum(X**2)
print(f"Sink trace={sink_pct:.4f}% | ref={y[-1]:.4f} | unweighted={unweighted[-1]:.4f} | rescued={rescued[-1]:.4f}")
assert unweighted[-1] < 0.001 and abs(rescued[-1] - y[-1]) < 0.005
```
*Verified output:* `Sink trace=0.0004% | ref=0.9849 | unweighted=0.0004 | rescued=0.9885`.

#### When This Works — and Where It Breaks
- **Strengths:** Delivers `21%–38%` matched-byte KL reductions inside unmodified `llama.cpp` kernels (`TG128 ≈ 1.00×`) using zero extra calibration tokens.
- **Limitations & Failure Boundaries:** (1) `(0.65, 0.25, 0.10)` is an empirical surrogate, not universally optimal across all architectures. (2) `IQ3_XXS` failed our `MMLU-Pro` guardrail despite `-25.1%` KL — confirming KL alone cannot certify decision tasks. (3) Once `T` has been inspected, future encoder versions require a brand-new untouched confirmation split.

#### Practitioner Checklist & Next Bridge
- **Audit exact serialized reachable bytes (`B_live`), never marketing format names (`IQ2_XS`) or nominal `bpw`.**
- **Stratify calibration Hessians by position ($t = 0$, early prefix, body) before blaming calibration size.**
- **Beat the uniform encoder first before trusting cross-tensor MILP reallocation.**
- *Next:* In Chapter 17, one corrupted key was reused across *hundreds of tokens*. What happens when a **looped Transformer** reuses the *same weight matrix* across **multiple recurrent depth passes**? Chapter 18 uncovers the exact same shared-use algebra (`Q.JOINT`) — and shows how to turn coherent error into destructive cancellation at equal bytes.

---

## Chapter 18 — When a Transformer Thinks Twice
### *Looped Spherical Geometry, Coherent Perturbation Resonance, Equal-Storage Paired Codebooks, Finite Optimal Depth, and Channel vs. Reasoning*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]` · `[OPEN]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Repeating a shared Transformer block $T$ times improves observability on paper, yet (a) tied weight quantization errors accumulate **coherently** ($\mathcal{R}_4 = 2.55\times$ worse than independent noise!), (b) deeper looping peaks early and then degrades, and (c) opening a cross-token sidecar channel does not automatically teach multi-hop reasoning.
> - **Hidden Cause:** Shared perturbations obey `Q.JOINT` / `L.4` ($\|\sum J_s e\|^2 \in [0, T\sum\|J_s e\|^2]$), compulsory recurrent drift imposes a finite optimal depth $T^\star(\sigma)$ (`U.L4-B`), and a communication channel is distinct from a learned reasoning circuit.
> - **Core Law (`U.L3` & `U.L4`):** Decoding ONE 4-bit index stream through alternating paired tables $(c^A_{q_i}, c^B_{q_i})$ strictly reduces error iff $D_\perp^\top r \neq 0$ (verified at exact equal bytes on `Qwen3.8-27B` `M_9`); meanwhile linear observability can grow monotonically while total risk turns upward past $T^\star(\sigma)$.
> - **5-Minute Check:** Test equal-storage baselines (`TIED_RTN4`, `TIED_FIT16`), verify `T=1` containment bit-for-bit, and ablate any new recurrent channel to verify the model actually *uses* it!

#### Opening Failure & Intuition

Why might we loop a pretrained middle block of a Transformer $T = 2, 4, 8$ times instead of storing $T\times$ more layers? On live `Qwen/Qwen3.8-27B` (`64` layers = `16` 4-layer macro-blocks `M_0..M_15`), our geometry scan (`EXT-5`) revealed a crisp 3-phase structure: middle blocks `M04–M11` perform **`88.8%–98.2%` pure angular spherical rotation** (`M_9 = 98.20%`, turning `24.18°` per block), whereas early/late boundary blocks reshape norms and vocabularies (and `L.2` proves you cannot fold adjacent blocks storing disjoint high-rank memories).

Yet the moment you actually loop a quantized middle block $T$ times, **three surprises hit at once**:
1. **Tied quantization errors resonate constructively!** On `M_9`, repeating the *same* 3-bit quantized weights 4 times amplified error by **`R_4 = 2.548`** vs. `1.023` for independent passes (`2.49×` worse!).
2. **Naive stochastic cancellation fails iso-bit honesty!** Using two stochastic 3-bit codebooks `(A, Ā, A, Ā)` cut NLL excess by `-81.2%` (`15.3×` at $\alpha = 1.00$), **yet cost `4.58 bpw` and lost `4.5×` on KL to ordinary `4.00 bpw` deterministic RTN!**
3. **More loop passes eventually make predictions worse — and passing information across a causal cut does NOT prove the network learned to reason with it!**

<!-- FIG:fig07_loops_horizon -->

#### Exact Mathematics Built From Basics

##### 1. Coherent Perturbation Resonance (`L.4 / Q.10`) — Same Algebra as Chapter 17!
When a shared weight perturbation $e$ acts across $T$ loop passes, the linearized output shift is $\delta y_T = \sum_{s=1}^T J_s e =: \sum_{s=1}^T v_s$. Define the **coherence ratio** $\mathcal{R}_T := \|\sum_s v_s\|^2 / \sum_s \|v_s\|^2$:
$$\mathcal{R}_T = 1 + \frac{2\sum_{s < t}\langle v_s, v_t\rangle}{\sum_s \|v_s\|^2} \;\in\; [0, T].$$
*(Precision note: $\mathcal{R}_T > 1$ is the **positive-resonance regime**, not a universal law — $\mathcal{R}_T = 0$ is exact destructive cancellation, $0 < \mathcal{R}_T < 1$ is net cancellation, $\mathcal{R}_T = T$ is perfect alignment!)* Notice this is **literally `Q.JOINT`** from Chapter 17, with pass index $s$ playing the role of token index $t$!

##### 2. Equal-Index Paired Codebooks (`U.L3-A/B`)
Can we turn positive resonance ($\mathcal{R}_T > 1$) into **destructive cancellation ($\mathcal{R}_T < 1$) at the EXACT SAME storage budget**? Store ONE 4-bit index $q_i \in \{0, \dots, 15\}$ per weight, decoded on odd passes via $c^A_{q_i} = \mu_{q_i} + v_{q_i}$ and on even passes via $c^B_{q_i} = \mu_{q_i} - v_{q_i}$!

> **Theorem 18.1 (Paired Codebook Classification & 17-Weight Witness — `U.L3-A/B`).**
> 1. *Exact Classification:* For fixed index assignment $q$ and linearized objective $L_q(\mu, v) = \|Z_q\mu + D_q v - y\|^2$ (tied subclass $v = 0$), let $r = (I - P_Z)y$ and $D_\perp = (I - P_Z)D_q$. Then $L_{\mathrm{tied}}^\star(q) - L_{\mathrm{paired}}^\star(q) = \|P_{D_\perp} r\|^2$, strictly positive **iff** $D_\perp^\top r \neq 0$. Swapping tables ($v \mapsto -v$) isolates the cross-term via $L(1) - L(-1) = 4\langle r_0, Dv\rangle$.
> 2. *17-Weight 16-Level Witness (`[FORMALIZED]`):* Take targets $w_i = i$ ($i = 0, \dots, 16$) with pass weights $a_0 = \frac{3}{4}, a_1 = \frac{1}{4}, a_i = \frac{1}{2}$ ($i \ge 2$) and effective value $\widehat w_i = a_i c^A_{q_i} + (1 - a_i)c^B_{q_i}$. Any 16-level tied table must collide two integers, forcing $R_{\mathrm{tied}}^\star = \frac{1}{2}$ ($\mathcal{R}_4 = 3.2$). Giving $w_0, w_1$ the same index with $c^A = -\frac{1}{2}, c^B = +\frac{3}{2}$ recovers $\frac{3}{4}(-\frac{1}{2}) + \frac{1}{4}(\frac{3}{2}) = 0$ and $\frac{1}{4}(-\frac{1}{2}) + \frac{3}{4}(\frac{3}{2}) = 1$ with **$R_{\mathrm{paired}}^\star = 0$**!

**Live `Qwen/Qwen3.8-27B` Equal-Storage Showdown (`M_9 down_proj`, `356.5M` weights, 24 completely unseen WT103 blocks `[100,124)`):**
Every single arm serialized to the **exact same `183,828,768` bytes** (`4.125 bpw` Track A, AND `64/64` audited pages passed literal `4.000 bpw` Kraft `{3,4,5}`-bit packing with `0.0` bitwise roundtrip error!):
- **`PQ4_Q10_ALT`** beat `TIED_RTN4` at both $\alpha = 0.30$ (**`KL_ratio = 0.9249`**, `17/24`, `p = 0.00295`) and $\alpha = 1.00$ (**`KL_ratio = 0.9211`**, `18/24`, `p = 0.00972`; `NLL -0.00690`, `p = 0.0212`), and beat `TIED_GPTQ4` (`0.8858` / `0.8900`).
- **Pure $v \neq 0$ isolation vs. fitted tied 16-level `TIED_FIT16` ($\alpha = 1.00$):** `TIED_FIT16` gave zero NLL gain (`-0.000017`, `p = 0.417`), while adding the paired differential $v \neq 0$ gave an extra `-3.67%` $E_H$, `-2.35%` KL, and **`-0.00688` held-out NLL** (`19/24` blocks, Wilcoxon `p = 0.00175`; one-sided exact sign-test `p = 0.00331`). Meanwhile `PQ4_MARGINAL` (ignoring cross-pass `Q.10`) **degraded KL (`1.0165×`)**!

##### 3. Why Deeper Loops Eventually Hurt: Finite Optimal Horizon (`U.L4-A/B`)
In a linear system $x_{s+1} = Ax_s, y_s = Cx_s$, stacking observations $\mathcal{O}_T = [C; CA; \dots; CA^{T-1}]$ monotonically shrinks the unobservable kernel ($\ker\mathcal{O}_{T+1} \subseteq \ker\mathcal{O}_T$, stabilizing at the Krylov plateau). **Yet adding passes can STILL hurt prediction!**

> **Theorem 18.2 (Finite Optimal Depth Under Compulsory Drift — `U.L4-B`).** *Take $A = \operatorname{diag}(\rho, 1)$ ($\rho > 1$), $C = I$, $S_T = \sum_{s=0}^{T-1}\rho^{2s}$, unit-variance observation noise (OLS estimate), plus independent compulsory recurrent drift $d_{s+1} = \rho d_s + \sigma\xi_s$ ($d_0 = 0$). Then:*
> $$R_T(\sigma) = \frac{1}{T} + \frac{1}{S_T} + \sigma^2 S_T, \qquad T^\star(\sigma) = \min\left\{T \ge 1 : \sigma^2 \ge \frac{1}{S_T S_{T+1}} + \frac{1}{T(T+1)\rho^{2T}}\right\}.$$
> *For every $\sigma > 0$, total risk has a **finite minimum $T^\star(\sigma)$** even while $\sigma_{\min}(\mathcal{O}_T) = \sqrt{T}$ strictly increases at every step!*

##### 4. Communication Channel $\neq$ Learned Reasoning Circuit (Stage 2 Honest Post-Mortem)
On pure full-attention `Qwen/Qwen3-4B` (`layers[15:17]`, clean zero-shortcut $S_5$ register swaps after catching v1's positional leak):
- **Passed mechanistically:** Exact `0.0` bitwise `T=1` containment; freezing KV at `t=2` zeroed cross-token transfer (`0.0`, `U.L2-A`), and adding an $O(1)$ DeltaNet sidecar reopened suffix transfer to **`0.496`** (`27×` matched-KV ref `0.0183`).
- **Passed comparatively:** Looped `G3` beat equal-parameter nonrecurrent `B3` across all three splits (`21.1% vs 15.2%` ID `p=0.0314`, `23.4% vs 12.1%` ShiftDepth `p=7.69e-5`, `21.1% vs 9.8%` ShiftFmt `p=1.92e-5`).
- **Failed the reasoning bar (`[FAILED GATE]`):** NLL stalled near $\ln(5) \approx 1.61$ (active-register filtering, NOT 5-hop $S_5$ composition!); ablating the sidecar at test time did not drop accuracy (`23.4%` vs `21.1%`); and depth peaked at `T = 2` (`22.7%` vs `21.1%` at `T=4`).

Keep **four claims strictly separate**: *(1) A channel exists → (2) It carries information → (3) The predictor uses it (ablation drops accuracy!) → (4) It implements the intended algorithm.* Bridging steps (2)→(4) motivates the open **Anchored Defect-Correction Loop (ADCL)** design ($h_{s+1} = h_s + \alpha_s(F_\theta(h_s) - F_{\theta_0}(h_s))$).

#### Worked Examples & Executable Python Labs (Labs 2 & 4)

```python
import numpy as np

# === LAB 2: 17 weights, 16 indices (same 9-byte stream) -> exact coherent cancellation ===
w = np.arange(17, dtype=float)
q = np.r_[0, np.arange(16)]
bits = ((q[:, None] >> np.arange(4)) & 1).astype(np.uint8)
blob = np.packbits(bits.ravel())
idx = np.unpackbits(blob, count=68).reshape(-1, 4) @ (1 << np.arange(4))
assert np.array_equal(idx, q)

c, d = np.r_[0.5, w[2:]], np.r_[-1.0, np.zeros(15)]
a = np.r_[0.75, 0.25, np.full(15, 0.5)]
def score(t):
    x = a * ((c + t * d)[idx] - w) / 2.0
    y = (1.0 - a) * ((c - t * d)[idx] - w) / 2.0
    V = np.stack([x, y, x, y])
    L = float(np.sum(V.sum(axis=0) ** 2))
    return L, float(L / np.sum(V**2))

T_loss, R_tied = score(0.0)
P_loss, R_paired = score(1.0)
print(f"Lab 2 | Tied: L={T_loss:.1f}, R4={R_tied:.1f} | Paired: L={P_loss:.1f}, R4={R_paired:.1f} | bytes={len(blob)}")
assert T_loss == 0.5 and P_loss == 0.0 and abs(R_tied - 3.2) < 1e-12

# === LAB 4: More observations (sigma_min grows), yet finite optimal horizon T*(sigma) ===
rho = 1.5
T_grid = np.arange(1, 21)
S = (rho ** (2 * T_grid) - 1.0) / (rho**2 - 1.0)
sv = np.array([np.linalg.svd(np.vstack([np.diag([rho**s, 1.0]) for s in range(int(t))]),
                             compute_uv=False) for t in T_grid])
assert np.all(np.diff(sv[:, 1]) > 0)  # smallest singular value STRICTLY improves!
sigma = np.array([0.0, 0.001, 0.01, 0.1])
risk = 1.0 / T_grid + 1.0 / S + (sigma[:, None] ** 2) * S
best = T_grid[np.argmin(risk, axis=1)]
print("Lab 4 | Optimal depths T*(sigma):", dict(zip(sigma.tolist(), best.tolist())))
assert np.array_equal(best, [20, 12, 7, 4])
```
*Verified outputs:*
`Lab 2 | Tied: L=0.5, R4=3.2 | Paired: L=0.0, R4=0.0 | bytes=9`
`Lab 4 | Optimal depths T*(sigma): {0.0: 20, 0.001: 12, 0.01: 7, 0.1: 4}`

#### When This Works — and Where It Breaks
- **Strengths:** Proves equal-storage paired quantization can beat tied quantization when cross-pass Jacobians are non-collinear and residual error aligns with differential directions ($D_\perp^\top r \neq 0$); establishes exact frozen-KV isolation (`U.L2-A`) and finite depth ceilings (`U.L4-B`).
- **Limitations & Failure Boundaries:** (1) Stage 3 `PQ4` tested `M_9 down_proj` (not full 64-layer deployment); coupled Schur `PQ4` won NLL (`-0.01153`) yet trailed on KL (`1.0019×`) due to 16-block calibration variance. (2) Stage 2 has NOT yet demonstrated multi-hop algorithmic reasoning surpassing conventional fine-tuning — that remains an open preregistered test (`ADCL`). (3) Distinguish index width (`4-bit`) from packed page payload (`4.000 bpw` Kraft) and total artifact bytes (`4.125 bpw` Track A).

#### Practitioner Checklist & Next Bridge
- **Audit coherent error ($\mathcal{R}_T$) before deploying quantized weight-tied loops**, and compare any multi-table scheme strictly at equal total serialized bytes against fitted tied codebooks (`TIED_FIT16`).
- **Always run an ablation gate (disabling the channel at test time) before claiming a recurrent sidecar drives task reasoning.**
- *Closing question leading into Part VI:* If repeated computation can reuse a frozen KV cache across depth passes (`+0.25%` PPL on `Qwen3.8-27B`!), **how much of the original KV cache actually needs to be stored in the first place?** Part VI delivers the complete answer — and the exact irreducible floor.


---

## Part V Practice Problems & Worked Solutions
### *Schur Complements, Discrete Gauge Falsification, Attention Sinks, KL-Flip Margins, Paired Codebooks & Finite Horizons*

These four problems bring together continuous linear algebra (`Q.2`, `Q.3`), discrete quantization realities (`Q.DISC-A`, `Q.2-SINK`, `Q.KL-FLIP`, `Q.RD`), and looped computation (`L.4`, `U.L3`, `U.L4`).

<!-- PROBLEM_START: 5.1 | ★ Computation | Schur Complements & Compensation-Shadow Inversion -->
**(a) Exact 2×2 Schur Complement Reduction:** Two correlated inputs $(x_1, x_2)$ have covariance $H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$. Suppose weight $w_1$ is rounded with error $\delta_1$. Compute:
1. The uncompensated Round-To-Nearest (RTN) squared output error $H_{11}\delta_1^2$;
2. The optimal compensating update $\Delta_2^\star = -\frac{H_{12}}{H_{22}}\delta_1$ on $w_2$, the surviving Schur conditional variance $S_1 = H_{11} - H_{12}^2 / H_{22}$, and the exact factor by which error drops!

**(b) Compensation-Shadow Inversion (`Q.2b`):** Now compare Layer A ($H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$) against an isotropic Layer B ($H_B = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$).
1. Compute $\operatorname{Tr}(H_A)$ and $\operatorname{Tr}(H_B)$: how does a naive RTN / `imatrix` bit allocator divide bits between them?
2. Compute the Schur pivots $(S_1, S_2)$ and their geometric mean $\sqrt{\det(H)} = \sqrt{S_1 S_2}$ for both layers. Under optimal 2-column GPTQ error ($2\sqrt{\det(H)}\sqrt{v_1 v_2}$), how many times larger is Layer B's error than Layer A's at equal bits, and how many **extra bits per weight** ($\frac{1}{2}\log_2(\mathrm{GM}_B / \mathrm{GM}_A)$) should Layer B receive over Layer A?

<!-- SOLUTION_START: Show Worked Solution (Problem 5.1) -->
**(a) Exact Schur Reduction at $\rho = 0.98$:**  
1. Uncompensated RTN suffers $H_{11}\delta_1^2 = \mathbf{1.00\,\delta_1^2}$.
2. Updating $w_2$ by $\Delta_2^\star = \mathbf{-0.98\,\delta_1}$ leaves surviving Schur variance
   $$S_1 = 1 - 0.98^2 = 1 - 0.9604 = \mathbf{0.0396},$$
   a **$1 / 0.0396 \approx \mathbf{25.25\times}$** drop in squared output error!

**(b) Compensation-Shadow Inversion:**  
1. $\operatorname{Tr}(H_A) = 2.0$ and $\operatorname{Tr}(H_B) = 2.0$ are **identical** — so naive RTN/`imatrix` allocates the *exact same* bit budget to both layers!
2. Computing Schur pivots (backward elimination from column 2 to column 1):
   - Layer A: $(S_1, S_2) = (0.0396, 1.0000)$, $\sum S_j = 1.0396$, $\mathrm{GM}_A = \sqrt{0.0396} \approx \mathbf{0.1990}$.
   - Layer B: $(S_1, S_2) = (1.0000, 1.0000)$, $\sum S_j = 2.0000$, $\mathrm{GM}_B = \mathbf{1.0000}$.

   At equal bit width, Layer B's optimal compensated GPTQ error is $1.0000 / 0.1990 \approx \mathbf{5.03\times}$ **larger** than Layer A's! To equalize marginal distortion under GPTQ, Layer B deserves
   $$\Delta b = \frac{1}{2}\log_2\!\left(\frac{1.0000}{0.1990}\right) \approx \mathbf{+1.16\text{ extra bits/weight}}$$
   over correlated Layer A — the exact opposite of what raw variance diagnostics suggest!
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.2 | ★★ Whiteboard Proof | `Q.DISC-A` Counterexample, `Q.2-SINK-B` Optimal Weights & `Q.RD` Regret -->
**(a) 1D Discrete Gauge Counterexample (`Q.DISC-A`):** Let $\mathcal{C} = \{-1, 0, +1\}$ with nearest-point encoder $Q(w) = \arg\min_{c\in\mathcal{C}}|w - c|$, weight $w = 0.35$, and scalar gauge $G = 3$. Compute $Q(w)$ vs. $G^{-1} Q(Gw)$ to verify directly why fixed-codebook discrete projection violates gauge equivariance.

**(b) Optimal Stratum Weights (`Q.2-SINK-B`):** *(Whiteboard proof, $\le 5$ lines)* Given two strata with sensitivity constants $L_1 = 1, L_2 = 3$ and normalized weights $\omega_1 + \omega_2 = 1$ ($\omega_g > 0$), use Cauchy–Schwarz on $\left(\sum_g \omega_g\right)\left(\sum_g \frac{L_g^2}{\omega_g}\right)$ to prove that the downstream bound prefactor $\frac{L_1^2}{\omega_1} + \frac{L_2^2}{\omega_2}$ is uniquely minimized at $\omega_g^\star = \frac{L_g}{L_1 + L_2}$. Evaluate the prefactor at $\omega^\star$ vs. uniform $\omega = (0.5, 0.5)$.

**(c) Uniform Surrogate Regret (`Q.RD`):** *(Whiteboard proof, $\le 4$ lines)* Suppose an allocator chooses $\widehat a \in \arg\min_{a \in \mathcal{A}_B} \widehat L(a)$ using a noisy surrogate satisfying $|L(a) - \widehat L(a)| \le \epsilon$ for all $a \in \mathcal{A}_B$. Prove $L(\widehat a) \le \min_{a \in \mathcal{A}_B} L(a) + 2\epsilon$.

<!-- SOLUTION_START: Show Worked Solution (Problem 5.2) -->
**(a) `Q.DISC-A` Violation:**  
- Without scaling: $Q(0.35) = \mathbf{0}$ (closest to $0$).
- Scaled by $G = 3$ and unscaled back: $G w = 3(0.35) = 1.05 \implies Q(1.05) = 1 \implies G^{-1} Q(Gw) = \mathbf{1/3 \approx 0.3333 \neq 0}$!  
Because $\mathcal{C}$ did not transform into $3\mathcal{C} = \{-3, 0, 3\}$, discrete projection broke gauge equivariance.

**(b) Cauchy–Schwarz Proof for `Q.2-SINK-B`:**  
By Cauchy–Schwarz with vectors $(\sqrt{\omega_g})$ and $(L_g / \sqrt{\omega_g})$:
$$\sum_g \frac{L_g^2}{\omega_g} = \left(\sum_g \omega_g\right)\left(\sum_g \frac{L_g^2}{\omega_g}\right) \;\ge\; \left(\sum_g \sqrt{\omega_g}\cdot\frac{L_g}{\sqrt{\omega_g}}\right)^2 = \left(\sum_g L_g\right)^2,$$
with equality iff $\frac{L_g/\sqrt{\omega_g}}{\sqrt{\omega_g}} = \frac{L_g}{\omega_g}$ is constant across $g$, i.e., **$\omega_g^\star = \frac{L_g}{\sum_j L_j}$**. $\square$  
For $L_1 = 1, L_2 = 3$: $\omega^\star = \mathbf{(0.25, 0.75)}$ achieves prefactor $(1+3)^2 = \mathbf{16}$, whereas uniform $\omega = (0.5, 0.5)$ incurs $\frac{1}{0.5} + \frac{9}{0.5} = \mathbf{20}$ (`25%` looser!).

**(c) `Q.RD` Regret Proof:**  
Let $a^\star \in \arg\min_{a \in \mathcal{A}_B} L(a)$. Using the uniform $\epsilon$-bound twice and optimality of $\widehat a$ for $\widehat L$:
$$L(\widehat a) \;\le\; \widehat L(\widehat a) + \epsilon \;\le\; \widehat L(a^\star) + \epsilon \;\le\; \bigl(L(a^\star) + \epsilon\bigr) + \epsilon = L(a^\star) + 2\epsilon. \quad \square$$
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.3 | ★★★ Debugging Clinic | When Lower KL Loses Accuracy (`Q.KL-FLIP`) & When Paired Codebooks Give Zero Gain -->
**(a) Exact Argmax-Flip KL Threshold (`Q.KL-FLIP` & `Q.MARGIN`):** A teacher model outputs 3-way answer probabilities $p = (0.55, 0.43, 0.02)$.
1. Using Theorem 17.2 (`Q.KL-FLIP`), compute the **exact smallest forward KL divergence** $D_{\mathrm{KL}}(p \| q)$ that allows competitor 2 to tie or beat leader 1, and write down the exact achieving distribution $q^\star$.
2. Compute the teacher's log-probability margin $m = \ln(p_1 / p_2)$ and use `Q.MARGIN` ($|\Delta m| \le 2\|\delta\|_\infty$) to find the smallest $\ell_\infty$ logit perturbation capable of closing that margin.

**(b) When Equal-Storage Paired Codebooks Do Nothing (`U.L3-A`):** A developer implements paired codebooks $c^A_q = \mu_q + v_q,\; c^B_q = \mu_q - v_q$ on a 2-pass loop, expecting a guaranteed win over tied quantization (`TIED_FIT16`).
1. Construct a concrete scenario where **every** weight has identical sensitivity across odd and even passes ($a_i = \frac{1}{2}$ for all $i$), and show via Theorem 18.1 (`U.L3-A`, $D_\perp^\top r = 0$) that paired codebooks yield **literally zero gain** over tied quantization!
2. Suppose instead an experiment measures $L(+v) = 1.40$ and table-swapped $L(-v) = 1.00$ (with tied $L(0) = 1.15$). Using the exact swap identity $L(1) - L(-1) = 4\langle r_0, Dv\rangle$, what sign error occurred in $v$, and what happens if you simply negate $v \mapsto -v$?

<!-- SOLUTION_START: Show Worked Solution (Problem 5.3) -->
**(a) `Q.KL-FLIP` & `Q.MARGIN`:**  
1. The tie distribution averages the top two masses while leaving $p_3$ untouched: $q^\star = \left(\frac{0.55+0.43}{2}, \frac{0.55+0.43}{2}, 0.02\right) = \mathbf{(0.49, 0.49, 0.02)}$. By Theorem 17.2:
   $$D_{\mathrm{KL}}(p \| q^\star) = 0.55\ln\!\left(\frac{0.55}{0.49}\right) + 0.43\ln\!\left(\frac{0.43}{0.49}\right) \approx 0.06354 - 0.05618 = \mathbf{0.007365\text{ nats}}!$$
   Less than `0.0074` nats of KL suffices to flip the model's discrete answer!
2. The teacher margin is $m = \ln(0.55 / 0.43) \approx \mathbf{0.2461\text{ nats}}$. Since $|\Delta m| \le 2\|\delta\|_\infty$, a logit perturbation of just **$\|\delta\|_\infty = m / 2 \approx \mathbf{0.1231}$** (`-0.1231` on choice 1, `+0.1231` on choice 2) closes the margin completely!

**(b) Paired Codebook Null Regime & Swap Diagnostic:**  
1. When every weight has $a_i = \frac{1}{2}$ (identical pass-1 and pass-2 Jacobians), the effective weight is $\widehat w_i = \frac{1}{2}(\mu_{q_i} + v_{q_i}) + \frac{1}{2}(\mu_{q_i} - v_{q_i}) = \mu_{q_i}$ — the differential vector $v$ cancels out of the objective identically ($D_q = 0 \implies D_\perp^\top r = 0$)! By `U.L3-A`, $L_{\mathrm{tied}}^\star - L_{\mathrm{paired}}^\star = \|P_{D_\perp} r\|^2 = \mathbf{0}$. (Paired cancellation strictly requires non-collinear pass Jacobians!)
2. From $L(+v) - L(-v) = 1.40 - 1.00 = +0.40 = 4\langle r_0, Dv\rangle > 0$, the differential table $v$ was applied with the **wrong sign** (resonating constructively with the tied residual $r_0$ instead of cancelling it!). Simply swapping tables ($v \mapsto -v$) drops loss immediately from `1.40` (worse than tied `1.15`!) down to **`1.00`** (strictly beating tied `1.15`!).
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.4 | ★★★★ Systems Challenge | Coherent Resonance $\mathcal{R}_4$, 3-Weight Paired Cancellation & Finite Optimal Depth $T^\star(\sigma)$ -->
**(a) Coherent Resonance Ratio $\mathcal{R}_4$:** Compute $\mathcal{R}_4 = \|\sum_{s=1}^4 v_s\|^2 / \sum_{s=1}^4 \|v_s\|^2$ for three 4-pass scalar perturbation trajectories:
1. Tied constructive resonance: $(+1, +1, +1, +1)$;
2. Alternating destructive cancellation: $(+1, -1, +1, -1)$;
3. Mixed resonance: $(+1, +1, -1, +1)$.

**(b) Mini 3-Weight, 2-Level Paired Witness (`U.L3-B`):** You must quantize three target weights $w = (0, 1, 5)$ using only **two** 1-bit indices $q_i \in \{0, 1\}$, with odd-pass weights $a = (0.75, 0.25, 0.50)$ and effective weight $\widehat w_i = a_i c^A_{q_i} + (1 - a_i) c^B_{q_i}$. Assigning $q = (0, 0, 1)$:
1. Compute the minimum squared error $L_{\mathrm{tied}}^\star = \sum_i (\widehat w_i - w_i)^2$ for ANY tied 2-level table ($c^A = c^B = \mu$).
2. Construct the exact paired table $(c^A, c^B)$ achieving **$L_{\mathrm{paired}}^\star = 0$** using the exact same 1-bit index stream $q = (0, 0, 1)$!

**(c) Exact Finite Optimal Depth $T^\star(\sigma)$ (`U.L4-B`):** In Theorem 18.2 with growth factor $\rho = 2.0$ and compulsory drift $\sigma = 0.05$ ($\sigma^2 = 0.0025$), recall $S_T = \frac{\rho^{2T} - 1}{\rho^2 - 1}$ and $R_T(\sigma) = \frac{1}{T} + \frac{1}{S_T} + \sigma^2 S_T$. Evaluate $S_T$ and $R_T(0.05)$ for $T = 1, 2, 3, 4, 5$, find the exact optimal depth **$T^\star(0.05)$**, and verify it against the closed-form threshold inequality $\sigma^2 \ge \frac{1}{S_T S_{T+1}} + \frac{1}{T(T+1)\rho^{2T}}$.

<!-- SOLUTION_START: Show Worked Solution (Problem 5.4) -->
**(a) Coherence Ratios $\mathcal{R}_4$:**  
Since $\sum_{s=1}^4 v_s^2 = 4$ in all three cases:
1. $(+1, +1, +1, +1)$: $\mathcal{R}_4 = 4^2 / 4 = \mathbf{4.0}$ (maximum constructive resonance $= T$).
2. $(+1, -1, +1, -1)$: $\mathcal{R}_4 = 0^2 / 4 = \mathbf{0.0}$ (exact destructive cancellation).
3. $(+1, +1, -1, +1)$: $\mathcal{R}_4 = 2^2 / 4 = \mathbf{1.0}$ (matches independent-noise scaling).

**(b) Exact 3-Weight Paired Cancellation:**  
1. *Best tied table ($v = 0$):* Index `1` matches $w_2 = 5$ exactly ($\mu_1 = 5$). Index `0` must represent both $w_0 = 0$ and $w_1 = 1$; minimizing $\mu_0^2 + (\mu_0 - 1)^2$ sets $\mu_0 = \frac{1}{2}$, leaving **$L_{\mathrm{tied}}^\star = 0.5^2 + (-0.5)^2 = \mathbf{0.50}$**.
2. *Exact paired table:* Keep $c^A_1 = c^B_1 = 5$, and solve for index `0` ($\mu_0 = 0.5, v_0 = -1.0 \implies \mathbf{c^A_0 = -0.5,\; c^B_0 = +1.5}$):
   - $\widehat w_0 = 0.75(-0.5) + 0.25(+1.5) = -0.375 + 0.375 = \mathbf{0.0} = w_0$,
   - $\widehat w_1 = 0.25(-0.5) + 0.75(+1.5) = -0.125 + 1.125 = \mathbf{1.0} = w_1$,
   - $\widehat w_2 = 0.5(5) + 0.5(5) = \mathbf{5.0} = w_2$.  
   Exact **$L_{\mathrm{paired}}^\star = \mathbf{0.0}$** at identical 1-bit index storage!

**(c) Exact Optimal Depth $T^\star(0.05)$ for $\rho = 2.0$:**  
Here $S_T = \frac{4^T - 1}{3}$ and $\sigma^2 = 0.0025$:

| $T$ | $S_T$ | $1/T$ | $1/S_T$ | $\sigma^2 S_T$ | Total Risk $R_T(0.05)$ |
|---:|---:|---:|---:|---:|---:|
| 1 | `1` | `1.0000` | `1.0000` | `0.0025` | `2.0025` |
| 2 | `5` | `0.5000` | `0.2000` | `0.0125` | `0.7125` |
| **3** | **`21`** | **`0.3333`** | **`0.0476`** | **`0.0525`** | **`0.4335` (min!)** |
| 4 | `85` | `0.2500` | `0.0118` | `0.2125` | `0.4743` |
| 5 | `341` | `0.2000` | `0.0029` | `0.8525` | `1.0554` |

Risk hits its unique minimum at **$T^\star(0.05) = \mathbf{3}$** and then climbs sharply! Checking the threshold formula:
- At $T = 2$: $\frac{1}{5\cdot 21} + \frac{1}{6\cdot 16} = 0.00952 + 0.01042 = 0.01994 > 0.0025$ (keep looping).
- At $T = 3$: $\frac{1}{21\cdot 85} + \frac{1}{12\cdot 64} = 0.000560 + 0.001302 = \mathbf{0.001862} \le 0.0025$ (**stop at $T^\star = 3$!**).
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
