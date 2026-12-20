# PART VI — WHY TRANSFORMER KV CACHES CAN BE MUCH SMALLER

Everything we built across Parts I through V — observation fibers, fault-tolerant measurements, linear minimax recovery, activation quotients, experimental hygiene, operator gauges, attention-sink curvature, and looped causal cuts — now converges on the defining memory bottleneck of modern Large Language Models: **the Transformer key–value (KV) cache.**

---

## Chapter 19 — Attention Is a Reverse Measurement System
### *Exponential-Ratio Equality (`KV.U1-E`), Smooth Moment Collapse, Tropical Needles, and the Shift-Invariant Span $R_g$*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A 32-layer Transformer serving one 32K-token conversation eats `4.00 GiB` of GPU VRAM in KV cache alone — and fixed-key Softmax has zero algebraic kernel, making the cache *look* incompressible!
> - **Hidden Cause:** Softmax is an exponential activation probe running in reverse (stored keys/values = dataset; future queries = probes). Real attention heads split cleanly by their shift-invariant logit span $R_g(\delta)$ into **smooth averaging heads** (low-rank moment collapse) and **tropical needle heads** (sparse extreme-point retrieval).
> - **Core Law (`KV.U1-E`, `MMA.2/2c`, `KV.U1b+`):** Exact output equality depends on preserving the *ratio* $N(q)/D(q)$ on query subspace $S$; smooth heads collapse into $b = 1 + \operatorname{rank}(C_g)$ curvature-calibrated virtual slots with sharp cubic log-mass error $\frac{R_g^3 + \widehat R_g^3}{36\sqrt{3}}$, while tropical heads obey exact support deletion $\|F - F_S\|_2 \le D_V\tau(q)$.
> - **5-Minute Check:** Compute median prefix logit span $R_g(\delta_{\mathrm{pref}})$ per head (zero extra forward passes!) to route smooth heads ($R_g \le 8$) vs. tropical needle heads ($R_g > 8$).

#### Opening Failure & Intuition

A 32-layer Transformer with $H_{\mathrm{KV}} = 8$ KV heads, $d_k = d_v = 128$, and FP16 storage serving one user at context length $L = 32{,}768$ consumes:
$$B_0 = 32 \times 8 \times 32{,}768 \times (128 + 128) \times 2\text{ bytes} = \mathbf{4.00\text{ GiB}} \quad \text{(for one conversation!)}.$$
Look at a single causal attention head over cached triples $C = \{(k_i, v_i, a_i)\}_{i=1}^L$ ($a_i > 0$):
$$N(q) = \sum_{i=1}^L a_i e^{q^\top k_i} v_i, \qquad D(q) = \sum_{i=1}^L a_i e^{q^\top k_i}, \qquad F_C(q) = \frac{N(q)}{D(q)} = \sum_{i=1}^L p_i(q) v_i.$$
Through Part III's lens, **the KV cache IS the dataset and every future query $q$ IS an exponential activation probe!** By Chapter 8 (`ACT.MASTER`), $\exp$ is DIP in both channels, so if keys are fixed and queries range over all of $\mathbb{R}^{d_k}$, $F_v(q) = F_{\widehat v}(q)\ \forall q \iff v_i = \widehat v_i\ \forall i$.

Yet remember **Chapter 1**: we do not need to preserve raw rows — we only need to preserve the **future-query response function** $q \mapsto F_C(q)$ on the actual future-query support $Q$ within error tolerance $\epsilon$, and we are allowed to form **virtual slots** $(\widehat a_j, \widehat k_j, \widehat v_j)$!

<!-- FIG:fig08_kv_axes -->

#### Exact Mathematics Built From Basics

##### 1. Exact Exponential-Ratio Equality (`KV.U1-E`)
When do two different KV caches $(a_i, k_i, v_i)$ and $(\widehat a_j, \widehat k_j, \widehat v_j)$ compute the **exact same attention output** on a query subspace $S$?

> **Theorem 19.1 (Exact Exponential-Ratio Equality — `KV.U1-E`).** *Suppose future queries contain a nonempty open subset of a linear subspace $S$, with orthogonal projection $P_S$. Then $N(q)/D(q) = \widehat N(q)/\widehat D(q)$ on that open subset **if and only if**, for every distinct projected sum $b$,*
> $$\sum_{i, j :\, P_S(k_i + \widehat k_j) = b} a_i \widehat a_j (v_i - \widehat v_j) = 0.$$

*Whiteboard proof (4 lines):* Since $D, \widehat D > 0$, equality is equivalent to $N(q)\widehat D(q) - \widehat N(q)D(q) = \sum_{i,j} a_i\widehat a_j e^{q^\top(k_i+\widehat k_j)}(v_i - \widehat v_j) = 0$. For $q \in S$, only $P_S(k_i + \widehat k_j)$ enters the exponent; distinct exponentials are linearly independent on an open subset of $S$ (restrict to a separating line and differentiate to get an invertible Vandermonde system), forcing every grouped coefficient to vanish. $\square$

*(Architectural seams: affine query offsets absorb into $a_i$; GQA must satisfy all query heads sharing a KV head; RoPE requires position-adjusted effective keys; QK-Norm spherical queries can break the open-subspace hypothesis; distinct causal masks change active sets!)*

##### 2. Smooth Moment Collapse vs. Tropical Needles (`MMA.2/2c`, `KV.U1a+/b+`)
Around an anchor query $q_0$ ($q = q_0 + \delta$), shifting every key by a constant leaves Softmax invariant. The exact **shift-invariant sensitivity ruler** of token group $g$ is its **logit span** $R_g(\delta) := \max_{i\in g}\delta^\top k_i - \min_{i\in g}\delta^\top k_i$. Exact exponential-family calculus gives $\nabla\log Z(q_0) = \mu_k$, $\nabla^2\log Z(q_0) = H_{kk}$, $\nabla F(q_0) = C_{vk} = \operatorname{Cov}_{p(q_0)}(v, k)$, and optimal multiplicative stability (`KV.U1a+`, `[FORMALIZED]` `tv_chord_bound`) gives $\operatorname{TV}(p, \widehat p) \le \tanh(R_e / 4)$!

1. **Regime 1 — Smooth-Kernel Heads ($R_g(\delta)$ Small, Axis I):** Softmax acts like a low-order Taylor series:
   $$\|F_g(q_0 + \delta) - \mu_{v,g} - C_g\delta\|_2 \le \frac{D_g R_g(\delta)^2}{8}.$$
   Matching $(Z_0, \mu_k, \mu_v, C_g)$ requires and is achieved by exactly **$b = 1 + \operatorname{rank}(C_g)$** virtual simplex slots (`MMA.2`, `[FORMALIZED]`) — collapsing `120` 3D tokens into **`4` slots (`30×`)** with exact `< 1e-12` first-order match and pure quadratic error (`slope 1.992`).
   - *Gauge trap (`MMA.2c`):* Uncalibrated $(B_k, B_v)$ gauge scaling inflates $\log\widehat Z$ (`38.8×` error at $\alpha = 0.05$); matching fourth-moment curvature $\rho_Z^* = \mathbb{E}[(\delta^\top H\delta)(k^\top\delta)^2]/\mathbb{E}[(k^\top\delta)^4]$ restores stability.
   - *Sharp cubic certificate (`MOM.3` + `KV.U1b+`, `[FORMALIZED]` `cubic_peak`):* Matching key covariance $\widehat H_g = H_g$ drops log-mass error to third order with exact universal constant $|A_g - \widehat A_g| \le \frac{R_g^3 + \widehat R_g^3}{36\sqrt{3}} \approx 0.01604(R_g^3 + \widehat R_g^3)$.
2. **Regime 2 — Tropical Needle Heads ($R_g(\delta) \gg 8$, Axis II):** In RoPE induction and exact-copy heads (e.g., `Pythia-160M` L10, $R_g \approx 27.0$), Softmax enters the tropical max-limit where one passkey needle grabs nearly all mass. Merging needles into smooth slots fails badly (live `GPT-2` L5/L10 single-anchor `MMA` degraded `-105%` to `-3935%`, confirming the `MMA.6` boundary!). Instead, retain the sparse needle set $S$ verbatim under the exact **Support Deletion Law** (`[FORMALIZED]` `support_deletion_bound`):
   $$\|F(q) - F_S(q)\|_2 = \tau(q)\|F_D(q) - F_S(q)\|_2 \le D_V\tau(q), \qquad \tau(q) := \sum_{i \notin S} p_i(q).$$

In preregistered confirmation (`LLM-GAUGE-12`), routing heads by $R_g(\delta_{\mathrm{pref}}) > 8$ (`RG-PA-NBAC`) passed **6/6 gates** across `GPT-2` and `Pythia-160M`, ran **`6.81×–10.99×` faster** than cross-validation routing, and cut `GPT-2 16×` $\Delta\mathrm{PPL}$ by **`31.1%`**.

#### When This Works — and Where It Breaks
- **Strengths:** Explains from first principles why smooth heads compress via low-rank virtual slots while tropical heads require sparse needle retention, with zero extra forward passes needed to distinguish them.
- **Limitations & Failure Boundaries:** Single-anchor `MMA` fails sharply on deep tropical heads (`GPT-2` L5/L10), and `KV.U1-E` exact cancellation applies only over the supported query subspace $S$.

#### Practitioner Checklist & Next Bridge
- **Measure prefix logit span $R_g(\delta_{\mathrm{pref}})$ per head before choosing a compression mechanism.**
- *Next:* When you retain a sparse subset of tokens and fit recalibration biases/values on calibration queries, how do you avoid silently destroying unseen future questions — and how do channel truncation and hybrid recurrent layers stack on top?

---

## Chapter 20 — What a Transformer Actually Needs to Remember
### *Prior-Anchored Dual-Ridge, GQA Empirical Bayes, Deletion + Value-Freeze, `V–O` Rank, and Hybrid $3:1$ Recurrent Causal Cuts*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Zero-centered KV recalibration (standard Attention Matching) exploded RoPE `Pythia-160M` to `228.9M` PPL and crashed `Qwen3-4B` `QuALITY` QA to `35.20%`, while modern GQA + QK-Norm broke shared-bias compaction.
> - **Hidden Cause:** Zero-centered ridge drives every unprobed direction in $\ker(X)$ to **zero** (silently erasing kept tokens!), and forcing $G = 4$ distinct GQA query heads to share one scalar bias causes cross-head conflict.
> - **Core Law (`KV.U1e–g`, `Q.5`, `S.5`):** Anchor dual-ridge to unmodified tokens ($\Theta_{\mathrm{prior}} = (\mathbf{1}, V_{\mathrm{sel}})$) so $P_{\ker X}\widehat\Theta = P_{\ker X}\Theta_{\mathrm{prior}}$; add `1.56%` coupled Empirical-Bayes per-query-head $\beta^{(g)}$ + frozen values; compress channels via `V–O` SVD (protecting keys over values); and replace smooth layers with $O(1)$ hybrid recurrent state.
> - **5-Minute Check:** Never fit KV values/biases with zero-centered least squares; on GQA models, compare against `eb_coupled_del_vfreeze` and inspect `k_proj / v_proj` quantization sensitivity separately.

#### Opening Failure & Intuition

Three real deployment puzzles stand between Chapter 19's theory and radical real-world KV reduction:
1. Why did Attention Matching (`arXiv:2602.16284`) blow up `Pythia-160M` to **`228.9 million` PPL** and cut `Qwen3-4B` `QuALITY` to **`35.20%`**?
2. Why did modern **GQA (`32Q:8KV`) + QK-Norm** defeat shared-bias compaction?
3. How much long-range communication actually flows through Full-Attention KV vs. $O(1)$ recurrent state in a modern hybrid LLM like `Qwen/Qwen3.8-27B`?

#### Exact Mathematics Built From Basics

##### 1. Prior-Anchored Dual-Ridge (`PA-AM`, `KV.U1e`)
Attention Matching fits mass multipliers $B = e^\beta$ and values $V'$ from calibration queries ($X\Theta \approx Y$). Whenever an unseen user question attends to a retained token unspanned by calibration queries ($u \in \ker X$), minimum-norm least squares or zero-centered ridge gives **$P_{\ker X}\Theta_0 = 0$**, silently erasing retained tokens!

The 1-line fix shrinks toward the unmodified retained cache $\Theta_{\mathrm{prior}} = (\mathbf{1}, V_{\mathrm{sel}})$:
$$\widehat\Theta = \Theta_{\mathrm{prior}} + X^\top(X X^\top + \lambda I)^{-1}(Y - X\Theta_{\mathrm{prior}}) \quad \Longrightarrow \quad P_{\ker X}\widehat\Theta = P_{\ker X}\Theta_{\mathrm{prior}}!$$
A query vector in $\ker X$ retains its prior linear prediction exactly. A new mixture can also have a component in the fitted row space. Problem 6.2 illustrates the difference. In the reported comparison, `PA-AM` ran `2.5×–3.9×` faster, eliminated `Pythia-160M`'s `228.9M` collapse (`9/9` wins on `WikiText-103/test`), and jumped `Qwen3-4B` `QuALITY 10× prefill` from **`35.20% → 57.54%`** (`+22.34 pp`, $p = 4.71 \times 10^{-6}$).

##### 2. Coupled Hierarchical Empirical Bayes + Deletion + Value-Freeze (`Q.5` & `exp_b2_del_vfreeze`)
On `Qwen3-4B` (`32Q:8KV` GQA + QK-Norm), giving each of the $G = 4$ query heads its own scalar bias $\beta^{(g)}$ costs just $4/(128 + 128) = \mathbf{1.56\%}$ slot overhead. Shrink each head toward the pooled shared estimate $\widehat B_{\mathrm{shared}}$ (not $0$ or $\mathbf{1}$!):
$$\widehat B^{(g)} = \widehat B_{\mathrm{shared}} + M^{(g)\top}\bigl(M^{(g)} M^{(g)\top} + \lambda_h I\bigr)^{-1}\bigl(\mathbf{1} - M^{(g)}\widehat B_{\mathrm{shared}}\bigr),$$
paired with gauge-invariant single-deletion needle selection and **frozen original values** $V_{\mathrm{sel}}$ (`eb_coupled_del_vfreeze`). On the historical `Qwen/Qwen3-4B` `WikiText-103/test` panel, this gave the lowest perplexity among the compared arms at all three middle-cache ratios. The following p-values use paired two-sided Wilcoxon signed-rank tests on 24 document losses.
- **`4×`:** PPL **`11.3444`** (beat `PA-AM` `23/24`, $p = 2.38\times 10^{-7}$; beat `TopK` `21/24`, $p = 5.33\times 10^{-5}$),
- **`8×`:** PPL **`11.5235`** (beat `PA-AM` `24/24`, $p = 1.19\times 10^{-7}$; beat `TopK` `21/24`, $p = 3.93\times 10^{-6}$),
- **`16×`:** PPL **`12.0751`** (beat `PA-AM` `21/24`, $p = 1.67\times 10^{-6}$; beat `TopK` `19/24`, $p = 5.33\times 10^{-5}$),
On the historical QuALITY panel, the 10× prefill result was **106/179 (59.22%)**. The questions came from 20 articles. Resample articles for uncertainty.

**How to read the ratios.** A 1,024-slot prefix always keeps 8 initial and 120 recent tokens. Compressing only the middle by 4, 8 or 16 leaves 352, 240 or 184 total slots. Effective slot compression is therefore 2.91×, 4.27× or 5.57×. Byte accounting must include metadata. Each 128-token continuation contributed 127 scored transitions.

**Evidence boundary.** These panels had been inspected previously. The original Qwen baseline recorded a no-change injection discrepancy of 0.002723 nats in negative log likelihood. It missed the planned 0.001 threshold but passed the runner's 0.01 check. The combined comparison reused baseline results with a different injection path. The discrepancy is a reason to replay both paths at matched precision. Its value cannot simply be subtracted from an effect estimate.

##### 3. Axis III (`V–O` Rank & Key Protection) and Axis IV (Hybrid $3:1$ Recurrent Causal Cuts)
- **Channel Truncation & Asymmetric Quantization (`KV.U1f`, `Q.3b`, `Q.6`):** Using Chapter 15's `V–O` gauge, weighted SVD on $O\Sigma_h^{1/2}$ compresses stored value width $d_v \to r_v$ with exact MSE $\sum_{j>r_v}\sigma_j(O\Sigma_h^{1/2})^2$. Meanwhile key-value quantization obeys $\|F - \widehat F\|_2 \le D_V\tanh(\frac{1}{4}\operatorname{osc}_i(q^\top\Delta k_i + \Delta\log a_i)) + \sum_i \widehat p_i \|\Delta v_i\|_2$: because key errors sit *inside `exp`*, under `8×` compaction `k_proj / v_proj` sensitivity jumped from `3.25× → 9.26×` — **always protect keys at higher precision than values!**
- **Bounded-Logit Recurrent State (`KV.U1g++`) & Live Hybrid $3:1$ Causal-Cut Law (`EXT-13/14B`, `S.5`):** For bounded logits $|q^\top k_i| \le B$, degree-$m$ Taylor moments compress $L$ tokens into length-independent additive state (`1,000` tokens $\to$ `14` scalars, max error `4.52e-8` in FP64 with exact `KV.U1g++` envelope `3.4×–4.5×` tighter than generic bounds!). In real `Qwen/Qwen3.8-27B` (`3:1` GatedDeltaNet : FullAttn), our FP32-core 3-way factorial causal-cut dissection across `cut = 24` proved:
  - **Live `T = 1` (`long_suffix [64..127]`):** **`78–84%`** of long-range causal transport ALREADY flows additively through the $O(1)$-memory GatedDeltaNet recurrent matrices (`M_9`: $\phi_D = 0.839, \phi_K = 0.161, \phi_C = 0.000$; `M_8`: $\phi_D = 0.783, \phi_K = 0.215$).
  - **Frozen Full-Attn KV at `t = 2` (`EXT-14B`):** Shifts the causal cut cleanly to **`99.99% D / 0.00% K / 0.01% C`** (`Gate 3 max = 0.0027`, interaction `1.9e-5`), costing only **`+0.00247 nats` (`+0.25%` PPL)** across `T = 3` passes!

#### When This Works — and Where It Breaks
- **Strengths.** The four interventions act on different parts of the system. Test them together because preserving the nullspace alone cannot protect every new query.
- **Limitations & Failure Boundaries:** (1) `PA-AM` only protects unseen queries to the extent that the unmodified retained prior $(\mathbf{1}, V_{\mathrm{sel}})$ is good (`KV.U2d`). (2) An $O(1)$-in-sequence-length recurrent state is **not zero memory** and cannot replace Full Attention on arbitrary dense passkey retrieval (proved next in Chapter 21!).

#### Practitioner Checklist & Next Bridge
- **Anchor every KV recalibration to $(\mathbf{1}, V_{\mathrm{sel}})$, use coupled EB per-head $\beta^{(g)}$ + frozen values on GQA, and quantize values more aggressively than keys.**
- *Next:* Put all four axes together with honest packed-byte accounting — and prove the exact mathematical floor where compression MUST stop.

---

## Chapter 21 — The Limit: What No Compression Method Can Remove
### *Four-Axis Error Certificates, Exact Packed Memory Accounting, Orthogonal-Needle Rank Floors, and the Natural-Context Hypothesis*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[OPEN]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Aggressive KV compression benchmarks boast "$100\times$ lossless compression" while omitting metadata bytes or failing catastrophically on dense multi-passkey lookup tasks.
> - **Hidden Cause:** Every approximation stage composes additively by the triangle inequality (`KV.U1`), auxiliary storage counts in real VRAM, and $K$ independent orthogonal passkeys impose unbreakable bit-packing ($K\log_2 A$) and rank ($b \ge K$, Eckart–Young floor `KV.U2-R`) limits!
> - **Core Law (`KV.U1` & `KV.U2`):** The intrinsic memory complexity of attention is **not** sequence length $L$, it is $O(K_{\mathrm{needle}} + r_{\mathrm{smooth}})$ — small on natural text, linear ($K = L$) on dense random dictionaries.
> - **5-Minute Check:** Compute full packed VRAM including biases/scales/indices/recurrent states, and test your compressed cache on an explicit multi-needle retrieval stress test alongside perplexity.

#### Opening Failure & Intuition

Can we *always* eliminate a Transformer's KV cache down to constant $O(1)$ memory regardless of the task? **No — and anyone promising universal lossless $100\times$ KV compression is fighting information theory and linear algebra.** Yet on real language, code, and documents, we routinely cut KV memory by $10\times$–$85\times+$ with minimal fidelity loss. Chapter 21 draws the exact boundary separating what can safely be discarded from what no algorithm on earth can ever remove.

#### Exact Mathematics Built From Basics

##### 1. Master Four-Axis Certificate & Honest Packed Memory Accounting (`KV.U1`)
Composing deletion ($F_0 \to F_1$), smooth virtual collapse ($F_1 \to F_2$), recalibration ($F_2 \to F_3$), channel truncation ($F_3 \to F_4$), quantization ($F_4 \to F_5$), and architectural state replacement ($F_5 \to F_6$) obeys, with **zero statistical independence assumptions** (`[FORMALIZED]` `four_axis_error_composition`):
$$\|F_0(q) - F_6(q)\|_2 \le D_V\tau(q) + D_V\tanh\!\left(\frac{\operatorname{osc}_g\Delta_g(q)}{4}\right) + \sum_g \widehat\pi_g(q)e_g(q) + E_{\mathrm{fit}} + E_{\mathrm{channel}} + E_{\mathrm{quant}} + E_{\mathrm{arch}}.$$
True packed compression ratio MUST charge **every auxiliary byte** (biases $\beta^{(g)}$, scales, indices, recurrent states, calibration metadata):
$$\mathcal{R} = \frac{D H_{\mathrm{KV}} L (d_k b_k^{(0)} + d_v b_v^{(0)})}{\sum_h m_h (d'_{k,h} b'_{k,h} + r_{v,h} b'_{v,h}) + B_{\mathrm{masses}} + B_{\mathrm{metadata}} + B_{\mathrm{recurrent}} + B_{\mathrm{aux}}}.$$
Returning to Chapter 19's `4,096 MiB` example (`32` layers, `8` KV heads, `32K` tokens, `d=128`, FP16):
- Hybrid/layer sharing (`32 → 16` Full-Attn layers, `2×`) + token compaction (`32,768 → 2,048` slots, `16×`) + key-protected channel compression (`d_k=128` at `8-bit`, `r_v=64` at `4-bit`, `3.2×` $\implies 40\text{ MiB}$) + **`8 MiB` honest overhead** $= \mathbf{48\text{ MiB}} \implies \mathbf{85.33\times}$ total reduction! *(This budget illustrates how four modest, realistic reductions compound — actual task quality at any target ratio must always be verified empirically!)*

##### 2. The Exact Irreducibility Atlas (`KV.U2` & `KV.U2-R`)
> **Theorem 21.1 (Exact KV Irreducibility Atlas — `KV.U2`, `KV.U2-R`).**
> 1. **Universal Metric-Covering Floor (`KV.U2a`):** Reproducing every response $F_C \in \mathcal{F}_Q$ within worst-case error $\epsilon$ requires at least $B_{\min}(\epsilon) = \lceil\log_2 N_{\mathrm{ext}}(\epsilon, \mathcal{F}_Q)\rceil$ bits (exact iff!).
> 2. **Independent Passkey Packing Floor (`KV.U2b`):** For $K$ orthogonal keys $k_i = e_i$ queried at $q_j = s e_j$ with $A$-ary independent values of separation $\Delta$, diameter $D$, and leakage $\tau = (K-1)/(e^s+K-1)$, **no architecture** (attention, recurrent, or arbitrary nonlinear compressor) achieving error $\epsilon < \frac{1}{2}(\Delta - 2D\tau)$ can use fewer than **$B \ge K\log_2 A$ bits**!
> 3. **Rank-Limited Output & Orthogonal-Needle Floor (`KV.U2-R` / `KV.U2c`):** Any $b$-slot attention cache produces output matrix $\widehat Y = \widehat A \widehat V$ of rank at most $b$, so $\|Y - \widehat Y\|_F^2 \ge \sum_{j > b}\sigma_j(Y)^2$ (`≥ n - b` for $Y = I_n$). For $K$ orthogonal passkeys with $P = \operatorname{softmax}(s I_K)$ (singular values $\{1, \lambda, \dots, \lambda\}$, $\lambda = \frac{e^s - 1}{e^s + K - 1}$), exact recall requires $b \ge K$, and any $b < K$ suffers unbreakable RMS error $\ge \lambda\sqrt{(K - b)/K}$ (at $K = 32, s = 10, b = 8$: **`0.8648`** exact!). Similarly, any differentiable recurrent sidecar transcript of dimension $r$ caps cross-cut Jacobian rank at $\le r$ (`U.L2-A`).
> 4. **Calibration-Nullspace Minimax Floor (`KV.U2d`, `[FORMALIZED]`):** On unprobed directions $X U = 0$, no calibration-only fit beats worst-case error $\|x^\top U\|$.

#### Worked Example & Executable Python Lab (Smooth Collapse `120 → 4` vs. Needle Floor `32 → 8`)

```python
import numpy as np
from scipy.special import softmax, logsumexp

rng = np.random.default_rng(631)

# 1. Smooth regime: 120 tokens collapse into 4 virtual simplex slots with exact 1st-order match
K, V = rng.normal(size=(120, 3)), rng.normal(size=(120, 4))
q0 = 0.25 * rng.normal(size=3)
p0 = softmax(K @ q0)
mk, mv = p0 @ K, p0 @ V
C = ((V - mv).T * p0) @ (K - mk)
U, s, VT = np.linalg.svd(C, full_matrices=False)
A, B = U * np.sqrt(s), VT.T * np.sqrt(s)
eig, Q = np.linalg.eigh(np.eye(4) - np.ones((4, 4)) / 4.0)
S = 2.0 * Q[:, eig > 0.5]  # 4x3 centered isotropic simplex
Kh, Vh = mk + S @ B.T, mv + S @ A.T
loga = logsumexp(K @ q0) - np.log(4) - Kh @ q0
dq = 0.05 * rng.normal(size=3)
err_smooth = float(np.linalg.norm(softmax(K @ (q0 + dq)) @ V - softmax(Kh @ (q0 + dq) + loga) @ Vh))

# 2. Tropical needle wall: K=32 orthogonal passkeys at span s=10 cannot fit in b=8 slots!
K_n, s_trop, b = 32, 10.0, 8
lam = (np.exp(s_trop) - 1.0) / (np.exp(s_trop) + K_n - 1.0)
rms_floor = float(lam * np.sqrt((K_n - b) / K_n))
print(f"Smooth 120->4 error: {err_smooth:.6f} | Tropical 32->8 unbreakable RMS floor: {rms_floor:.4f}")
assert err_smooth < 0.005 and abs(rms_floor - 0.8648) < 0.001
```
*Verified output:* `Smooth 120->4 error: 0.001461 | Tropical 32->8 unbreakable RMS floor: 0.8648`.

#### The Natural-Context Hypothesis & Grand Synthesis

Put `KV.U1` and `KV.U2` side by side to read the exact answer to our book's journey:
- **Sequence length $L$ is NOT the intrinsic complexity of Transformer memory.** The intrinsic complexity is **$O(K_{\mathrm{needle}} + r_{\mathrm{smooth}})$**, where $K_{\mathrm{needle}}$ counts indispensable high-margin associative needles and $r_{\mathrm{smooth}} = G + \sum_g r_g$ measures smooth background rank.
- **`[OPEN / EMPIRICAL]` Natural-Context Low-Complexity Hypothesis:** Real language, code, and structured documents satisfy $K_{\mathrm{needle}} + r_{\mathrm{smooth}} \ll L$ across almost all heads and layers — explaining why radical combined KV reductions succeed on natural contexts while hitting the exact linear floor on dense random-passkey lookup!

Look back to **Chapter 1** one final time:
- **Chapter 1 (SQL):** A summary table is lossless iff every distinction needed by future business reports survives ($E_M \subseteq E_T$).
- **Chapter 5 (Coded Probes):** A measurement bank is fault-tolerant iff target-distinct signatures stay separated by $d_T \ge 2t + s + 1$.
- **Chapter 8 (Activations):** A neuron layer sees the exact parity-dilation quotient of its activation ($\ker\mathcal{O}_\phi$).
- **Chapter 17–18 (Quantization & Loops):** A compressed or looped network preserves accuracy iff its discrete encoder weights downstream-sensitive strata (`0.0004%` attention sinks!) and cancels shared-use coherent errors (`PQ4`).
- **Chapter 21 (KV Caches):** A compressed KV cache is faithful iff it preserves the future-query response function on $Q$ up to tolerance $\epsilon$, respecting the exact needle floor.

> **The goal is not to store everything. It is to preserve every distinction the future computation will need — and to know which distinctions cannot be discarded.**

#### Practitioner Checklist (Designing an Honest Compression Evaluation)
- **Report full packed VRAM including all auxiliary tables, biases, scales, indices, and recurrent states.**
- **Evaluate BOTH smooth fidelity (multi-domain KL, perplexity, CVaR95) AND sharp retrieval / decision tasks (long-context QA, multi-needle recall, discrete answer margins).**
- **Keep retrieval heads uncompressed when your workload is dense passkey/dictionary lookup ($K_{\mathrm{needle}} \approx L$).**


---

## Part VI Practice Problems & Worked Solutions
### *Logit Spans, Prior-Anchored Dual-Ridge, Orthogonal-Needle Floors, and Honest Packed-VRAM Audits*

These four culminating problems unite the entire book's arc — from exact exponential quotients and ridge nullspaces to honest GPU byte accounting and the unbreakable passkey floor.

<!-- PROBLEM_START: 6.1 | ★ Computation | Logit Span $R_g$, Sharp TV Stability & Cubic Log-Mass Bound -->
Compare two attention heads under query perturbation $\delta$:
- **Head A (Smooth Averaging):** shift-invariant logit span $R_g = 0.8$ and cross-covariance rank $\operatorname{rank}(C_g) = 5$ over `512` prefix tokens.
- **Head B (Tropical Induction Needle):** shift-invariant logit span $R_g = 24.0$.

**(a)** Compute the sharp multiplicative TV stability bound $\tanh(R_g / 4)$ (`KV.U1a+`) for both heads.  
**(b)** Assuming matched second-moment key covariance ($\widehat R_g = R_g$), compute the exact cubic log-mass error certificate $\frac{R_g^3 + \widehat R_g^3}{36\sqrt{3}}$ (`MOM.3` / `KV.U1b+`) for both heads.  
**(c)** How many virtual simplex slots $b = 1 + \operatorname{rank}(C_g)$ (`MMA.2`) does Head A require to reproduce its `512`-token group to first order, and why does your calculation in (b) immediately explain why Head B must be routed to sparse needle retention (`Axis II`) instead?

<!-- SOLUTION_START: Show Worked Solution (Problem 6.1) -->
**(a) Sharp TV Stability Bounds ($\tanh(R_g/4)$):**  
- **Head A ($R_g = 0.8$):** $\tanh(0.8 / 4) = \tanh(0.2) \approx \mathbf{0.1974}$ (tightly controlled!).
- **Head B ($R_g = 24.0$):** $\tanh(24.0 / 4) = \tanh(6.0) \approx \mathbf{0.999988}$ (vacuous — attention mass can swing 100% onto a single needle!).

**(b) Sharp Cubic Log-Mass Certificates ($\frac{2 R_g^3}{36\sqrt{3}} = \frac{R_g^3}{18\sqrt{3}}$):**  
- **Head A ($R_g = 0.8$):** $\frac{0.8^3}{18\sqrt{3}} = \frac{0.512}{31.1769} \approx \mathbf{0.01642}$ (tiny!).
- **Head B ($R_g = 24.0$):** $\frac{24^3}{18\sqrt{3}} = \frac{13{,}824}{31.1769} \approx \mathbf{443.41}$ (a **$27{,}000\times$ explosion** in log-mass uncertainty!).

**(c) Routing Verdict:**  
Head A needs just **$b = 1 + 5 = \mathbf{6}$ virtual slots** (an **`85.3×` slot reduction** from `512 → 6`!) with tiny third-order error (`0.0164`). Head B's huge span ($R_g = 24 > 8$) places it squarely in the tropical extreme-point regime where Taylor moment matching blows up — confirming Chapter 19's `R_g > 8` routing law (`Axis II` verbatim needle retention).
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 6.2 | ★★ Whiteboard Proof | Why Zero-Centered Ridge Erases Unseen Queries & Exact `KV.U1-E` Merging -->
**(a) Zero-Centered Ridge vs. `PA-AM` (`KV.U1e`):** Suppose we retain 2 value slots $V_{\mathrm{sel}} = \begin{pmatrix} 2.0 \\ 5.0 \end{pmatrix}$ and calibrate on a single query whose attention weights touch only slot 1: $X = \begin{pmatrix} 1 & 0 \end{pmatrix}$, target output $Y = (2.4)$, ridge penalty $\lambda = 0.1$.
1. *(Whiteboard proof, $\le 4$ lines)* For general calibration matrix $X$, prove that zero-centered dual ridge $\Theta_0 = X^\top(X X^\top + \lambda I)^{-1} Y$ satisfies $P_{\ker X}\Theta_0 = 0$, whereas Prior-Anchored dual ridge $\widehat\Theta_{\mathrm{PA}} = \Theta_{\mathrm{prior}} + X^\top(X X^\top + \lambda I)^{-1}(Y - X\Theta_{\mathrm{prior}})$ satisfies $P_{\ker X}\widehat\Theta_{\mathrm{PA}} = P_{\ker X}\Theta_{\mathrm{prior}}$.
2. Evaluate $\Theta_0$ and $\widehat\Theta_{\mathrm{PA}}$ explicitly on $(X, V_{\mathrm{sel}}, Y, \lambda)$ above. What happens when an unseen user query attends 100% to slot 2 (`q_new` weight `(0, 1)`) under each method?

**(b) Exact `KV.U1-E` Ratio Cancellation Check:** Two cache slots $(a_1, k, v_1) = (2, k, 10)$ and $(a_2, k, v_2) = (3, k, 20)$ share identical projected key $P_S(k_1) = P_S(k_2) = k$. Merge them into a single slot $(\widehat a, k, \widehat v)$ and verify directly that Theorem 19.1's exact cancellation identity $\sum_{i} a_i \widehat a (v_i - \widehat v) = 0$ holds identically.

<!-- SOLUTION_START: Show Worked Solution (Problem 6.2) -->
**(a) Nullspace Proof & Numerical Comparison:**  
1. *Whiteboard proof:* Every vector in $\operatorname{im}(X^\top)$ is orthogonal to $\ker(X)$, so $P_{\ker X} X^\top = 0$. Therefore:
   $$P_{\ker X}\Theta_0 = (P_{\ker X} X^\top)(X X^\top + \lambda I)^{-1} Y = \mathbf{0},$$
   $$P_{\ker X}\widehat\Theta_{\mathrm{PA}} = P_{\ker X}\Theta_{\mathrm{prior}} + (P_{\ker X} X^\top)(X X^\top + \lambda I)^{-1}(Y - X\Theta_{\mathrm{prior}}) = \mathbf{P_{\ker X}\Theta_{\mathrm{prior}}}. \quad \square$$
2. *Explicit evaluation:* Since $X X^\top + \lambda = 1 + 0.1 = 1.1$:
   - Zero-centered ridge: $\Theta_0 = \begin{pmatrix} 1 \\ 0 \end{pmatrix}\frac{2.4}{1.1} = \begin{pmatrix} \mathbf{2.1818} \\ \mathbf{0.0000} \end{pmatrix}$ — **slot 2's value `5.0` is completely erased to `0.0`!**
   - Prior-Anchored `PA-AM`: $\widehat\Theta_{\mathrm{PA}} = \begin{pmatrix} 2.0 \\ 5.0 \end{pmatrix} + \begin{pmatrix} 1 \\ 0 \end{pmatrix}\frac{2.4 - 2.0}{1.1} = \begin{pmatrix} \mathbf{2.3636} \\ \mathbf{5.0000} \end{pmatrix}$ — slot 1 recalibrates cleanly toward `2.4` while **unseen slot 2 stays intact at `5.0`**. A fresh mixture $(1/2,1/2)$ instead gives $3.6818$ versus the prior $3.5$. Only the nullspace component is protected.

**(b) Exact `KV.U1-E` Merging:**  
Set $\widehat a = a_1 + a_2 = 2 + 3 = \mathbf{5}$ and $\widehat v = \frac{a_1 v_1 + a_2 v_2}{a_1 + a_2} = \frac{2(10) + 3(20)}{5} = \mathbf{16}$. Checking Theorem 19.1's grouped sum for projected key $b = 2 P_S(k)$:
$$a_1 \widehat a (v_1 - \widehat v) + a_2 \widehat a (v_2 - \widehat v) = 2(5)(10 - 16) + 3(5)(20 - 16) = -60 + 60 = \mathbf{0} \text{ identically!}$$
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 6.3 | ★★★ Debugging Clinic | The Unbreakable Orthogonal-Needle Floor (`KV.U2-R`) & Architectural Seams -->
**(a) Exact Passkey Rank & Bit Floors (`KV.U2b` & `KV.U2-R`):** A prompt hides $K = 64$ independent random passkeys, each drawn from an alphabet of $A = 1{,}024$ symbols, encoded in orthogonal keys $k_i = e_i$ and queried at logit sharpness $s = 12$. A vendor claims their universal $b = 16$-slot KV compressor reproduces all 64 passkey queries with RMS error `< 0.10`.
1. Using `KV.U2-R` (Theorem 21.1), compute $\lambda = \frac{e^s - 1}{e^s + K - 1}$ and the **exact unbreakable RMS error floor** $\lambda\sqrt{\frac{K - b}{K}}$ for compressing $K = 64 \to b = 16$ slots. Can *any* 16-slot attention cache meet `< 0.10`?
2. Using `KV.U2b`, compute the absolute minimum number of bits $K \log_2 A$ required by *any* architecture (attention, recurrent, or nonlinear) to store the 64 passkeys without confusion.

**(b) Architectural Seams Audit (`KV.U1-E`):** Identify specifically how **each** of three modern Transformer design choices constrains exact key-value merging from Theorem 19.1: *(1) RoPE*, *(2) GQA*, and *(3) QK-Norm*.

<!-- SOLUTION_START: Show Worked Solution (Problem 6.3) -->
**(a) Unbreakable Orthogonal-Needle Floors:**  
1. Since $e^{12} \approx 162{,}754.79$:
   $$\lambda = \frac{e^{12} - 1}{e^{12} + 63} \approx \mathbf{0.999607}, \qquad \sqrt{\frac{K - b}{K}} = \sqrt{\frac{64 - 16}{64}} = \sqrt{\frac{3}{4}} \approx \mathbf{0.866025}.$$
   Multiplying gives the exact Eckart–Young RMS floor:
   $$\mathrm{RMS}_{\min} = 0.999607 \times 0.866025 = \mathbf{0.8657} \;\gg\; 0.10!$$
   The vendor's `< 0.10` claim is **mathematically impossible** — no 16-slot linear value readout can represent 48 discarded orthogonal singular directions ($\sigma_j \approx 0.9996$).
2. By `KV.U2b`, storing 64 independent passkeys from $A = 1{,}024 = 2^{10}$ distinct values requires at least
   $$B_{\min} = 64 \times \log_2(1024) = 64 \times 10 = \mathbf{640\text{ bits}}$$
   for *every* possible architecture, recurrent or attentional.

**(b) Three Architectural Seams:**  
1. **RoPE (Rotary Position Embeddings):** Applies position-dependent rotations $R(t)$ to keys and queries, so effective inner products depend on relative displacement $t_q - t_k$; merging keys across different positions $t_1 \neq t_2$ must respect rotated effective keys rather than raw static vectors.
2. **GQA (Grouped-Query Attention):** Multiple query heads ($G = 4$) read the same KV head with different query distributions, so exact merging must hold simultaneously across all $G$ query heads (and motivates Chapter 20's per-query-head Empirical-Bayes biases $\beta^{(g)}$!).
3. **QK-Norm:** Projects queries onto a sphere $\|q\|_2 = \text{const}$ rather than an open linear subspace $S$, breaking `KV.U1-E`'s open-subspace linear independence hypothesis (two exponentials can behave identically on a sphere only up to spherical-harmonic constraints!).
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 6.4 | ★★★★ Systems Challenge | Full Four-Axis Packed VRAM Audit -->
You are budgeting KV-cache memory for a single $L = 65{,}536$-token session on a `48`-layer Transformer with $H_{\mathrm{KV}} = 8$ KV heads, GQA group size $G = 4$ (`32` query heads), head dimension $d_k = d_v = 128$, and FP16 (`2` bytes/element) baseline storage.

**(a) Baseline FP16 VRAM:** Compute exact baseline KV memory $B_0$ in MiB and GiB.  
**(b) Core Compacted KV Payload (Axes I–IV):** Now combine four realistic architectural & compression choices:
- **Axis IV (3:1 Hybrid):** `36` layers use $O(1)$ GatedDeltaNet recurrent state; only `12` layers keep Full-Attention KV caches.
- **Axes I & II (`8×` Token Compaction):** Retain $m = 8{,}192$ slots per KV head across the `12` Full-Attention layers.
- **Axis III (Key-Protected Channels):** Store keys at full $d_k = 128$ in **8-bit** (`1 byte`), and `V–O`-truncated values at $r_v = 64$ in **4-bit** (`0.5 bytes`).

Compute the core compacted KV payload $B_{\mathrm{core}}$ in MiB and the **naive** headline ratio $B_0 / B_{\mathrm{core}}$.  
**(c) Honest Packed VRAM Audit (Chapter 21 Equation):** Now charge **every auxiliary byte**:
1. Coupled Empirical-Bayes per-query-head FP16 biases $\beta^{(g)}$ (`G = 4` FP16 values $= 8$ bytes/slot; verify this equals `1.5625%` of a baseline `512`-byte FP16 slot!);
2. Per-slot quantization scales (`1` FP16 K-scale $+$ `1` FP16 V-scale $= 4$ bytes/slot);
3. Fixed $O(1)$ recurrent state across all `36` DeltaNet layers $= 12.0\text{ MiB}$.

Compute total honest VRAM $B_{\mathrm{total}}$, the **true packed compression ratio** $\mathcal{R} = B_0 / B_{\mathrm{total}}$, and the percentage of packed VRAM consumed by auxiliary metadata + recurrent state.

<!-- SOLUTION_START: Show Worked Solution (Problem 6.4) -->
**(a) Baseline FP16 VRAM:**  
Each FP16 KV slot stores $(128 + 128) \times 2 = 512$ bytes. Across $48 \times 8 \times 65{,}536 = 25{,}165{,}824$ total head-token slots:
$$B_0 = \frac{48 \times 8 \times 65{,}536 \times 512}{1024^2} = \mathbf{12{,}288\text{ MiB} = 12.00\text{ GiB}}.$$

**(b) Core Compacted KV Payload (Axes I–IV):**  
Total retained Full-Attention head-slots $= 12 \times 8 \times 8{,}192 = 786{,}432$ slots.  
Each compacted slot uses $128(1\text{ B}) + 64(0.5\text{ B}) = 128 + 32 = \mathbf{160\text{ bytes}}$ (`3.2×` smaller than `512 B`). Thus:
$$B_{\mathrm{core}} = \frac{786{,}432 \times 160}{1024^2} = \mathbf{120.0\text{ MiB}}, \qquad \mathcal{R}_{\mathrm{naive}} = \frac{12{,}288}{120.0} = \mathbf{102.40\times}.$$

**(c) Honest Packed VRAM Accounting:**  
1. *GQA per-query-head biases $\beta^{(g)}$:* $8 / 512 = \mathbf{1.5625\%}$ of a baseline FP16 slot. Across `786,432` retained slots: $786{,}432 \times 8 / 1024^2 = \mathbf{6.0\text{ MiB}}$.
2. *Per-slot K/V scales (`4 B/slot`):* $786{,}432 \times 4 / 1024^2 = \mathbf{3.0\text{ MiB}}$.
3. *36-layer recurrent DeltaNet state:* **$\mathbf{12.0\text{ MiB}}$**.

Summing all components honestly:
$$B_{\mathrm{total}} = 120.0 + 6.0 + 3.0 + 12.0 = \mathbf{141.0\text{ MiB}},$$
$$\mathcal{R}_{\mathrm{honest}} = \frac{12{,}288}{141.0} \approx \mathbf{87.15\times} \quad (\text{not } 102.4\times!).$$
Auxiliary metadata + recurrent state account for **$21.0 / 141.0 = \mathbf{14.89\%}$** of total packed VRAM — proving why serious systems benchmarks must always charge biases, scales, indices, and $O(1)$ states on the balance sheet!
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
