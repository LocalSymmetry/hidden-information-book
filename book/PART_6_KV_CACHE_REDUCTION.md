# PART VI — WHY TRANSFORMER KV CACHES CAN BE MUCH SMALLER

Everything we built across Parts I through V — observation fibers, fault-tolerant measurements, linear minimax recovery, activation quotients, experimental hygiene, operator gauges, attention-sink curvature, and looped causal cuts — now converges on the defining memory bottleneck of modern Large Language Models: **the Transformer key–value (KV) cache.**

---

## Chapter 19 — Attention Is a Reverse Measurement System
### *Exponential-Ratio Equality (`KV.U1-E`), Smooth Moment Collapse, Tropical Needles, and the Shift-Invariant Span $R_g$*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-19)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A 32-layer Transformer serving one 32K-token conversation eats `4.00 GiB` of GPU VRAM in KV cache alone — and fixed-key Softmax has zero algebraic kernel, making the cache *look* incompressible!
> - **Hidden Cause:** Softmax is an exponential activation probe running in reverse (stored keys/values = dataset; future queries = probes). A small logit span $R_g(\delta)$ controls a local approximation. A large span prompts a check for concentrated attention.
> - **Core Law (`KV.U1-E`, `MMA.2/2c`, `KV.U1b+`)** Exact equality compares $N(q)/D(q)$ on the query domain. On unrestricted virtual slots, $1+\operatorname{rank}(C_g)$ slots suffice for first-order matching. A cubic log-mass bound also requires matching the key covariance. Deleting mass $\tau$ changes the response by at most $D_V\tau$.
> - **5-Minute Check** Try the study’s median prefix span cutoff of 8. Validate it on the intended workload against retained mass and output error.

#### Opening Failure & Intuition

A 32-layer Transformer with $H_{\mathrm{KV}} = 8$ KV heads, $d_k = d_v = 128$, and FP16 storage serving one user at context length $L = 32{,}768$ consumes:
$$B_0 = 32 \times 8 \times 32{,}768 \times (128 + 128) \times 2\text{ bytes} = \mathbf{4.00\text{ GiB}} \quad \text{(for one conversation!)}.$$
Look at a single causal attention head over cached triples $C = \{(k_i, v_i, a_i)\}_{i=1}^L$ ($a_i > 0$):
$$N(q) = \sum_{i=1}^L a_i e^{q^\top k_i} v_i, \qquad D(q) = \sum_{i=1}^L a_i e^{q^\top k_i}, \qquad F_C(q) = \frac{N(q)}{D(q)} = \sum_{i=1}^L p_i(q) v_i.$$
The stored keys and values form the dataset, and future queries probe it. Fix the keys and positive masses. On an open set in $S$, equality of outputs identifies $\sum_{i:P_S k_i=u}a_i v_i$ at each projected key $u$. It identifies the individual values when those projected keys are distinct. Problem 6.2 shows the repeated-key case.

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
Around an anchor query $q_0$ ($q = q_0 + \delta$), shifting every key by a constant leaves Softmax invariant. The exact **shift-invariant sensitivity ruler** of token group $g$ is its **logit span** $R_g(\delta) := \max_{i\in g}\delta^\top k_i - \min_{i\in g}\delta^\top k_i$. Exact exponential-family calculus gives $\nabla\log Z(q_0) = \mu_k$, $\nabla^2\log Z(q_0) = H_{kk}$, $\nabla F(q_0) = C_{vk} = \operatorname{Cov}_{p(q_0)}(v, k)$, and Cohen and Fausti’s sharp Hilbert-metric bound (`KV.U1a+`, `tv_chord_bound`) with $R_e$ the oscillation of the additive logit perturbation and TV equal to half the $L^1$ distance gives $\operatorname{TV}(p, \widehat p) \le \tanh(R_e / 4)$!

1. **Regime 1 — Smooth-Kernel Heads ($R_g(\delta)$ Small, Axis I):** Softmax acts like a low-order Taylor series:
   $$\|F_g(q_0 + \delta) - \mu_{v,g} - C_g\delta\|_2 \le \frac{D_g R_g(\delta)^2}{8}.$$
   For unrestricted virtual keys, values and positive masses, matching $(Z_0,\mu_k,\mu_v,C_g)$ takes exactly **$1+\operatorname{rank}(C_g)$** slots (`MMA.2`). Centering $b$ slots leaves rank at most $b-1$. Conversely, factor $C_g=AB^\top$ and apply $A$ and $B$ to the same centered isotropic simplex, add the two means and give each slot equal mass at the anchor. Ying et al. use this simplex construction for selected key directions in MoMA-S (Proposition 3). Here the rank counts the full output Jacobian.
   - *Gauge choice (`MMA.2c`)* In the rank-one model $\widehat H=\rho kk^\top$, the least-squares fit to directional curvature is $\rho_Z^*=\mathbb E[(\delta^\top H\delta)(k^\top\delta)^2]/\mathbb E[(k^\top\delta)^4]$ when the denominator is positive. The residual can be nonzero.
   - *Cubic certificate (`MOM.3` and `KV.U1b+`)* If anchor mass, key mean and key covariance all agree, the group log masses satisfy $|A_g-\widehat A_g|\le (R_g^3+\widehat R_g^3)/(36\sqrt3)$. The third derivative along the perturbation is a signed third central moment. Its sharp range bound is $R^3/(6\sqrt3)$ for each distribution before applying Taylor’s theorem.
2. **Regime 2 — Concentrated attention (Axis II)** A large span can coexist with many tied leaders. Inspect the mass on a proposed retained set $S$ and its nonempty complement $D$. Writing the full output as the mixture of the two conditional means gives the **support deletion law** (`support_deletion_bound`).
   $$\|F(q) - F_S(q)\|_2 = \tau(q)\|F_D(q) - F_S(q)\|_2 \le D_V\tau(q), \qquad \tau(q) := \sum_{i \notin S} p_i(q).$$

Gnomon reports six of six preregistered checks passed on 18 validation articles (`LLM-GAUGE-12`). The geometric router alone ran **6.81×** faster on GPT-2 and **10.99×** faster on Pythia-160M than two-fold causal validation. In a separate all-layer GPT-2 test at 16× middle-cache compression, `RG-PA-NBAC` reduced excess perplexity over full attention from 6.534 for TopK-RMS to 4.501, a 31.1% reduction.

#### When This Works — and Where It Breaks
- **Strengths.** Prefix spans can screen for local approximation error without an extra forward pass. Test sparse retention directly whenever that bound is loose.
- **Limitations & Failure Boundaries:** Single-anchor `MMA` fails sharply on deep tropical heads (`GPT-2` L5/L10), and `KV.U1-E` exact cancellation applies only over the supported query subspace $S$.

#### Practitioner Checklist & Next Bridge
- **Measure prefix logit span $R_g(\delta_{\mathrm{pref}})$ per head before choosing a compression mechanism.**
- *Next:* When you retain a sparse subset of tokens and fit recalibration biases/values on calibration queries, how do you avoid silently destroying unseen future questions — and how do channel truncation and hybrid recurrent layers stack on top?

#### Sources and contributions for Chapter 19

**What we contribute.** The chapter characterizes equality by projected sums of key pairs and separates two matching targets. The Gnomon analysis gives the minimum slot count for the complete first-order response via cross-covariance rank, then fits curvature within a rank-one factorization.

##### Earlier and related work

- [Wainwright & Jordan (2008), Graphical Models, Exponential Families, and Variational Inference](https://www.cs.columbia.edu/~blei/fogm/2025F/readings/WainwrightJordan2008.pdf#page=62). Proposition 3.1 gives the log-partition derivatives. Adding a value statistic and taking the mixed derivative gives the attention Jacobian.
- [Cohen & Fausti (2023, revised 2024), Hyperbolic contractivity and the Hilbert metric on probability measures](https://arxiv.org/abs/2309.02413). Theorem 5.1 and Corollary 5.2.1 give the sharp Hilbert-to-variation bound. With TV equal to half the L1 distance, the log-likelihood ratio oscillation R gives tanh(R/4).
- [Sharma, Devi, Kapoor, Ram & Barnett (2009), A brief note on some bounds connecting lower order moments for random variables defined on a finite interval](https://www.researchtrend.net/ijtas/tas12/20%20R%20SHARMA.pdf). Corollary 1, equation (9), bounds the signed third central moment given mean and variance. Optimizing over feasible moments and including the two-point endpoint law yields the range-cubed bound. Taylor’s factor 1/6 gives the log-mass remainder.
- [Julier & Uhlmann (2002), Reduced sigma point filters for the propagation of means and covariances through nonlinear transformations](https://doi.org/10.1109/ACC.2002.1023128). The reduced sigma-point construction predates virtual KV slots. A centered simplex in r dimensions realizes isotropic covariance using r + 1 points.
- [Li, Li & Lan (2026), MomentKV: Closing the Directional Gap in KV Cache Eviction for Long-Context Inference](https://arxiv.org/abs/2606.01563). MomentKV stores the evicted count, key and value means and value–key covariance to repair attention. This is direct precedent for moment summaries of a discarded tail.
- [Ying et al. (2026), MoMA: Query-Anchored Moment Merging for Reusable Video KV Caches](https://arxiv.org/html/2612.24377v1). The 15 December preprint gives equal-key merging in Proposition 1. Equation (7), Proposition 3 and Appendix A.8 give r + 1 regular-simplex slots with logit biases matching anchor mass, means, projected key covariance and output Jacobian. Their r counts selected key directions.
- [Usami, Hara, Tsuboi & Matsuda (2026), Exact Fusion of Softmax Attention Heads Can Require Exponentially Many Atoms](https://arxiv.org/abs/2611.02943). The exact fusion problem also compares normalized exponential sums on an open query set. Its atom-count obstruction concerns fusing heads. Theorem 19.1 compares two fixed caches by grouping projected key sums.

##### Project records

- [LocalSymmetry / Gnomon (2026), Gauge-Calibrated and Prior-Anchored Attention Compaction: Rank Barriers, Nullspace Collapse, and Zero-Cost Regime Routing in Transformer KV Caches](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction). The 18 December working draft supplies MMA.2, MMA.2b–c, MMA.8 and the LLM-GAUGE-12 and all-layer comparisons. MomentMatchedAttention.lean checks the rank obstruction, simplex identities given their inputs and gauge identities. The curvature argument is in the manuscript.

---

## Chapter 20 — What a Transformer Actually Needs to Remember
### *Prior-Anchored Dual-Ridge, GQA Empirical Bayes, Deletion + Value-Freeze, `V–O` Rank, and Hybrid $3:1$ Recurrent Causal Cuts*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-20)

> **TL;DR — Diagnostic Card**
> - **Symptom** Gnomon’s PG2 reproduction reached 228.9 million perplexity on Pythia-160M at 4× and 63/179 on the Qwen3-4B QuALITY pilot at 10× context prefill.
> - **Hidden Cause** An unconstrained minimum-norm fit discards components in $\ker X$. A shared bias can also force distinct query heads to compromise. Test both mechanisms separately.
> - **Core Law (`KV.U1e–g`, `Q.5`, `S.5`)** Center the unconstrained fit on retained masses and values to preserve its nullspace component. Test coupled per-head biases, frozen values, channel reduction and recurrent state separately.
> - **5-Minute Check** Compare the centered fit with zero-centered ridge and simple TopK. For GQA, add `eb_coupled_del_vfreeze` and vary key and value precision separately.

#### Opening Failure & Intuition

Three real deployment puzzles stand between Chapter 19's theory and radical real-world KV reduction:
1. Why did Gnomon’s PG2 reproduction of Attention Matching (Zweiger et al., `arXiv:2602.16284`) reach such high perplexity on Pythia-160M?
2. When do separate biases help four query heads sharing one KV head?
3. How much long-range communication actually flows through Full-Attention KV vs. $O(1)$ recurrent state in a modern hybrid LLM like `Qwen/Qwen3.8-27B`?

#### Exact Mathematics Built From Basics

##### 1. Prior-Anchored Dual-Ridge (`PA-AM`, `KV.U1e`)
Zweiger et al. fit mass multipliers $B=e^\beta$ by nonnegative least squares and then fit values $V'$ by least squares. For a fixed unconstrained linear fit $X\Theta\approx Y$, a minimum-norm solution or zero-centered ridge gives $P_{\ker X}\Theta_0=0$. A calibration null direction is a combination of retained slots. It can be a single slot if the corresponding column is zero.

For $\lambda>0$, Gnomon applies standard centered ridge with the unmodified retained cache as its prior $\Theta_{\mathrm{prior}} = (\mathbf{1}, V_{\mathrm{sel}})$:
$$\widehat\Theta = \Theta_{\mathrm{prior}} + X^\top(X X^\top + \lambda I)^{-1}(Y - X\Theta_{\mathrm{prior}}) \quad \Longrightarrow \quad P_{\ker X}\widehat\Theta = P_{\ker X}\Theta_{\mathrm{prior}}!$$
A feature row in $\ker X$ retains its prior linear prediction exactly. A fresh mixture may also project onto the row space, as Problem 6.2 shows. The identity holds before any clipping of mass multipliers. Gnomon’s implementation clips them, so verify the final prediction separately.

Gnomon reports lower perplexity for `PA-AM` than for its PG2 and zero-centered ridge arms in all nine WikiText-103 model-by-ratio cells. Reported compaction speedups over the reproduction were 2.5×–3.9× on WikiText-103 and 1.5×–1.7× on QuALITY. At 10× QuALITY context prefill on Qwen3-4B, PG2 scored 63/179, PA-AM 103/179 and TopK 100/179. TopK compacted about 2.34× faster than PA-AM in that cell.

##### 2. Coupled Hierarchical Empirical Bayes + Deletion + Value-Freeze (`Q.5` & `exp_b2_del_vfreeze`)
On `Qwen3-4B` (`32Q:8KV` GQA + QK-Norm), giving each of the $G = 4$ query heads its own scalar bias $\beta^{(g)}$ costs just $4/(128 + 128) = \mathbf{1.56\%}$ slot overhead. The 1.56% uses four FP16 biases against 256 FP16 key and value coordinates per slot. Conditional on the jointly fitted shared center $\widehat B_{\mathrm{shared}}$, each head has the update
$$\widehat B^{(g)} = \widehat B_{\mathrm{shared}} + M^{(g)\top}\bigl(M^{(g)} M^{(g)\top} + \lambda_h I\bigr)^{-1}\bigl(\mathbf{1} - M^{(g)}\widehat B_{\mathrm{shared}}\bigr),$$
which Gnomon tested with single-deletion selection and **frozen original values** $V_{\mathrm{sel}}$ (`eb_coupled_del_vfreeze`). On the historical `Qwen/Qwen3-4B` `WikiText-103/test` panel, this gave the lowest perplexity among the compared arms at all three middle-cache ratios. The following p-values use paired two-sided Wilcoxon signed-rank tests on 24 document losses.
- **`4×`:** PPL **`11.3444`** (beat `PA-AM` `23/24`, $p = 2.38\times 10^{-7}$; beat `TopK` `21/24`, $p = 5.33\times 10^{-5}$),
- **`8×`:** PPL **`11.5235`** (beat `PA-AM` `24/24`, $p = 1.19\times 10^{-7}$; beat `TopK` `21/24`, $p = 3.93\times 10^{-6}$),
- **`16×`:** PPL **`12.0751`** (beat `PA-AM` `21/24`, $p = 1.67\times 10^{-6}$; beat `TopK` `19/24`, $p = 5.33\times 10^{-5}$),
On the historical QuALITY panel, the 10× prefill result was **106/179 (59.22%)**. The first 20 development records cover only 12 distinct articles. Treat question-level tests as descriptive and resample whole articles for uncertainty.

**How to read the ratios.** A 1,024-slot prefix always keeps 8 initial and 120 recent tokens. Compressing only the middle by 4, 8 or 16 leaves 352, 240 or 184 total slots. Effective slot compression is therefore 2.91×, 4.27× or 5.57×. Byte accounting must include metadata. Each 128-token continuation contributed 127 scored transitions.

**Evidence boundary.** These panels had been inspected previously. The original Qwen baseline recorded a no-change injection discrepancy of 0.002723 nats in negative log likelihood. It missed the planned 0.001 threshold but passed the runner's 0.01 check. The combined comparison reused baseline results with a different injection path. The discrepancy is a reason to replay both paths at matched precision. Its value cannot simply be subtracted from an effect estimate.

##### 3. Axis III (`V–O` Rank & Key Protection) and Axis IV (Hybrid $3:1$ Recurrent Causal Cuts)
- **Channel Truncation & Asymmetric Quantization (`KV.U1f`, `Q.3b`, `Q.6`):** Using Chapter 15's `V–O` gauge, weighted SVD on $O\Sigma_h^{1/2}$ compresses stored value width $d_v \to r_v$ with exact MSE $\sum_{j>r_v}\sigma_j(O\Sigma_h^{1/2})^2$. Meanwhile key-value quantization obeys $\|F - \widehat F\|_2 \le D_V\tanh(\frac{1}{4}\operatorname{osc}_i(q^\top\Delta k_i + \Delta\log a_i)) + \sum_i \widehat p_i \|\Delta v_i\|_2$: a common logit shift cancels, while value errors may dominate for other inputs. Compare bit allocations at equal packed bytes on the intended workload.
- **Bounded-logit recurrence and a hybrid intervention (`KV.U1g++`, `EXT-13/14B`, `S.5`).** For fixed dimension, degree and bounded logits, a polynomial kernel admits a finite additive feature state, provided the approximate normalizer stays positive. Its dimension can grow rapidly with degree. Gnomon separately reports a three-way intervention on Qwen3.8-27B at cut 24 using FP32 computations on 24 WikiText-103 blocks. The percentages below describe the chosen intervention and attribution rule.
  - **Live `T = 1` (`long_suffix [64..127]`):** the GatedDeltaNet matrices received **78–84%** of the measured attribution (`M_9`: $\phi_D = 0.839, \phi_K = 0.161, \phi_C = 0.000$; `M_8`: $\phi_D = 0.783, \phi_K = 0.215$).
  - **Frozen Full-Attn KV at `t = 2` (`EXT-14B`):** The reported attribution under that freeze was **`99.99% D / 0.00% K / 0.01% C`** (`Gate 3 max = 0.0027`, interaction `1.9e-5`), costing only **`+0.00247 nats` (`+0.25%` PPL)** across `T = 3` passes!

#### When This Works — and Where It Breaks
- **Strengths.** The four interventions act on different parts of the system. Test them together because preserving the nullspace alone cannot protect every new query.
- **Limitations & Failure Boundaries:** (1) `PA-AM` only protects unseen queries to the extent that the unmodified retained prior $(\mathbf{1}, V_{\mathrm{sel}})$ is good (`KV.U2d`). (2) An $O(1)$-in-sequence-length recurrent state is **not zero memory** and cannot replace Full Attention on arbitrary dense passkey retrieval (proved next in Chapter 21!).

#### Practitioner Checklist & Next Bridge
- **Compare PA-AM and TopK at matched storage. On GQA, test coupled head biases and frozen values, then vary key and value precision independently.**
- *Next:* Put all four axes together with honest packed-byte accounting — and prove the exact mathematical floor where compression MUST stop.

#### Sources and contributions for Chapter 20

**What we contribute.** Gnomon uses retained masses and values as the center for two calibration fits, then tests a coupled per-query-head bias estimate with deletion-based selection and frozen values. The book connects these specific choices to a projection identity and records where a simple selector is competitive.

##### Earlier and related work

- [Zweiger, Fu, Guo & Kim (2026), Fast KV Compaction via Attention Matching](https://arxiv.org/abs/2602.16284). Pages 3–4 separate nonnegative least squares for attention mass from least squares for values. The Gnomon PG2 implementation and its zero-centered ridge ablation have separate results.
- [Rasmussen & Williams (2006), Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/chapters/RW2.pdf). Chapter 2, equation (2.38), gives the nonzero-mean update. A linear kernel recovers the prior-centered dual ridge formula. Orthogonal projection gives its nullspace identity.
- [Lianjun Liu et al. (2026), KVSlimmer: Theoretical Insights and Practical Optimizations for Asymmetric KV Merging](https://arxiv.org/abs/2603.00907). Earlier asymmetric KV merging with Hessian-based closed-form optimization. The paper motivates separate treatment of keys and values.
- [Jiang & Jin (2026), KVSculpt: KV Cache Compression as Distillation](https://arxiv.org/abs/2603.27819). Alternates continuous optimization of compressed keys and least-squares fitting of values, with adaptive budgets. This is a close alternative to fitting selected entries.
- [Zirui Liu et al. (2024), KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750). KIVI quantizes keys per channel and values per token. Asymmetric grouping and assigning more bits to keys are distinct design decisions.
- [Yang, Kautz & Hatamizadeh (2024), Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464). Source for the gated delta rule and hybrid recurrent architectures. The particular cross-layer intervention percentages are local measurements.
- [Pang et al. (2022), QuALITY: Question Answering with Long Input Texts, Yes!](https://aclanthology.org/2022.naacl-main.391/). Introduces the long-document comprehension dataset. The first 20 development records and the prefill conditions are project choices.
- [Merity et al. (2016 preprint), Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). Introduces WikiText. The sampled blocks and compaction comparisons are from Gnomon.
- [Biderman et al. (2023), Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373). Pythia supplies the checkpoint used in the PG2 reproduction. The measured failure belongs to that run.

##### Project records

- [LocalSymmetry / Gnomon (2026), Gauge-Calibrated and Prior-Anchored Attention Compaction: Rank Barriers, Nullspace Collapse, and Zero-Cost Regime Routing in Transformer KV Caches](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction). Theorem MMA.10b, the PA-AM implementation in e2e_kv_engine.py and the three benchmark result files document the selected-entry prior, PG2 reproduction, WikiText-103 comparison and QuALITY development pilot.
- [LocalSymmetry / Gnomon (2026), Gnomon Operator-Quotient Gauge Theory for Sub-4-Bit Quantization and Coupled EB-GQA KV Compaction](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization). Q.5 and Experiments B and B2 document the coupled bias fit, deletion score, frozen values and Qwen3-4B panels. The 106/179 figure here refers to B2 context prefill at 10×. A separate weight-quantization arm has the same count.
- [LocalSymmetry / Gnomon (2026), QuALITY pilot records](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/results/results_qwen3_4b_quality_record.json). This record links questions to articles. Repeated articles reduce 20 records to 12 distinct article identifiers.
- [LocalSymmetry / Gnomon (2026), End-to-end study plan](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/PREREGISTRATION_E2E_RECORD.md). Describes the earlier QuALITY panel and eligibility rules. Reuse of the panel in a later comparison limits confirmatory interpretation.
- [LocalSymmetry / Gnomon (2026), Coupled bias study and amendment](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/PREREGISTRATION_GQQ_AND_GQA_EB.md). Amendment 1 corrects the four-cell baseline. Treat the later deletion and frozen-value variant as a follow-up. A single cell cannot verify the prespecified four-cell criterion.
- [LocalSymmetry / Gnomon (2026), Experiment B2 results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/results/results_exp_b2_del_vfreeze_qwen3_4b.json#L109-L124). The context-prefill result is 106 correct at 10×. The same file reports the other conditions and block-level perplexities.

---

## Chapter 21 — The Limit: What No Compression Method Can Remove
### *Four-Axis Error Certificates, Exact Packed Memory Accounting, Orthogonal-Needle Rank Floors, and the Natural-Context Hypothesis*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[OPEN]`

[Sources and contributions](#sources-and-contributions-for-chapter-21)

> **TL;DR — Diagnostic Card**
> - **Symptom** A headline compression ratio can omit metadata or obscure poor performance on multi-passkey queries.
> - **Hidden Cause** The triangle inequality lets us add stagewise upper bounds. Independent symbols impose a bit floor, while orthonormal value rows impose a rank floor on a fixed linear readout.
> - **Core Law (`KV.U1` and `KV.U2`)** For a specified set of future queries, count distinguishable responses. A useful working estimate counts retained needles plus the slots needed for the smooth groups. Tests must establish its accuracy on the chosen workload.
> - **5-Minute Check:** Compute full packed VRAM including biases/scales/indices/recurrent states, and test your compressed cache on an explicit multi-needle retrieval stress test alongside perplexity.

#### Opening Failure & Intuition

Can a fixed number of bits serve every future query at every context length? A family that encodes independent retrievable symbols rules this out. To see what a particular compression plan might save, we first calculate a hypothetical memory budget. Task quality requires a separate measurement.

#### Exact Mathematics Built From Basics

##### 1. Master Four-Axis Certificate & Honest Packed Memory Accounting (`KV.U1`)
Composing deletion ($F_0 \to F_1$), smooth virtual collapse ($F_1 \to F_2$), recalibration ($F_2 \to F_3$), channel truncation ($F_3 \to F_4$), quantization ($F_4 \to F_5$), and architectural state replacement ($F_5 \to F_6$) obeys, with **zero statistical independence assumptions** (`[FORMALIZED]` `four_axis_error_composition`):
$$\|F_0(q) - F_6(q)\|_2 \le D_V\tau(q) + D_V\tanh\!\left(\frac{\operatorname{osc}_g\Delta_g(q)}{4}\right) + \sum_g \widehat\pi_g(q)e_g(q) + E_{\mathrm{fit}} + E_{\mathrm{channel}} + E_{\mathrm{quant}} + E_{\mathrm{arch}}.$$
Evaluate the six errors on the same query in a common output norm. Here $\Delta_g$ is the group log-mass error, $e_g$ bounds the conditional group response error and $\widehat\pi_g$ is the new group probability. Each remaining $E$ bounds the change between consecutive systems. Sum over all retained layer–head pairs $h$, express every term in bytes, and include biases, scales, indices, recurrent state and resident metadata.
$$\mathcal{R} = \frac{D H_{\mathrm{KV}} L (d_k b_k^{(0)} + d_v b_v^{(0)})}{\sum_h m_h (d'_{k,h} b'_{k,h} + r_{v,h} b'_{v,h}) + B_{\mathrm{masses}} + B_{\mathrm{metadata}} + B_{\mathrm{recurrent}} + B_{\mathrm{aux}}}.$$
Consider this hypothetical packing plan for Chapter 19’s `4,096 MiB` example (`32` layers, `8` KV heads, `32K` tokens, `d=128`, FP16):
- Hybrid/layer sharing (`32 → 16` Full-Attn layers, `2×`) + token compaction (`32,768 → 2,048` slots, `16×`) + key-protected channel compression (`d_k=128` at `8-bit`, `r_v=64` at `4-bit`, `3.2×` $\implies 40\text{ MiB}$) + **`8 MiB` honest overhead** $= \mathbf{48\text{ MiB}} \implies \mathbf{85.33\times}$ total reduction! *(This budget illustrates how four modest, realistic reductions compound — actual task quality at any target ratio must always be verified empirically!)*

##### 2. The Exact Irreducibility Atlas (`KV.U2` & `KV.U2-R`)
> **Theorem 21.1 (Exact KV Irreducibility Atlas — `KV.U2`, `KV.U2-R`).**
> 1. **Metric covering (`KV.U2a`)** For deterministic fixed-length codes with arbitrary reconstruction functions, the minimum number of bits is $\lceil\log_2 N_{\rm ext}(\epsilon,\mathcal F_Q)\rceil$. Here $N_{\rm ext}$ is the size of a smallest external cover in uniform response error on $Q$. Each codeword supplies one center, and an index into such a cover suffices. A restricted decoder may require more.
> 2. **Independent Passkey Packing Floor (`KV.U2b`):** For $K$ orthogonal keys $k_i = e_i$ queried at $q_j = s e_j$ with $A$-ary independent values of separation $\Delta$, diameter $D$, and leakage $\tau = (K-1)/(e^s+K-1)$, a deterministic compressor whose entire input-dependent state is charged to $B$ bits and whose worst-case error is $\epsilon < \frac{1}{2}(\Delta - 2D\tau)$ must satisfy $B\ge\lceil K\log_2 A\rceil$. Two assignments differing at one key have responses at least $\Delta-2D\tau$ apart there, so all $A^K$ assignments need distinct states.
> 3. **Fixed value readout (`KV.U2-R` and `KV.U2c`)** Stack the responses of a single head at the test queries. If $\widehat Y=\widehat A\widehat V$ uses the same $b$ value rows for every query, then $\|\widehat Y-Y\|_F^2\ge\sum_{j>b}\sigma_j(Y)^2$ by Eckart–Young. Take $K$ orthogonal keys, logits $sI_K$ with $s>0$, and orthonormal value rows $VV^\top=I_K$. Then $Y=\operatorname{softmax}(sI_K)V$ has singular values $1,\lambda,\ldots,\lambda$, where $\lambda=(e^s-1)/(e^s+K-1)$. Exact equality requires $b\ge K$. For $b<K$, RMS Euclidean error per query is at least $\lambda\sqrt{(K-b)/K}$, about 0.8648 when $K=32,s=10,b=8$. A separate chain-rule bound limits the cross-cut Jacobian rank to $r$ if all dependence factors differentiably through an $r$-dimensional transcript (`U.L2-A`).
> 4. **Calibration nullspace (`KV.U2d`)** Suppose both $\Theta+U$ and $\Theta-U$ are admissible and $XU=0$. A fit using only the common calibration data cannot distinguish them. At feature row $x^\top$ the predictions differ by $2\|x^\top U\|$, so the worst error is at least $\|x^\top U\|$.

<!-- EXPLORE:needles -->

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
*One verified run gave* `Smooth 120->4 error: 0.001461 | Tropical 32->8 unbreakable RMS floor: 0.8648`.

The simplex construction uses a three-dimensional eigenspace with eigenvalue 1. Different numerical libraries can choose different bases for it. The first-order match survives a rotation, while the error at a finite step can change. A second run gave `0.001590` for the smooth example. The separate 32-to-8 bound in Figure 21.1 is the same in both runs.

#### The Natural-Context Hypothesis & Grand Synthesis

The two results suggest a model of when compression may work.
- **A candidate slot budget.** Keep $K_{\mathrm{needle}}$ selected tokens and use $r_{\mathrm{smooth}}=G+\sum_g\operatorname{rank}(C_g)$ slots for $G$ smooth groups. This counts a first-order construction. Uniform accuracy over future queries, extra curvature slots and the number of bytes per slot still require separate checks.
- **[OPEN] Natural-context hypothesis.** For which models, workloads and tolerances can we find such a partition with $K_{\mathrm{needle}}+r_{\mathrm{smooth}}\ll L$ and small held-out error? Compare natural prompts with dense retrieval tasks at equal measured storage.

Look back to **Chapter 1** one final time:
- **Chapter 1 (SQL):** A summary table is lossless iff every distinction needed by future business reports survives ($E_M \subseteq E_T$).
- **Chapter 5 (Coded Probes):** A measurement bank is fault-tolerant iff target-distinct signatures stay separated by $d_T \ge 2t + s + 1$.
- **Chapter 8 (Activations):** A neuron layer sees the exact parity-dilation quotient of its activation ($\ker\mathcal{O}_\phi$).
- **Chapters 17–18 (Quantization and loops).** Downstream sensitivity and coherent error across repeated uses guide what to measure when allocating precision.
- **Chapter 21 (KV Caches):** A compressed KV cache is faithful iff it preserves the future-query response function on $Q$ up to tolerance $\epsilon$, respecting the exact needle floor.

> **The goal is not to store everything. It is to preserve every distinction the future computation will need — and to know which distinctions cannot be discarded.**

#### Practitioner Checklist (Designing an Honest Compression Evaluation)
- **Report full packed VRAM including all auxiliary tables, biases, scales, indices, and recurrent states.**
- **Evaluate BOTH smooth fidelity (multi-domain KL, perplexity, CVaR95) AND sharp retrieval / decision tasks (long-context QA, multi-needle recall, discrete answer margins).**
- **Keep retrieval heads uncompressed when your workload is dense passkey/dictionary lookup ($K_{\mathrm{needle}} \approx L$).**

#### Sources and contributions for Chapter 21

**What we contribute.** The chapter puts the response-covering, bit-counting and rank tests side by side, with an explicit softmax spectrum for orthonormal values. It pairs these tests with a reproducible 120-to-4 example and a byte ledger for hypothetical hybrid caches.

##### Earlier and related work

- [Kolmogorov & Tikhomirov (1959), ε-entropy and ε-capacity of sets in function spaces](https://www.mathnet.ru/eng/rm7289). The covering and packing framework underlies KV.U2a–b. This chapter uses an external cover in the sup norm and allows arbitrary reconstruction functions for the exact fixed-length coding formula.
- [Eckart & Young (1936), The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367). The Frobenius error of rank-b approximation gives the singular-value tail in KV.U2-R and the weighted value-channel calculation in Chapter 20. The orthogonal example substitutes a particular response matrix.
- [Haris & Onak (2025), Compression Barriers in Autoregressive Transformers](https://proceedings.mlr.press/v291/haris25a.html). The COLT paper proves worst-case attention memory lower bounds via communication complexity, including linear dependence on context length in its high-dimensional regime. The chapter’s finite alphabet argument uses a simpler deterministic retrieval family.
- [Chen et al. (2026), Towards Tight Bounds for Streaming Attention](https://arxiv.org/abs/2606.07205). This preprint addresses precision-dependent streaming approximation with upper and lower bounds. It provides context for the limits of an informal slot-count model.
- [Katharopoulos, Vyas, Pappas & Fleuret (2020), Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236). The autoregressive feature-map recurrence precedes the additive state in Chapter 20 and the state accounting in Problem 6.4. State dimension and storage precision still matter.
- [Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). Problem 6.3(b) uses the position-dependent query and key rotations in RoPE. Equality must be checked after the rotations.
- [Ainslie et al. (2023), GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). Chapters 19–20 and Problem 6.3(b) rely on multiple query heads sharing key and value projections. Four query heads per KV head is a configuration choice.
- [Henry, Dachapally, Pawar & Chen (2020), Query-Key Normalization for Transformers](https://aclanthology.org/2020.findings-emnlp.379/). The original method normalizes queries and keys in the Euclidean norm. Problem 6.3(b) discusses the idealized fixed-radius domain. Implementations with learned scales or stabilizing offsets can differ.

---

## Part VI Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html#sources-and-contributions-for-chapter-19), [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#sources-and-contributions-for-chapter-20), [Chapter 21](https://localsymmetry.github.io/hidden-information-book/ch21.html#sources-and-contributions-for-chapter-21). The numerical examples and worked solutions are Gnomon teaching materials.
### *Logit Spans, Prior-Anchored Dual-Ridge, Orthogonal-Needle Floors, and Honest Packed-VRAM Audits*

These four culminating problems unite the entire book's arc — from exact exponential quotients and ridge nullspaces to honest GPU byte accounting and the unbreakable passkey floor.

<!-- PROBLEM_START: 6.1 | ★ Computation | Logit Span $R_g$, Sharp TV Stability & Cubic Log-Mass Bound -->
Compare two attention heads under query perturbation $\delta$:
- **Head A (Smooth Averaging):** shift-invariant logit span $R_g = 0.8$ and cross-covariance rank $\operatorname{rank}(C_g) = 5$ over `512` prefix tokens.
- **Head B (Tropical Induction Needle):** shift-invariant logit span $R_g = 24.0$.

**(a)** Compute the sharp multiplicative TV stability bound $\tanh(R_g / 4)$ (`KV.U1a+`) for both heads.  
**(b)** Assuming matched anchor mass, key mean and key covariance, and separately assuming equal spans $\widehat R_g=R_g$, compute the exact cubic log-mass error certificate $\frac{R_g^3 + \widehat R_g^3}{36\sqrt{3}}$ (`MOM.3` / `KV.U1b+`) for both heads.  
**(c)** How many virtual simplex slots $b = 1 + \operatorname{rank}(C_g)$ (`MMA.2`) does Head A require to reproduce its `512`-token group to first order, and what can the bound in (b) tell you about routing Head B?

<!-- SOLUTION_START: Show Worked Solution (Problem 6.1) -->
**(a) Sharp TV Stability Bounds ($\tanh(R_g/4)$):**  
- **Head A ($R_g = 0.8$):** $\tanh(0.8 / 4) = \tanh(0.2) \approx \mathbf{0.1974}$ (tightly controlled!).
- **Head B ($R_g = 24.0$):** $\tanh(24.0 / 4) = \tanh(6.0) \approx \mathbf{0.999988}$ (vacuous — attention mass can swing 100% onto a single needle!).

**(b) Sharp Cubic Log-Mass Certificates ($\frac{2 R_g^3}{36\sqrt{3}} = \frac{R_g^3}{18\sqrt{3}}$):**  
- **Head A ($R_g = 0.8$):** $\frac{0.8^3}{18\sqrt{3}} = \frac{0.512}{31.1769} \approx \mathbf{0.01642}$ (tiny!).
- **Head B ($R_g = 24.0$):** $\frac{24^3}{18\sqrt{3}} = \frac{13{,}824}{31.1769} \approx \mathbf{443.41}$ (a **$27{,}000\times$ explosion** in log-mass uncertainty!).

**(c) Routing Verdict:**  
Head A needs **six slots** for the first-order target, an 85.3× reduction in slot count. The 0.0164 certificate also requires the conditions in (b). For example, a key covariance of rank seven cannot be matched by six slots. Head B’s bound is inconclusive. Measure the mass retained by a sparse subset before choosing a route.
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
**(a) Two passkey tests (`KV.U2b` and `KV.U2-R`)** Use $K=64$ orthogonal keys $k_i=e_i$ and queries $q_i=12e_i$. For the rank test take $V=I_{64}$ and a single fixed $b=16$ value-row readout. A vendor claims RMS Euclidean error per query below 0.10. For the separate bit test let each value vary independently over a fixed alphabet of $A=1{,}024$ symbols. Require confusion-free recovery on every assignment from the stored bits and query alone.
1. Using `KV.U2-R` (Theorem 21.1), compute $\lambda = \frac{e^s - 1}{e^s + K - 1}$ and the **Eckart–Young lower bound on RMS error** $\lambda\sqrt{\frac{K - b}{K}}$ for compressing $K = 64 \to b = 16$ slots. Can *any* 16-slot attention cache meet `< 0.10`?
2. Using `KV.U2b`, compute the absolute minimum number of bits $K \log_2 A$ required by *any* architecture (attention, recurrent, or nonlinear) to store the 64 passkeys without confusion.

**(b) Architectural Seams Audit (`KV.U1-E`):** Identify specifically how **each** of three modern Transformer design choices constrains exact key-value merging from Theorem 19.1: *(1) RoPE*, *(2) GQA*, and *(3) QK-Norm*.

<!-- SOLUTION_START: Show Worked Solution (Problem 6.3) -->
**(a) Unbreakable Orthogonal-Needle Floors:**  
1. Since $e^{12} \approx 162{,}754.79$:
   $$\lambda = \frac{e^{12} - 1}{e^{12} + 63} \approx \mathbf{0.999607}, \qquad \sqrt{\frac{K - b}{K}} = \sqrt{\frac{64 - 16}{64}} = \sqrt{\frac{3}{4}} \approx \mathbf{0.866025}.$$
   Multiplication gives the following lower bound on RMS error.
   $$\mathrm{RMS}_{\min}\ge\lambda\sqrt{3/4}\approx 0.999607\times 0.866025 = \mathbf{0.8657} \;\gg\; 0.10!$$
   The vendor's `< 0.10` claim is **mathematically impossible** — no 16-slot linear value readout can represent 48 discarded orthogonal singular directions ($\sigma_j \approx 0.9996$).
2. By `KV.U2b`, storing 64 independent passkeys from $A = 1{,}024 = 2^{10}$ distinct values requires at least
   $$B_{\min} = 64 \times \log_2(1024) = 64 \times 10 = \mathbf{640\text{ bits}}$$
   for *every* possible architecture, recurrent or attentional.

**(b) Three Architectural Seams:**  
1. **RoPE (Rotary Position Embeddings):** Applies position-dependent rotations $R(t)$ to keys and queries, so effective inner products depend on relative displacement $t_q - t_k$; merging keys across different positions $t_1 \neq t_2$ must respect rotated effective keys rather than raw static vectors.
2. **GQA (Grouped-Query Attention):** Multiple query heads ($G = 4$) read the same KV head with different query distributions, so exact merging must hold simultaneously across all $G$ query heads (and motivates Chapter 20's per-query-head Empirical-Bayes biases $\beta^{(g)}$!).
3. **QK-Norm.** Exact Euclidean normalization can constrain queries to a sphere of positive radius. The open-set argument of Theorem 19.1 then needs a separate justification. For two individual exponentials, agreement on the entire sphere already forces their effective keys to be identical because the sphere spans the ambient space.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 6.4 | ★★★★ Systems Challenge | Full Four-Axis Packed VRAM Audit -->
You are budgeting KV-cache memory for a single $L = 65{,}536$-token session on a `48`-layer Transformer with $H_{\mathrm{KV}} = 8$ KV heads, GQA group size $G = 4$ (`32` query heads), head dimension $d_k = d_v = 128$, and FP16 (`2` bytes/element) baseline storage.

**(a) Baseline FP16 VRAM:** Compute exact baseline KV memory $B_0$ in MiB and GiB.  
**(b) Core Compacted KV Payload (Axes I–IV):** Use the following hypothetical design:
- **Axis IV (3:1 Hybrid):** `36` layers use $O(1)$ GatedDeltaNet recurrent state; only `12` layers keep Full-Attention KV caches.
- **Axes I & II (`8×` Token Compaction):** Retain $m = 8{,}192$ slots per KV head across the `12` Full-Attention layers.
- **Axis III (Key-Protected Channels):** Store keys at full $d_k = 128$ in **8-bit** (`1 byte`), and `V–O`-truncated values at $r_v = 64$ in **4-bit** (`0.5 bytes`).

Compute the core compacted KV payload $B_{\mathrm{core}}$ in MiB and the **naive** headline ratio $B_0 / B_{\mathrm{core}}$.  
**(c) Honest Packed VRAM Audit (Chapter 21 Equation):** Assume the following are the only additional resident bytes. This example has no separate positional indices, padding or workspace.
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
