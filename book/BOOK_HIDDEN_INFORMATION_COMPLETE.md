# HIDDEN INFORMATION
## What Data, Neural Networks, and Transformers Can See — and What They Cannot

### A Practitioner's Mathematical Guide — From Data Pipelines and Activation Geometry to Quantization, Looped Computation, and KV-Cache Compression

*LocalSymmetry · Gnomon Research Series · Second Edition (Public Release, December 2026)*

---

## Preface: Why This Book Exists

If you work as a data scientist, machine learning engineer, or applied statistician, you already know enough mathematics to understand the deepest mechanisms of modern AI. You know how to multiply matrices, check rank, and read a singular value decomposition. You know derivatives, Taylor approximations, and gradient descent. You know expectations, variance, covariance, ridge regression, and hypothesis testing.

Yet when a real system fails on Tuesday afternoon — a SQL dashboard hides a fraud ring, a design matrix blows up under measurement noise, ReLU stalls while Sigmoid flies, a 2-bit quantizer cuts calibration loss in half while wrecking perplexity, a looped Transformer peaks at depth 2, or a KV cache runs out of GPU memory — the literature fragments into six mutually incomprehensible dialects. Database theorists talk about functional dependencies and joins. Coding theorists talk about Hamming balls and proximity gaps. Deep-learning theorists talk about Hermite polynomials and neural tangent kernels. Systems engineers talk about Hadamard rotations, GPTQ, attention sinks, and FlashAttention.

**This book rests on one thesis: all of these failures are instances of the same underlying problem, and four undergraduate tools — linear algebra, calculus, probability, and statistics — are enough to master every single one of them.**

> **The Unifying Question:** *Which distinctions in the world survive a representation, under which measurements, at what precision, in the presence of which errors, and at what storage or computational cost?*

Every chapter returns to **five recurring diagnostic questions**:
1. **What information is present** in the underlying state?
2. **What distinctions can the representation see** (and what falls into its invisible fibers)?
3. **How stable are those distinctions** under noise, corruption, or rounding?
4. **What does the actual computation use** (vs. what merely sits in the representation unused)?
5. **What is the minimum memory or structure that must be retained** to preserve the answer?

---

## Four Reading Tracks (Start Where Your Problem Lives)

You do not need to read all 21 chapters sequentially on day one. Every chapter is self-contained enough to open cold during a real engineering problem, while linking cleanly into the full mathematical arc.

| Reading Track | Best For | Recommended Path |
|---|---|---|
| **Track 1: Data & Feature Pipelines** | Data scientists, analytics engineers, applied statisticians | Chapters **1 → 6**, then **13 → 14** |
| **Track 2: Neural Activations & Training** | ML engineers, deep learning practitioners | Chapters **1, 4, 6 → 14** |
| **Track 3: LLM Quantization & Loop Compute** | Inference engineers, model-compression researchers | Chapters **1, 6, 10, 14 → 18** |
| **Track 4: Complete Path to KV-Cache Compression** | Readers who want the full theory end to end | Chapters **1 → 21** + Appendix |

---

## How Every Chapter Works

To make this guide fast to navigate both as a textbook and as a desk reference, every chapter follows the same predictable rhythm:

1. **Evidence Badges** — telling you at a glance what is `[PROVED]`, `[FORMALIZED]`, `[NUMERICALLY CHECKED]`, `[PREREGISTERED]`, `[EMPIRICAL]`, `[COUNTEREXAMPLE]`, `[FAILED GATE]`, or `[OPEN]`.
2. **Diagnostic Summary Card (TL;DR)** — the real-world symptom, hidden cause, core mathematical law, and 5-minute check.
3. **Opening Failure & Plain-English Intuition** — why the problem hurts in practice, before any heavy symbols appear.
4. **Visual Diagram or Compact Comparison Table** — geometric intuition on one visual plane.
5. **Exact Mathematics Built From Basics** — short whiteboard proofs ($\le 6$ lines) right in the text; longer technical derivations tucked cleanly into optional proof drawers so practitioners never hit a wall while mathematicians can inspect every step.
6. **Worked Example & Executable Pure-Python/NumPy Lab** — tiny, deterministic, `< 1s` scripts with exact verified outputs so you can watch each theorem and counterexample happen live.
7. **When This Works — and Where It Breaks** — honest failure boundaries, negative results, and a concrete practitioner checklist.

### Mathematical Prerequisites & Notation Guard

The main text assumes strictly **linear algebra, calculus, probability theory, and statistics**. Whenever a specialized term appears (*quotient, dilation module, Hasse derivative, Hermite polynomial, Riccati equation, Schur complement, tropical limit, Krylov plateau*), we introduce it first through a $2 \times 2$ matrix, a 3-point table, or a 15-line Python script.

To prevent symbol collisions across six subfields, this book enforces a **Notation Guard** throughout:
- **$H_{\mathrm{Sh}}(X)$ or $H_{\mathrm{Sh}}(X \mid Y)$:** Shannon entropy / conditional entropy (never confused with a matrix).
- **$H_0, H_{\mathrm{sink}}, H_{\mathrm{reg}}$:** Activation covariance / curvature (Hessian) matrices.
- **$P_{\mathrm{check}}$:** Binary parity-check matrix of a fault-tolerant probe code.
- **$\mathcal{O}_\phi$ / $\mathcal{O}_T$:** Observation operators (activation probe vs. $T$-step recurrent observability stack).

### Evidence Discipline

We refuse to blur algebraic theorems, formal proof checks, toy simulations, and live language-model benchmarks into one generic claim of "proven." Throughout this book and its companion web reference hubs (`/theorems.html`, `/evidence.html`, `/negative-results.html`):
- A **formalized algebraic core** proves an exact mathematical statement under stated hypotheses; it does not prove that a specific neural network satisfies those hypotheses.
- An **empirical finding** reports exact preregistered budgets, byte counts, comparators, and statistical tests — and **failed gates appear right beside wins** as first-class scientific discoveries.

---

## Table of Contents

- **Part I — When Your Data Contains an Answer Your Model Cannot See**
  - **Chapter 1:** Where Information First Disappears *(Fibers, Quotients, Exact Recoverability, and the First-Loss Breakpoint)*
  - **Chapter 2:** When Tables Lie Without Containing a Single Wrong Number *(Join Fanout, Typed NULLs, Transportation Cycles, and Local vs. Joint Consistency)*
  - **Chapter 3:** Why Timing Is Information *(Temporal Binding, Post-Pooling Impossibility, and the Two-Fiber Shift Paradox)*
- **Part II — Enough Information Is Not the Same as Reliable Information**
  - **Chapter 4:** Bits, Surprise, and Invisible Interactions *(Hartley vs. Shannon Private Bits, XOR, and the Walsh Feature Table)*
  - **Chapter 5:** Can You Trust Your Measurements? *(Shadows, Fault-Tolerant Probe Banks, Joint Agreement, and Factorial-Free Derivatives)*
  - **Chapter 6:** Why Some Recoverable Answers Are Practically Unrecoverable *(Linear Minimax Recovery $\|BA^\dagger\|_2$, SVD Ellipses, Saturated-Core Stable Dilworth, and the $30 \to 35 \to 40$ Cliff)*
- **Part III — Why Neural Activations See Different Shapes**
  - **Chapter 7:** ReLU, Sigmoid, and the Shapes They Can Detect *(Parity Channels, Unoriented Lines, and Antipodal Pairs)*
  - **Chapter 8:** A General Theory of What an Activation Can See *(The Activation Structure Theorem, Four Radial Regimes, One-Sided Smooth Rigidity, and Log-Periodic Counterexamples)*
  - **Chapter 9:** What Biases and Gates Change *(Affine Lifting, Gating Pullback, SwiGLU Parity Flip, and the Deep ReLU Ray Wall)*
  - **Chapter 10:** Why a Tiny Direction Can Dominate a Network *(Normalized Probe Gain, $199\times$ Outlier Dominance, Small-Bias Collapse, and RMSNorm Angular Sensitivity)*
  - **Chapter 11:** Curvature, Frequencies, and Hidden Interactions *(Radon Curvature Transfer, Hermite Spectra, and Walsh Finite Differences)*
- **Part IV — How Neural Networks Learn Hidden Information**
  - **Chapter 12:** What Neural Networks Learn First *(Spectral Learning Speed, SwiGLU Binding Leap, and Fidelity Debt)*
  - **Chapter 13:** When Learning One Pattern Prevents Learning Another *(Riccati Mode Starvation, Coverage vs. Weight Decay, Environment Agreement, and the `ShiftDepth` Shortcut Catch)*
  - **Chapter 14:** How to Know Whether a Hidden Signal Is Real *(Empirical Whitening, Dense-Signal Floors, the Four-Certificate Gate, Denominator Traps, and BF16 Precision Audits)*
- **Part V — How to Change a Neural Network Without Losing What Matters**
  - **Chapter 15:** Different Parameters, the Same Computation *(Operator-Quotient Gauges, $\mathrm{GL}_d$ Hankel Balancing, and Exact Latent Truncation)*
  - **Chapter 16:** Quantization Is a Discrete Decision Problem *(Schur Complements, 2D Kronecker-GPTQ, Compensation-Shadow Inversion, and Why Equivalent Models Quantize Differently)*
  - **Chapter 17:** The Token That Was Almost Invisible *(The $0.0004\%$ Attention-Sink Collapse, Stratified Trace-Normalized Curvature, Matched-Byte Wins, MILP Regret, and KL vs. Decision Margins)*
  - **Chapter 18:** When a Transformer Thinks Twice *(Looped Spherical Geometry, Coherent Perturbation Resonance, Equal-Storage Paired Codebooks, Finite Optimal Depth, and Channel vs. Reasoning)*
- **Part VI — Why Transformer KV Caches Can Be Much Smaller**
  - **Chapter 19:** Attention Is a Reverse Measurement System *(Exponential-Ratio Equality, Smooth Moment Collapse, Tropical Needles, and the Shift-Invariant Span $R_g$)*
  - **Chapter 20:** What a Transformer Actually Needs to Remember *(Prior-Anchored Dual-Ridge, GQA Empirical Bayes, Deletion + Value-Freeze, `V–O` Rank, and Hybrid $3:1$ Recurrent Causal Cuts)*
  - **Chapter 21:** The Limit: What No Compression Method Can Remove *(Four-Axis Error Certificates, Exact Packed Memory Accounting, Orthogonal-Needle Rank Floors, and the Natural-Context Hypothesis)*
- **Appendix:** Mathematical Toolkit, Graduate-Term Bridge Table, Notation Guard, Lab Index, Evidence Standards, and Theorem / Formalization Registry

---

# PART I — WHEN YOUR DATA CONTAINS AN ANSWER YOUR MODEL CANNOT SEE

Before we touch a single neural network or Transformer layer, we start in the place every working data scientist knows by heart: a database, a feature pipeline, and a dashboard that looks spotless — right up until the model fails in production.

---

## Chapter 1 — Where Information First Disappears
### *Fibers, Quotients, Exact Recoverability, and the First-Loss Breakpoint*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A strong classifier or regressor stalls near chance accuracy on clean data, and swapping in a deeper model changes nothing.
> - **Hidden Cause:** An upstream `GROUP BY`, drop, or bucketing step merged two distinct underlying realities with opposite labels into the exact same feature vector (a *fiber collision*).
> - **Core Law (`U.1-R` / First-Loss Breakpoint):** Exact recovery of target $T$ from measurement $M$ is possible **if and only if** $M(x) = M(x') \implies T(x) = T(x')$. Information erased at pipeline stage $i_*$ can never be restored downstream.
> - **5-Minute Check:** Group your training rows by their exact model-input vector and check whether identical feature vectors carry systematically conflicting labels.

#### Opening Failure & Intuition

Suppose two financial institutions, Bank A and Bank B, hand you their weekly customer summary table to build a fraud-detection classifier. Both banks run the exact same SQL aggregation before handing data to the data science team:

```sql
SELECT customer_id,
       COUNT(*) AS n_txns,
       SUM(amount) AS total_amount,
       SUM(CASE WHEN merchant_tier = 'high_risk' THEN 1 ELSE 0 END) AS n_high_risk
FROM transactions
GROUP BY customer_id;
```

You inspect customer `#402` in Bank A and customer `#402` in Bank B. Both records read identically:
`n_txns = 2`, `total_amount = \$1,010`, `n_high_risk = 1`.

Yet upstream in the raw transaction log, two opposite stories occurred:
- **Bank A (Fraud):** Transaction 1 was **\$1,000** at a **high-risk** merchant; Transaction 2 was **\$10** at a **safe** grocery store.
- **Bank B (Normal):** Transaction 1 was **\$10** at a **high-risk** merchant; Transaction 2 was **\$1,000** at a **safe** grocery store.

Can a billion-parameter Transformer compensate for that lost binding? **No.** A gradient-boosted tree, a 50-layer MLP, and an infinite training set trained on the summary table will ALL stall at 50% accuracy on this pair — not because the optimizer failed, and not because the label is noisy, but **because the answer was erased before the model saw a single byte.**


> *Figure 1.1 — Fiber Collisions & First-Loss Breakpoint: Bank A (Fraud) and Bank B (Normal) collapse into the exact same summary bucket `(2, $1,010, 1)` at stage `M1`, making recovery impossible downstream.* *(Interactive SVG rendered in the web edition.)*


#### Exact Mathematics Built From Basics

Write $\mathcal{A}$ for the set of **admissible underlying states** (all valid raw databases or histories), $M : \mathcal{A} \to \mathcal{Y}$ for the **measurement map** (SQL rollup, feature pipeline, or sensor), and $T : \mathcal{A} \to \mathcal{Z}$ for the **target** you want to predict.

For any observed report $y \in \mathcal{Y}$, its **fiber** is the bucket of all underlying states that look identical under $M$:
$$M^{-1}(y) := \{x \in \mathcal{A} : M(x) = y\}.$$
Write $(x, x') \in E_M$ when $M(x) = M(x')$, and $(x, x') \in E_T$ when $T(x) = T(x')$. Replacing each raw state by its bucket produces the **quotient** of $\mathcal{A}$ by $M$; every downstream model operates strictly on the quotient, never on $\mathcal{A}$.

> **Theorem 1.1 (Exact Recoverability & Robust Fiber Obstruction — `U.1-R`, `U.2-R`).**
> 1. *(Exact Recovery):* For nonempty $\mathcal{Z}$, there exists a decoder $D : \mathcal{Y} \to \mathcal{Z}$ with $D(M(x)) = T(x)$ for all $x \in \mathcal{A}$ **if and only if** every fiber is target-pure:
>    $$M(x) = M(x') \implies T(x) = T(x') \qquad (E_M \subseteq E_T).$$
>    For linear maps $M(x) = A x$ and $T(x) = B x$, this reduces to $\ker(A) \subseteq \ker(B)$.
> 2. *(Robust Fiber Obstruction):* If observations are imperfect — state $x$ may produce any reading inside an uncertainty set $\mathcal{B}(x) \subseteq \mathcal{Y}$ — and two states have overlapping uncertainty sets $\mathcal{B}(x) \cap \mathcal{B}(x') \neq \varnothing$, then **every** decoder $D$ suffers worst-case error at least
>    $$\sup_{u \in \mathcal{A},\, z \in \mathcal{B}(u)} d_{\mathcal{Z}}\bigl(D(z), T(u)\bigr) \;\ge\; \frac{1}{2}\,d_{\mathcal{Z}}\bigl(T(x), T(x')\bigr).$$

*Whiteboard proof (4 lines):* For (1), if $D \circ M = T$ then $M(x) = M(x') \Rightarrow T(x) = D(M(x)) = D(M(x')) = T(x')$; conversely, if $T$ is constant on each fiber, define $D(y)$ to be that unique common value (arbitrary outside $M(\mathcal{A})$). For (2), pick $z \in \mathcal{B}(x) \cap \mathcal{B}(x')$; by the triangle inequality, $d_{\mathcal{Z}}(T(x), T(x')) \le d_{\mathcal{Z}}(T(x), D(z)) + d_{\mathcal{Z}}(D(z), T(x'))$, so at least one term is at least half the left-hand side. $\square$

Real pipelines chain multiple steps: $\mathcal{A}_0 \xrightarrow{M_1} \mathcal{A}_1 \xrightarrow{M_2} \cdots \xrightarrow{M_L} \mathcal{A}_L$. Each step can only merge buckets, never split them back apart, so $E_{\mathrm{id}} \subseteq E_{M_1} \subseteq \cdots \subseteq E_M$.

> **Theorem 1.2 (First-Loss Breakpoint).** *If $T$ is recoverable from raw data $\mathcal{A}_0$ but not from final features $M(\mathcal{A}_0)$, there exists a **unique earliest stage** $i_* \in \{1, \dots, L\}$ where recoverability breaks, witnessed by two reachable intermediate states $U, U' \in \mathcal{A}_{i_*-1}$ satisfying $M_{i_*}(U) = M_{i_*}(U')$ while $T_{i_*-1}(U) \neq T_{i_*-1}(U')$.*

Any repair MUST inject a missing pre-loss statistic (here `SUM(CASE WHEN merchant_tier = 'high_risk' THEN amount ELSE 0 END)`) **strictly upstream of $i_*$**.

#### Worked Example & Executable Python Lab

```python
from collections import defaultdict

# Raw transactions for Bank A (fraud=1) and Bank B (fraud=0)
raw = [
    {"case": "A", "amount": 1000, "high_risk": 1, "fraud": 1},
    {"case": "A", "amount": 10,   "high_risk": 0, "fraud": 1},
    {"case": "B", "amount": 10,   "high_risk": 1, "fraud": 0},
    {"case": "B", "amount": 1000, "high_risk": 0, "fraud": 0},
]

# Stage M1: customer rollup (erases amount x high_risk binding)
by_case = defaultdict(list)
for row in raw:
    by_case[row["case"]].append(row)

buckets = defaultdict(set)
for case, rows in by_case.items():
    key = (len(rows), sum(r["amount"] for r in rows), sum(r["high_risk"] for r in rows))
    buckets[key].add(rows[0]["fraud"])

collisions = {k: sorted(v) for k, v in buckets.items() if len(v) > 1}
print("Impure feature buckets:", collisions)
assert collisions == {(2, 1010, 1): [0, 1]}
```
*Verified output:* `Impure feature buckets: {(2, 1010, 1): [0, 1]}` — exact proof that `M1` is the First-Loss Breakpoint.

#### When This Works — and Where It Breaks
- **Strengths:** Completely model-agnostic — rules out doomed downstream modeling before spending a dollar on GPU training, and pinpoints the exact ETL stage responsible.
- **Limitations & Failure Boundaries:** (1) On continuous floating-point features, exact collisions $M(x) = M(x')$ rarely occur in finite samples; near-collisions still explode error (addressed by `U.2-L` in Chapter 6). (2) Half the diameter in `U.2-R` is a universal lower bound, not always the exact minimax error in multidimensional target spaces. (3) Label noise in real datasets can mimic fiber collisions; verify collisions against upstream ground truth or deterministic business rules.

#### Practitioner Checklist & Next Bridge
- **Audit the feature vector for exact or near-exact collision witnesses before tuning models.**
- **Trace the witness upstream stage by stage to locate $i_*$, and add the binding feature *before* $i_*$.**
- *Next:* Even when every single number in a report is mathematically valid, relational `JOIN`s and marginal rollups quietly create invisible collision cycles — the subject of Chapter 2.

---

## Chapter 2 — When Tables Lie Without Containing a Single Wrong Number
### *Join Fanout, Typed `NULL`s, Transportation Cycles, and Local vs. Joint Consistency*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Revenue totals multiply inexplicably after a SQL `JOIN`, or a warehouse rollup preserves every marginal total yet cannot answer a cross-entity attribution query.
> - **Hidden Cause:** Many-to-many join fanout duplicates rows; marginalization hides alternating $+1/-1$ *transportation cycles*; `COALESCE(x, 0)` merges absent, unknown, and zero into one fiber.
> - **Core Law (Double-Centering Rank):** Given only row and column sums of an association matrix $X$, a linear query $\langle C, X\rangle$ survives marginalization **if and only if** $C$ is purely additive; otherwise exact recovery requires $r_{\min} = \operatorname{rank}(P_I C P_J)$ pre-pooling bindings.
> - **5-Minute Check:** Verify row-count invariants across every `JOIN`, check `matrix_rank(P @ C @ P, tol=1e-10)` on marginal rollups, and emit two provenance bits `(b_match, b_null)` from every `LEFT JOIN`.

#### Opening Failure & Intuition

An analyst joins two spotless SQL tables — `orders` (one row per purchase) and `support_tickets` (one row per ticket) — both keyed by `customer_id`:

```sql
SELECT o.customer_id, SUM(o.revenue) AS rev, COUNT(t.ticket_id) AS tickets
FROM orders o
LEFT JOIN support_tickets t ON o.customer_id = t.customer_id
GROUP BY o.customer_id;
```

Customer `#107` placed **3 orders** of \$100 each (true revenue: **\$300**) and filed **4 support tickets**. Because SQL computes the Cartesian product within each `customer_id`, the query reports customer `#107`'s revenue as **\$1,200** — four times reality, without a single corrupted cell in either source table! Worse, for customer `#108` (zero tickets), `LEFT JOIN` fills `ticket_status` with `NULL`, merging them into the exact same fiber as customer `#109` (who filed a ticket whose status happened to be `NULL`).

#### Exact Mathematics Built From Basics

Represent the links between entities $i \in I$ (with attributes $a_i$) and $j \in J$ (with attributes $b_j$) by a nonnegative integer association matrix $X = (x_{ij})$. Suppose your warehouse stores only the **marginals**: row sums $X\mathbf{1}$ and column sums $X^\top\mathbf{1}$.

Compare two $2 \times 2$ association tables:
$$X_1 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}, \qquad X_2 = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad Z := X_1 - X_2 = \begin{pmatrix} +1 & -1 \\ -1 & +1 \end{pmatrix}.$$
Both tables have identical row sums $(1,1)^\top$ and identical column sums $(1,1)^\top$ ($Z\mathbf{1} = 0$, $Z^\top\mathbf{1} = 0$). Adding or subtracting a **transportation cycle** $Z$ leaves every marginal untouched, yet shifts the interaction query $a^\top X b$ by $a^\top Z b = (a_1 - a_2)(b_1 - b_2)$. With $a = b = (100, 1)^\top$, $a^\top X_1 b = 10{,}001$ while $a^\top X_2 b = 200$ — a **$50\times$ swing** invisible to every marginal summary.

> **Theorem 2.1 (Transportation-Cycle Attribution & Minimal Binding Rank).** *Given only row and column sums $M(X) = (X\mathbf{1}, X^\top\mathbf{1})$, a linear query $\langle C, X\rangle = \sum_{i,j} C_{ij} x_{ij}$ survives marginalization iff $\langle C, Z\rangle = 0$ for every feasible alternating cycle $Z$. When all $2\times 2$ switches are feasible, $\langle C, X\rangle$ survives **iff** $C_{ij} = \alpha_i + \beta_j$ is purely additive. Over continuous zero-margin variations, recovering a non-additive target $C$ requires exactly*
> $$r_{\min} = \operatorname{rank}(P_I C P_J)$$
> *pre-aggregation bilinear bindings, where $P_I = I - \frac{1}{|I|}\mathbf{1}\mathbf{1}^\top$ centers rows and $P_J$ centers columns.*

*(Foreshadowing: This exact double-centering operator $P_I D P_J$ reappears in Part VI when testing whether static key biases can represent cross-loop Transformer attention!)*

Two schema controls also reshape fibers dramatically:
1. **Functional Dependencies (FDs) shrink fibers:** If the schema guarantees $X \to Y$ (constant $Y$ within each $X$ group), knowing $(n_x = 2, \sum y = 2)$ forces every row to equal $1$, collapsing the fiber $\{(0,2),(1,1),(2,0)\}$ to a unique point.
2. **Typed Missingness separates three states:** `COALESCE(x, 0)` merges $\{0, \bot\}$. In a `LEFT JOIN`, preserving `absent child` vs. `present child with NULL value` vs. `present child with value 0` requires two indicator bits $(b_{\mathrm{match}}, b_{\mathrm{null}})$.

> **Sidebar — Local Consistency vs. Joint Consistency:** Transportation cycles are a universal mathematical pattern, not just a SQL quirk. In statistical tables, graph reconstruction, and finite-field coding problems (such as cubic configurations over $\mathbb{F}_{97}$), a collection of local marginal summaries can satisfy every pairwise and short-cycle consistency check while still hiding multiple globally inconsistent tables — a theme we revisit from the measurement-reliability angle in Chapter 5.

#### Worked Example & Executable Python Lab

```python
import numpy as np

a = np.array([100.0, 1.0, 20.0])
b = np.array([100.0, 1.0, 5.0])
C_prod = np.outer(a, b)          # Pure interaction: a_i * b_j
C_add  = a[:, None] + b[None, :] # Purely additive:  a_i + b_j

P = np.eye(3) - np.ones((3, 3)) / 3.0
# Practitioner trap: always pass an explicit absolute tol to matrix_rank on near-zero matrices!
r_add  = np.linalg.matrix_rank(P @ C_add @ P, tol=1e-10)
r_prod = np.linalg.matrix_rank(P @ C_prod @ P, tol=1e-10)
print(f"Additive query: norm={np.linalg.norm(P @ C_add @ P):.2e} | rank={r_add}")
print(f"Product query:  norm={np.linalg.norm(P @ C_prod @ P):.2e} | rank={r_prod}")
assert r_add == 0 and r_prod == 1
```
*Verified output:* `Additive query: norm=2.54e-14 | rank=0` (recoverable from marginals); `Product query: norm=5.89e+03 | rank=1` (requires 1 pre-pooling binding).

#### When This Works — and Where It Breaks
- **Strengths:** Gives an exact linear-algebraic test (`rank(P_I C P_J)`) for whether a warehouse star-schema summary preserves a downstream attribution metric.
- **Limitations & Failure Boundaries:** (1) Nonnegativity and sparsity constraints ($x_{ij} \ge 0$ with structural zeros) can block some $2\times 2$ cycles, shrinking the true fiber below the continuous rank bound (just as FDs do). (2) Always pass an explicit `tol` to `np.linalg.matrix_rank`: without it, floating-point roundoff of `1e-14` on an exact zero matrix can spuriously report full rank!

#### Practitioner Checklist & Next Bridge
- **Pre-aggregate each side to the join grain before joining two one-to-many tables**, and assert row-count conservation in tests.
- **Compute `rank(P_I C P_J)` on any rolled-up bridge table** and pre-materialize non-additive cross-terms before `GROUP BY`.
- **Emit explicit `(b_match, b_null)` flags from every `LEFT JOIN`** instead of silently coalescing missingness to zero.
- *Next:* What happens when you summarize *events over time* — and why can keeping *more* information actually make a deployed model worse? Chapter 3 resolves the paradox.

---

## Chapter 3 — Why Timing Is Information
### *Temporal Binding, Post-Pooling Impossibility, and the Two-Fiber Shift Paradox*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** (a) Deep models trained on user averages miss obvious sequence patterns like deposit-before-withdrawal; OR (b) adding richer positional features improves clean validation yet collapses under tiny real-world shifts.
> - **Hidden Cause:** Mean pooling is statistically independent of centered sequence structure (destroying order forever), while unrestrained features leak *nuisance* transformations into the model.
> - **Core Law (Two-Fiber Sandwich):** A representation $M$ must simultaneously merge nuisances and separate targets: $E_N \subseteq E_M \subseteq E_T$.
> - **5-Minute Check:** Compute pre-pooling antisymmetric bindings $R_{\mathrm{ord}}$ for order-sensitive events, AND run a synthetic nuisance-perturbation test (e.g., prefix insertion, 1-pixel shift, row shuffle) before shipping.

#### Opening Failure & Intuition

Compare two bank accounts over one week:
- **Account 1:** Deposits **\$5,000** on Monday, withdraws **\$4,500** on Tuesday (routine cash flow).
- **Account 2:** Withdraws **\$4,500** on Monday (overdraft!), deposits **\$5,000** on Tuesday to cover it.

Any feature store that averages or sums transactions into a "bag of events" maps both accounts to the **exact same vector**.

Now look at the opposite failure from real text and vision benchmarks (`TREC`, `Banking77`, `MNIST`):
- On **TREC** question classification (`N = 500`), a representation recovering full word-position information slightly edged bag-of-words on clean test data (`424` vs. `421`, $p = 0.76$). Then we prepended the single polite word **`"please"`** to every test question. Bag-of-words barely moved (`421 → 419`). The richer position-preserving model **collapsed from `424 → 222`**!
- On **Banking77** (`N = 3,080`), full position recovery (`2,150`) lost by **`-4.74 pp`** to simple bag-of-words (`2,296`, $p = 1.85 \times 10^{-14}$).
- On **MNIST**, shifting test digits by **1 pixel** completely erased the clean accuracy gain (`926` base vs. `925` full out of `1,000`).

Chapter 1 warned that *losing* information breaks models. Chapter 3 proves that *keeping the wrong information* breaks models just as badly.


> *Figure 3.1 — The Two-Fiber Inclusion Sandwich (`E_N <= E_M <= E_T`): eliminating blindness without opening nuisance leakage (`TREC 'please' shift: 424 -> 222 vs. bag 421 -> 419`).* *(Interactive SVG rendered in the web edition.)*


#### Exact Mathematics Built From Basics

First, how do we capture sequence order cheaply without storing raw timestamps or leaking disk row order? For timestamp-sorted events $(a_1, b_1), \dots, (a_n, b_n)$ (say deposits and withdrawals), define the **antisymmetric temporal binding**:
$$R_{\mathrm{ord}} := \sum_{1 \le i < j \le n} (a_i b_j - b_i a_j) = \sum_{j=1}^n \left[\left(\sum_{i < j} a_i\right) b_j - \left(\sum_{i < j} b_i\right) a_j\right].$$
It computes in $O(n)$ via running prefix sums, is **invariant** to physical row storage order on disk (nuisance), and **flips sign** under time reversal ($+\$22.5\text{M}$ for Account 1 vs. $-\$22.5\text{M}$ for Account 2).

Can a neural network trained *after* mean-pooling $\bar z = \frac{1}{L}\sum_{i=1}^L z_i$ ever recover within-entity lags or covariances?

> **Theorem 3.1 (Relational Post-Pooling Impossibility).** *Let an entity have $L$ i.i.d. Gaussian events $z_1, \dots, z_L \sim \mathcal{N}(0, I_d)$ stacked as $Z \in \mathbb{R}^{L \times d}$, and let $Y = g(H_L Z) + \varepsilon$ depend only on the centered event matrix $H_L Z$ (where $H_L = I_L - \frac{1}{L}\mathbf{1}\mathbf{1}^\top$). Because the sample mean $\bar z$ of Gaussian vectors is statistically independent of $H_L Z$, $\mathbb{E}[Y \mid L, \bar z] = \mathbb{E}[Y]$ identically. Therefore **every** post-pooling predictor $f(L, \bar z)$ suffers MSE*
> $$\mathbb{E}\bigl[(Y - f(L, \bar z))^2\bigr] \;\ge\; \operatorname{Var}(Y).$$

In our preregistered benchmark `REL-NEURAL-05` (theoretical variance floor `2.01`), a post-pooling SiLU MLP stuck at **`MSE = 2.0425`** (zero signal recovered), while a low-rank pre-pooling bilinear/lag binding reached **`MSE = 0.00019`** and generalized across unseen sequence lengths.

Now resolve the `"please"` shift paradox. Every modeling problem has **two** equivalence relations: the **target equivalence** $E_T$ (same answer) and the **nuisance equivalence** $E_N$ (irrelevant transformations like prepending `"please"`, shifting by 1 pixel, or shuffling disk order). Compare your representation $M$ against both:
- **Blindness:** $\mathcal{B}(M, T) := E_M \setminus E_T$ (signal you lost).
- **Nuisance leakage:** $\mathcal{L}(M, \mathcal{N}) := E_N \setminus E_M$ (irrelevant detail you kept).

> **Theorem 3.2 (The Two-Fiber Inclusion Sandwich).** *An ideal representation — zero blindness and zero nuisance leakage — sits inside*
> $$E_N \;\subseteq\; E_M \;\subseteq\; E_T.$$
> *Under a distribution shift $Q$, augmenting predictor $h_0$ with extra feature term $g$ strictly **worsens** deployed squared risk whenever $2\mathbb{E}_Q[r_0 g] < \mathbb{E}_Q[g^2]$ (where $r_0 = Y - h_0$).*

On TREC, prepending `"please"` shifted every token index $i \mapsto i + 1$. Bag-of-words obeyed $E_N \subseteq E_M$ (`421 → 419`); full position recovery violated $E_N \subseteq E_M$, so its extra positional variance overwhelmed its tiny clean gain (`424 → 222`).

#### When This Works — and Where It Breaks
- **Strengths:** Turns vague advice about "overfitting" or "domain shift" into an auditable two-sided specification ($E_N \subseteq E_M \subseteq E_T$).
- **Limitations & Failure Boundaries:** (1) Theorem 3.1 relies on Gaussian independence between mean and centered residuals; for bounded or skewed non-Gaussian distributions (e.g., binary counts), the sample mean can leak weak side information about variance — though it still destroys exact order. (2) Real nuisances (like `"please"` prefixes or image crops) form non-invertible *semigroups* rather than clean equivalence classes; invariance then becomes a shortest-path metric tolerance rather than exact equality.

#### Practitioner Checklist & Next Bridge
- **Write down your nuisance list $\mathcal{N}$ before engineering features** and test invariance explicitly (`"please"` test, shift test, permutation test).
- **Bind temporal order and within-entity interactions *before* pooling** (`R_ord`, lag covariances, or pre-pooling attention — which Transformer attention in Part VI will revisit at scale!).
- *Next:* Part I treated information as yes-or-no (present or erased). Part II asks the hard operational question: when information *does* survive, can you actually recover it reliably in the presence of hidden interactions, corrupted sensors, and measurement noise?

---

# PART II — ENOUGH INFORMATION IS NOT THE SAME AS RELIABLE INFORMATION

In Part I, we asked a binary yes-or-no question: *does the target survive our representation, or did two opposite answers land in the same fiber?* In real engineering, yes-or-no is only half the battle. A feature table can have zero collisions — 100% mathematically invertible — and still fail catastrophically the moment interactions hide from marginal screens, a single sensor gets corrupted, or ordinary measurement noise enters the room.

---

## Chapter 4 — Bits, Surprise, and Invisible Interactions
### *Hartley vs. Shannon Private Bits, XOR, and the Walsh Feature Table*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Every single column — and every linear regression — shows zero correlation ($R^2 = 0.000$, AUC `0.500`) with your target, even though the columns jointly determine the answer with 100% certainty.
> - **Hidden Cause:** The signal lives purely in higher-order parity interactions (like XOR $Y = X_1 X_2$), which are strictly orthogonal to all linear coordinates; meanwhile naive worst-case ambiguity counts fail to add cleanly across overlapping data sources.
> - **Core Law:** Shannon private information $c_H(T) = H_{\mathrm{Sh}}(X \mid B, M_{-T})$ is exact supermodular (unlike worst-case Hartley max-fiber), and every function on $\{-1, +1\}^d$ decomposes orthogonally into **even** vs. **odd** Walsh products $\chi_S(X) = \prod_{i \in S} X_i$.
> - **5-Minute Check:** Never drop features solely on univariate correlation; check pairwise products and conditional entropy $H_{\mathrm{Sh}}(Y \mid X_1, X_2)$ before declaring a table signal-free.

#### Opening Failure & Intuition

A researcher hands you two independent binary markers $X_1, X_2 \in \{-1, +1\}$ (50/50 each) and a clinical outcome $Y = X_1 X_2$ (gene-gene epistasis / XOR). Your standard EDA script prints:
- `corr(X_1, Y) = 0.000`, `corr(X_2, Y) = 0.000`
- Univariate logistic regression on $X_1$: AUC `0.500`; on $X_2$: AUC `0.500`
- Multiple linear regression on $(X_1, X_2)$: $R^2 = 0.000$!

Every individual column and every linear combination has **exact zero correlation** with $Y$, yet $(X_1, X_2)$ determine $Y$ with zero error. How do we measure the "private" information held by overlapping sensor groups — and how do we list every invisible interaction systematically?

#### Exact Mathematics Built From Basics

##### 1. Counting Ambiguity vs. Expected Surprise: Why Shannon Beats Hartley
Suppose a discrete state $X$ is observed through sensors $M_1, \dots, M_k$. If you lose subset $T \subseteq \{1, \dots, k\}$ and retain $M_{-T}$, there are two ways to price the **private information** visible only to $T$:
1. **Worst-case max-fiber (Hartley):** $c_{\mathrm{disc}}(T) := \log_2 \max_y |\{x : M_{-T}(x) = y\}|$.
2. **Expected surprise (Shannon conditional entropy):** $c_H(T) := H_{\mathrm{Sh}}(X \mid M_{-T}) = -\sum_{x, y} P(x, y)\log_2 P(x \mid y)$.

You might assume both satisfy **supermodularity** ($c(A \cup B) + c(A \cap B) \ge c(A) + c(B)$ — losing two sensor groups together costs at least the sum of losing each alone minus their overlap). **Counterexample on 3 rows:** Take $\mathcal{A} = \{(0,0), (1,0), (0,1)\}$ with $M_1 = x_1$, $M_2 = x_2$:
- Lose $M_1$ alone: knowing $x_2 = 0$ leaves $\{(0,0), (1,0)\}$ $\implies c_{\mathrm{disc}}(\{1\}) = \log_2 2 = 1$.
- Lose $M_2$ alone: knowing $x_1 = 0$ leaves $\{(0,0), (0,1)\}$ $\implies c_{\mathrm{disc}}(\{2\}) = \log_2 2 = 1$.
- Lose BOTH $\{1, 2\}$: the whole universe has 3 states $\implies c_{\mathrm{disc}}(\{1, 2\}) = \log_2 3 \approx 1.585 < 1 + 1 = 2$!

In our `SCHEMA-CYCLE-01` audit, Hartley max-fiber violated supermodularity on **200/200** random 4-source schemas, whereas **Shannon private information $c_H(T) = H_{\mathrm{Sh}}(X \mid B, M_{-T})$ is ALWAYS supermodular** (`0/200` violations, by strong subadditivity of conditional entropy).

##### 2. Pure Interactions: The Walsh Feature Table
Write out all $4$ rows of $(X_1, X_2) \in \{-1, +1\}^2$ alongside the constant column $1$ and product column $X_1 X_2$:

| Row | $1$ (deg 0) | $X_1$ (deg 1) | $X_2$ (deg 1) | $X_1 X_2$ (deg 2) |
|---:|---:|---:|---:|---:|
| 1 | $+1$ | $-1$ | $-1$ | $+1$ |
| 2 | $+1$ | $-1$ | $+1$ | $-1$ |
| 3 | $+1$ | $+1$ | $-1$ | $-1$ |
| 4 | $+1$ | $+1$ | $+1$ | $+1$ |

Every distinct pair of columns has **exact dot product zero**! In $d$ dimensions, the $2^d$ subset products $\chi_S(X) := \prod_{i \in S} X_i$ form an orthonormal basis of all functions on $\{-1, +1\}^d$, expanding any target uniquely as $g(X) = \sum_S \hat g(S)\chi_S(X)$ with $\hat g(S) = \mathbb{E}[g(X)\chi_S(X)]$.

Notice one geometric property that unlocks Part III: under global sign flip $X \mapsto -X$,
$$\chi_S(-X) = (-1)^{|S|} \chi_S(X).$$
- **Even-degree interactions** ($|S| = 0, 2, 4, \dots$, like $X_1 X_2$) stay **unchanged** (**even** functions).
- **Odd-degree interactions** ($|S| = 1, 3, 5, \dots$, like $X_1 X_2 X_3$) **flip sign** (**odd** functions).

In Part III, we will prove that every unbiased neural activation whose nonlinear part is purely even (ReLU, SiLU, GELU) has **exact zero** correlation with $X_1 X_2 X_3$ — forever.

#### When This Works — and Where It Breaks
- **Strengths:** Gives an exact orthogonal coordinate system for binary interactions and a supermodular bit-accounting law ($H_{\mathrm{Sh}}$) for overlapping data sources.
- **Limitations & Failure Boundaries:** (1) On correlated (non-independent) binary features, the raw Walsh products $\chi_S(X)$ are no longer mutually orthogonal without orthogonalization. (2) Exhaustive Walsh enumeration scales as $2^d$, so in high dimension we rely on structured probe banks and neural feature learning (Parts III–IV).

#### Practitioner Checklist & Next Bridge
- **Use Shannon conditional entropy $c_H(T)$ to budget overlapping data sources**; reserve max-fiber strictly for zero-error worst-case bounds.
- **Never eliminate features solely on univariate correlation or linear $R^2$.**
- *Next:* Suppose your features *do* contain the answer — what happens if one or two sensors lie, or if individual sensors agree on different rows? Chapter 5 builds fault-tolerant measurement systems from scratch.

---

## Chapter 5 — Can You Trust Your Measurements?
### *Shadows, Fault-Tolerant Probe Banks, Joint Agreement, and Factorial-Free Derivatives*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A measurement bank with just enough sensors to identify every state silently outputs the wrong answer when a single sensor glitches — OR two models each look "90% consistent" individually yet disagree jointly.
> - **Hidden Cause:** Minimal measurements have Hamming distance $d_G = 1$ (overlapping error balls), and individual agreement does not guarantee *common-coordinate* agreement.
> - **Core Law (`CODE.U1` & `CODE.U2-A`):** Exact recovery under $s$ known erasures and $t$ arbitrary corruptions is possible **if and only if** target-distinct codewords satisfy $d_G \ge 2t + s + 1$; individual agreements $S_1, \dots, S_m$ guarantee only $|\bigcap_i S_i| \ge n - \sum_i (n - |S_i|)$.
> - **5-Minute Check:** Compute the minimum distance between target-distinct measurement signatures (need $\ge 3$ for 1 error, $\ge 5$ for 2 errors), and always measure **joint** agreement rather than marginal pass rates.

#### Opening Failure & Intuition

Walk through **four simple pictures** — no advanced algebra required:

1. **Picture 1 — A measurement is a shadow:** Two different states $x = (1, 0)$ and $y = (0, 1)$ produce the exact same sum $(1, 1)^\top x = (1, 1)^\top y = 1$. A single scalar projection collapses them into one fiber (Chapter 1 again, now seen as *measurement design*).
2. **Picture 2 — A second independent measurement separates them:** Add $(1, -1)^\top x$. The matrix $\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ has full rank over $\mathbb{R}$, so noiseless recovery is exact.
3. **Picture 3 — Exact recovery is NOT fault tolerance:** With exactly two measurements for two unknowns, a *single corrupted reading* makes the linear inverse silently return a completely wrong state! To detect or correct faults, you must add **deliberately structured redundancy** so that valid measurement vectors sit far apart in Hamming distance.
4. **Picture 4 — Individual agreement is NOT joint agreement:** Suppose Sensor A matches your reference model on positions $\{1, \dots, 9\}$ (90% agreement) and Sensor B matches on positions $\{2, \dots, 10\}$ (90% agreement). Do they agree *together* on 90% of records? **No** — their joint agreement is only $\{2, \dots, 9\}$ (80%)! With 10 sensors each failing on a different 10% slice, every individual sensor passes a 90% audit while **0% of records are jointly valid!**


> *Figure 5.1 — Discrete vs. Continuous Reliability: Hamming corruption balls (`d_T >= 2t + s + 1`, `[18,13,3]_2`) alongside SVD ellipse stretching (`R_eps* = eps * ||B A^+||_2`) and the `30 -> 35 -> 40` surplus cliff.* *(Interactive SVG rendered in the web edition.)*


#### Exact Mathematics Built From Basics

##### 1. Exact Fault-Tolerant Probe Classification (`CODE.U1`)
Let $F : \mathcal{A} \to \Sigma^n$ be a bank of $n$ measurements over a finite alphabet $\Sigma$, and let $T : \mathcal{A} \to \mathcal{Z}$ be the target you need to recover. Define the **target-relevant minimum Hamming distance**:
$$d_T := \min_{T(x) \neq T(x')} d_H\bigl(F(x), F(x')\bigr),$$
the fewest coordinates on which two target-distinct states can differ.

> **Theorem 5.1 (Exact Fault-Tolerant Probe Classification — `CODE.U1`).**
> *Exact recovery of $T(x)$ under arbitrary corruption of at most $t$ unknown measurements is possible **if and only if** $d_T \ge 2t + 1$. More generally, exact recovery under $s$ known erasures (missing sensors) and $t$ unknown corruptions is possible **if and only if***
> $$d_T \;\ge\; 2t + s + 1.$$

*Whiteboard proof (5 lines):* This is Theorem 1.1 (`U.2-R`) in Hamming geometry! If $d_T \ge 2t + 1$, no observation can lie within radius $t$ of two target-distinct signatures by the triangle inequality, so the corruption balls $\mathcal{B}_t(x)$ are disjoint. Conversely, if $d_H(F(x), F(x')) \le 2t$, split their differing coordinates into two sets of size $\le t$ and build a hybrid vector matching $F(x)$ on one half and $F(x')$ on the other — it sits inside $\mathcal{B}_t(x) \cap \mathcal{B}_t(x')$, breaking unique recovery. Deleting $s$ known erased positions reduces distance by at most $s$, giving $d_T - s \ge 2t + 1$. $\square$

Look at how sharply this prices redundancy in binary probe banks (`Signs.lean` and `Recovery.lean` in our formal archive):
- **1-error recovery ($t = 1$):** Requires $d_T \ge 3$. Adding just **5 coded parity checks** to 13 sign measurements produces an $[18, 13, 3]_2$ probe bank (using 18 distinct nonzero 5-bit column signatures) that corrects **every** single-probe corruption uniquely!
- **2-error recovery ($t = 2$):** An $[18, 13, 3]_2$ code CANNOT survive 2 arbitrary errors; you strictly need $d_T \ge 5$ (for example, duplicating and consistency-checking the bank gives $n = 36, d_{\min} = 6$, verifying all $1 + 36 + \binom{36}{2} = 667$ zero-, one-, and two-error patterns with zero failures!).

##### 2. Joint Agreement and What a "Proximity Gap" Actually Means (`CODE.U2-A`)
For $m$ measurement subsets $S_1, \dots, S_m \subseteq \{1, \dots, n\}$, taking complements and applying the union bound gives the exact elementary joint-agreement floor:
$$\left|\bigcap_{i=1}^m S_i\right| \;\ge\; n - \sum_{i=1}^m (n - |S_i|).$$
Now suppose instead of checking all $m$ long sensor tables individually, you test a **single random linear combination** $u_0 + \gamma u_1$ against a structured model class (like low-degree polynomials — a Reed–Solomon code). When can a single random shadow be trusted? Precisely when a **proximity-gap guarantee** holds: a theorem separating observations that share a *common structured explanation* from observations whose probability of accidentally passing the randomized test is bounded by a tiny exceptional probability. Notice the four essential words: **common, structured, specified, bounded.** Checking average marginal distance alone never buys you a proximity gap.

##### 3. When Ordinary Calculus Goes Blind: Factorial-Free Hasse Derivatives (`CODE.U3-A`)
Here is a gem showing that **a measurement can fail because it is the wrong measurement, not because the information is absent.** For any polynomial $f(X) = \sum_{i=0}^n a_i X^i$, expand $f(X + T)$ in powers of a shift $T$ using the binomial theorem:
$$f(X + T) = \sum_{j=0}^n D^{[j]}f(X)\, T^j, \qquad D^{[j]}f(X) = \sum_{i=j}^n \binom{i}{j} a_i X^{i-j}.$$
Over the real numbers, $D^{[j]}f = f^{(j)} / j!$ is just the ordinary Taylor coefficient. **Now work in modulo-2 arithmetic** (binary circuits, error-correcting codes over $\mathbb{F}_2$) and take $f(X) = X^2$:
- Ordinary calculus derivative: $f'(X) = 2X \equiv \mathbf{0} \pmod{2}$! Every higher ordinary derivative vanishes too!
- Factorial-free (Hasse) expansion: $(X + T)^2 = X^2 + 2XT + T^2 \equiv X^2 + T^2 \pmod{2}$, so
  $$D^{[1]}f(X) = 0, \qquad D^{[2]}f(X) = \mathbf{1}!!$$
Ordinary differentiation threw the quadratic signal away by multiplying by $2 \equiv 0$; the factorial-free coefficient $D^{[2]}f$ preserved it cleanly without ever dividing by $j!$.

<details>
<summary><strong>Optional Research Connection — Proximity Gaps, Hasse Jets & Honest Seams</strong></summary>

In cryptographic proof systems (such as interleaved Reed–Solomon proximity gaps over prime and binary fields), verifying soundness from a single random linear probe relies on lifting evaluations into higher-order characteristic-free Hasse jets (avoiding division by $j!$, which breaks in characteristic 2) and quotienting out resolved evaluation marks.

**Honest Seam:** Do **not** conflate continuous neural approximation, fault-tolerant coding, and randomized proximity gaps!
- Continuous recovery uses Euclidean/KL norms and singular values ($\|BA^\dagger\|_2$);
- Fault-tolerant coding uses Hamming distance ($d_T \ge 2t + s + 1$) for exact adversarial decoding;
- Randomized proximity gaps give *probabilistic* soundness over structured finite-field families under explicit hypotheses.
Singular values are not Hamming distances, a Hasse derivative is not a neural-network Hessian, and an elementary distance theorem does not certify a specialized cryptographic security claim. See the full Honest Seams Table in the Appendix and `/theorems.html`.
</details>

#### Worked Example & Executable Python Lab

```python
import numpy as np

# 1. Shadow collision vs. 2-probe separation
x, y = np.array([1, 0]), np.array([0, 1])
P = np.array([[1, 1], [1, -1]])
assert P[0] @ x == P[0] @ y and np.linalg.norm(P @ (x - y)) > 0

# 2. Fault-tolerant binary probe banks: [18,13,3]_2 (1-error) & doubled [36,13,6]_2 (2-error)
P_check = (np.arange(1, 19)[:, None] >> np.arange(5)) & 1  # 18 distinct nonzero 5-bit syndromes
I18 = np.eye(18, dtype=int)
P_check2 = np.block([[P_check, I18], [0 * P_check, I18]])

for A, t in [(P_check, 1), (P_check2, 2)]:
    n = len(A)
    E = np.eye(n + 1, n, dtype=int)  # 0-error + all 1-error patterns
    if t == 2:
        i, j = np.triu_indices(n, 1)
        E = np.vstack([E, E[i] ^ E[j]])  # add all C(n,2) 2-error patterns
    table = {s.tobytes(): e for s, e in zip(E @ A % 2, E)}
    assert len(table) == len(E)  # every syndrome uniquely identifies the error!
    word = np.tile([1, 1, 1] + 15 * [0], n // 18)
    corrupted = word ^ E
    recovered = corrupted ^ np.stack([table[s.tobytes()] for s in corrupted @ A % 2])
    assert np.all(recovered == word)
    print(f"n={n:2d} probes | corrects t={t} errors | exhaustively verified {len(E)} patterns")
```
*Verified output:*
`n=18 probes | corrects t=1 errors | exhaustively verified 19 patterns`
`n=36 probes | corrects t=2 errors | exhaustively verified 667 patterns`

#### When This Works — and Where It Breaks
- **Strengths:** Gives exact, zero-guesswork sensor-redundancy budgets (`2t + s + 1`) and eliminates the silent trap of mistaking marginal agreement for joint consistency.
- **Limitations & Failure Boundaries:** (1) Hard Hamming error correction requires discrete alphabets and structured linear/coded probes; real-valued continuous sensors under Gaussian noise obey singular-value conditioning instead (Chapter 6). (2) The doubled `[36, 13, 6]_2` bank above is intentionally simple for clarity rather than storage-optimal. (3) If more than $t$ sensors fail simultaneously ($> \lfloor (d_T - 1)/2 \rfloor$), nearest-codeword decoding can actively *mis-correct* to the wrong state!

#### Practitioner Checklist & Next Bridge
- **Distinguish recovery ($d_T \ge 1$) from fault tolerance ($d_T \ge 2t + s + 1$).** Budget parity/check measurements explicitly whenever upstream feeds can corrupt.
- **Audit joint intersection $|\bigcap_i S_i|$, never just per-sensor pass rates.**
- *Next:* Now move from discrete bit corruptions to **continuous real-valued noise**: why can an invertible matrix with zero collisions still blow up error by a factor of $15{,}000\times$?

---

## Chapter 6 — Why Some Recoverable Answers Are Practically Unrecoverable
### *Linear Minimax Recovery $\|BA^\dagger\|_2$, SVD Ellipses, Saturated-Core Stable Dilworth, and the $30 \to 35 \to 40$ Cliff*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Your design matrix passes `np.linalg.matrix_rank` with full rank, yet parameter estimates and test predictions swing wildly across minor data perturbations.
> - **Hidden Cause:** Sitting at zero surplus ($n = m$) on *any* target-relevant local cut drives the smallest singular value near zero; for Gaussian probes, squared noise amplification follows $1/\chi^2_{r+1}$, whose expectation is **infinite** at $r = 0$ and $r = 1$.
> - **Core Law (`U.2-L` & Gaussian Surplus Law):** Under bounded noise $\|\eta\|_2 \le \varepsilon$, optimal worst-case target recovery error is **exactly** $\varepsilon\|BA^\dagger\|_2$ (when $\ker A \subseteq \ker B$). Achieving finite expected MSE requires surplus $r \ge 2$ on **every** active private bottleneck.
> - **5-Minute Check:** Compute the target-specific condition number $\kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$ (not just rank!) and budget at least $+2$ extra measurements per private bottleneck.

#### Opening Failure & Intuition

Suppose you estimate two unknowns $x = (x_1, x_2)^\top$ from two noisy measurements $y = A_\epsilon x + \eta$ using
$$A_\epsilon = \begin{pmatrix} 1 & 1 \\ 1 & 1 + \epsilon \end{pmatrix}, \qquad \epsilon = 0.001.$$
Is $A_\epsilon$ invertible? **Yes!** Its determinant is $0.001 \neq 0$, its rank is $2$, and Chapter 1's Fiber-Kernel Criterion says $x$ is 100% recoverable. Now actually invert it:
$$A_\epsilon^{-1} = \begin{pmatrix} 1001 & -1000 \\ -1000 & 1000 \end{pmatrix}.$$
A harmless noise $\sigma = 0.01$ blows up into standard deviation `14.14` — a **$2{,}000{,}000\times$ explosion in MSE!**

#### Exact Mathematics Built From Basics

##### 1. The Continuous Analogue of Coding Distance (`U.2-L`)
Let $A : \mathbb{R}^n \to \mathbb{R}^m$ be a linear observation map and $B : \mathbb{R}^n \to \mathbb{R}^p$ be the linear target we want to recover from $z = Ax + \eta$ with $\|\eta\|_2 \le \varepsilon$ (unrestricted $x$).

> **Theorem 6.1 (Linear Target-Recovery Minimax Theorem — `U.2-L`).**
> *The smallest worst-case target recovery error achievable by ANY decoder $D$ (linear or nonlinear!) is exactly*
> $$R_\varepsilon^\star := \inf_D \sup_{x \in \mathbb{R}^n,\, \|\eta\|_2 \le \varepsilon} \|D(Ax + \eta) - Bx\|_2 = \begin{cases} \varepsilon\|B A^\dagger\|_2, & \ker(A) \subseteq \ker(B),\\ +\infty, & \text{otherwise,} \end{cases}$$
> *where $A^\dagger$ is the Moore–Penrose pseudoinverse.*

*Whiteboard proof (5 lines):* If $\ker A \not\subseteq \ker B$, pick $v$ with $Av = 0, Bv \neq 0$; states $\pm t v$ give identical noiseless observations yet targets separated by $2t\|Bv\| \to \infty$. Otherwise $BA^\dagger A = B$, so linear decoder $D(z) = BA^\dagger z$ achieves error $\le \varepsilon\|BA^\dagger\|_2$. Conversely, choose unit $u$ attaining $\|BA^\dagger\|_2$ and set $x_\pm = \pm\varepsilon A^\dagger u$, $\eta_\pm = \mp\varepsilon AA^\dagger u$ (admissible since $AA^\dagger$ is an orthogonal projection): both yield observation $z = 0$ with targets separated by $2\varepsilon\|BA^\dagger u\|$, so Theorem 1.1 (`U.2-R`) forces error $\ge \varepsilon\|BA^\dagger\|_2$. $\square$

Pause and admire `U.2-L` — it is the continuous counterpart of Chapter 5's Hamming distance `CODE.U1` and will echo through every remaining part of this book:
- **$\ker A \subseteq \ker B$** tells you whether information is **present**.
- **$\|B A^\dagger\|_2$** tells you how **reliably** it can be recovered (for a single unit target $\ell$, $\|B A^\dagger\|_2 = \kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$, bounded above by $1 / s_{\min}(A)$ from the SVD $A = U\Sigma V^\top$).

##### 2. The $\chi^2$ Surplus Law & the `30 → 35 → 40` Phase Transition
When $A$ is an $n \times m$ Gaussian matrix with **surplus** $r := n - m \ge 0$, every unit target $\ell \in \mathbb{R}^m$ satisfies the exact inverse-chi-squared law:
$$\kappa(A, \ell)^2 \;\overset{d}{=}\; \frac{1}{\chi^2_{r + 1}}.$$
- **At $r = 0$ (exact square matrix):** $\mathbb{E}[\kappa] = \infty$ (Cauchy-like blowup!).
- **At $r = 1$:** finite mean $\mathbb{E}[\kappa]$, still **infinite expected MSE** $\mathbb{E}[\kappa^2] = \infty$!
- **At $r = 2$:** **first finite expected MSE** $\mathbb{E}[\kappa^2] = 1/(r - 1) = 1$!

In a multi-source system with $k$ measurement families spanning subspaces $W_1, \dots, W_k \subseteq \mathbb{R}^m$ (row counts $b_1, \dots, b_k$) under $s$ adversarial row erasures, any subset $T$ has **private dimensions** $c(T) = \dim W(T^c)^\perp$ completely invisible to all other families. Piling a million rows onto Family A cannot save Family B's private cut! Ensuring finite $p$-th worst-deletion moment across all targets costs the **Stable Dilworth Truncation** budget:
$$N_s^{(p)} = \max_{\text{partitions }\pi} \sum_{T \in \pi}\bigl(c(T) + s + \lfloor p \rfloor\bigr).$$
On our audited 5-family probe bank (`even30.json`, $m = 26, s = 4, c(\{j\}) = 2$):
- **`30` rows (`r_min = 0`):** algebraically identifiable, measured worst-deletion noise amplification **`15,930×`**!
- **`35` rows (`r_min = 1`):** finite mean, still infinite mean-square!
- **`40` rows (`r_min = 2`):** finite mean-square — noise amplification plummeted **$\sim 100\times$** to `91–172`!

<details>
<summary><strong>Saturated-Core Target-Specific Stable Dilworth (Theorem U.5) & Multi-Cut Double Descent</strong></summary>

For one specific target $\ell \in \mathbb{R}^m$, define the supermodular surplus potential $F_b(S) := b(S) - \dim W(S)$ and let $S_* := \bigcup \{S : F_b(S) = \max_R F_b(R)\}$ be the unique maximal **Saturated Core** ($H_* = W(S_*)$). Then for $\ell \in H_*$, the exact critical moment exponent is:
$$q_*(b; \ell) := 1 + F_b(S_*) - \max_{R \subseteq S_* : \ell \notin W(R)} F_b(R), \qquad \mathbb{E}[\kappa(A, \ell)^p] < \infty \iff p < q_*(b; \ell).$$
**Multi-Cut Double Descent consequence:** A model can have $p = 100{,}004$ parameters on $N = 104$ samples (massively overparameterized globally) and STILL hit an infinite-variance interpolation peak if one target-relevant local cut sits at $(N_2 = 4, p_2 = 4)$! Conversely, "helper" features orthogonal to $\ell$ can lift $q_*$ from $1 \to 2$ by pinning down nuisance coordinates contaminating $\ell$'s rows.
</details>

#### Worked Example & Executable Python Lab

```python
import numpy as np

rng = np.random.default_rng(42)
m = 10
ell = np.zeros(m); ell[0] = 1.0

for surplus in [0, 1, 2, 5, 10]:
    n = m + surplus
    kappas_sq = []
    for _ in range(4000):
        A = rng.normal(size=(n, m))
        u = np.linalg.lstsq(A.T, ell, rcond=None)[0]
        kappas_sq.append(float(u @ u))
    arr = np.array(kappas_sq)
    print(f"surplus r={surplus:2d} (n={n:2d}): median={np.median(arr):.3f} | "
          f"p99={np.percentile(arr, 99):.2f} | max={arr.max():.1f}")
```
*Verified behavior:* At `r = 0`, `max` explodes into $10^5$–$10^7$; by `r = 2`, the blowup vanishes cleanly into finite variance.

#### When This Works — and Where It Breaks
- **Strengths:** Replaces binary "full rank" checks with the exact minimax sensitivity $\|BA^\dagger\|_2$ and tells you *where* to spend extra measurements ($+2$ per private cut).
- **Limitations & Failure Boundaries:** (1) The exact $1/\chi^2_{r+1}$ law assumes isotropic Gaussian measurement rows; heavy-tailed or strongly correlated rows change tail exponents, though the zero-surplus local-cut cliff persists. (2) Ridge regularization trades bias for variance when $\|BA^\dagger\|_2$ is huge — it controls noise amplification but cannot create zero-bias signal in $\ker(A)$.

#### Practitioner Checklist & Next Bridge
- **Inspect target-specific $\kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$, never just `matrix_rank(A)`.**
- **Allocate at least $+2$ surplus measurements on every active private bottleneck**, not merely globally.
- *Next:* Measurement design determines what can be recovered. In Part III, we discover that **neural network activation functions are themselves geometric measurement designs** — and classify them with a single structure theorem.

---

# PART III — WHY NEURAL ACTIVATIONS SEE DIFFERENT SHAPES

This is the geometric centerpiece of the book. Every practitioner learns early to plug `ReLU`, `GELU`, `SiLU`, `Sigmoid`, `tanh`, or `SwiGLU` into a neural network — and hears folklore like *"ReLU avoids vanishing gradients"* or *"SwiGLU works better in LLMs."* Rarely is anyone shown the exact structural truth:

**Different activation functions literally observe different quotients of your data — and weight thresholds, outliers, and frequencies through completely different geometric filters.**

In Part III, we build the **General Activation Structure Theorem** from nothing more than dot products, even/odd decomposition, finite differences, integration by parts, and first-year calculus — always stating exact regularity hypotheses and counterexamples alongside every classification.

---

## Chapter 7 — ReLU, Sigmoid, and the Shapes They Can Detect
### *Parity Channels, Unoriented Lines, and Antipodal Pairs*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide single-layer network with Sigmoid/$\tanh$ completely misses a symmetric ring pattern, while an equally wide bias-free ReLU network completely misses a radial shift along a ray.
> - **Hidden Cause:** Subtracting $\phi(0)$ splits every activation into a constant mode, an even channel $f_+$, and an odd channel $f_-$. Sigmoid/$\tanh$ have $f_+ \equiv 0$ (blind to even shells); ReLU has homogeneous $f_+(s) = \frac{1}{2}|s|$ and linear $f_-(s) = \frac{1}{2}s$ (collapsing radii along lines and blind to higher odd moments).
> - **Core Law:** Zero-bias ReLU probes **unoriented lines** ($R_L = \sum_{v \in L}\|v\|t_v$) + global mean $M_1$; Sigmoid/$\tanh$ probes **antipodal differences** ($D_v = t_v - t_{-v}$); SiLU/GELU probes **antipodal sums** ($P_v = t_v + t_{-v}$) + $M_1$.
> - **5-Minute Check:** Check whether your residual discrepancy is symmetric ($t_v = t_{-v}$), antipodal ($t_v = -t_{-v}$), or one-sided before choosing an activation.

#### Opening Failure & Intuition

Imagine two datasets in $\mathbb{R}^d$ — Population A and Population B — encoded by signed masses $t_v = P_A(v) - P_B(v)$ at points $v \in V$ (equivalently $P_X(v) \cdot g(v)$ for a target residual $g$). A bias-free neuron with activation $\phi : \mathbb{R} \to \mathbb{R}$ and weight vector $w$ measures
$$\mathcal{O}_\phi(t)(w) := \sum_{v \in V} t_v\,\phi(w^\top v).$$
If $\mathcal{O}_\phi(t)(w) = 0$ for every $w \in \mathbb{R}^d$, then **no single-layer network of arbitrary width using $\phi$ can distinguish A from B** — the discrepancy lies in the activation kernel $K_\phi(V)$.

Test two concrete 1D discrepancies on $V = \{-2, -1, 0, +1, +2\}$ (and $\{1, 2, 3\}$):
1. **Symmetric Radial Ring:** $t = (+1, -2, +2, -2, +1)$ on $\{-2, -1, 0, 1, 2\}$ ($t_v = t_{-v}$).
   - **$\tanh(wx)$ and Sigmoid $\sigma(wx)$** return **exact `0`** for every $w \in \mathbb{R}$ because antipodal pairs cancel identically!
   - **SiLU** returns $\approx 0.562 \neq 0$ at $w = 1$ — seeing the ring immediately.
2. **One-Line Radial Balance:** $t = (+1, -2, +1)$ on $\{+1, +2, +3\}$.
   - **ReLU $\max(wx, 0)$** gives $w(1 - 4 + 3) = 0$ for $w > 0$ and $0$ for $w \le 0$ — **exact `0`** for every $w \in \mathbb{R}$!
   - **Sigmoid, $\tanh$, and SiLU** all detect it immediately (e.g., $\operatorname{SiLU}(w) - 2\operatorname{SiLU}(2w) + \operatorname{SiLU}(3w) = \frac{1}{2}w^2 + O(w^4)$).


> *Figure 7.1 — Geometric Quotients of Zero-Bias Activations: unoriented lines (ReLU), oriented rays (deep bias-free ReLU), radius-resolved antipodal contrasts (Sigmoid/tanh), and antipodal sums (SiLU/GELU).* *(Interactive SVG rendered in the web edition.)*


#### Exact Mathematics Built From Basics

Center the constant at the origin $c := \phi(0)$ and split $\phi$ uniquely into three pieces:
$$\phi(s) = c + f_+(s) + f_-(s), \qquad f_+(s) := \frac{\phi(s) + \phi(-s)}{2} - c, \qquad f_-(s) := \frac{\phi(s) - \phi(-s)}{2}.$$
Inspect the major activations right away:
- **ReLU:** $0 + \frac{1}{2}|s| + \frac{1}{2}s$. Its odd part is purely linear ($\implies$ sees only global mean $M_1 = \sum_v t_v v$, blind to all higher odd terms like $X_1 X_2 X_3$). Its even part is positively homogeneous ($|rs| = r|s|$ for $r > 0$), collapsing every point along an unoriented line $L$ into one sum $R_L := \sum_{v \in L}\|v\|t_v$.
- **$\tanh$ / Sigmoid:** $f_+(s) \equiv 0$, while $f_-(s)$ is smooth and nonpolynomial ($\tanh(2s) \neq 2\tanh(s)$). Every antipodal sum $P_v = t_v + t_{-v}$ vanishes; every antipodal difference $D_v = t_v - t_{-v}$ at every distinct radius is separated! Sigmoid additionally has $c = \frac{1}{2} \neq 0$, measuring $M_0 = \sum_v t_v$.
- **SiLU / GELU / Softplus:** Odd part is purely linear ($\frac{1}{2}s \implies M_1 = 0$), while even part is smooth and nonpolynomial ($\implies$ separates every $P_v$ at every radius). Softplus has $c = \log 2 \neq 0$ (seeing origin mass $t_0$); SiLU and GELU have $c = 0$ (leaving $t_0$ invisible).

#### When This Works — and Where It Breaks
- **Strengths:** Explains the exact geometric blind spots of every standard zero-bias activation in three lines of high-school algebra.
- **Limitations & Failure Boundaries:** This chapter analyzes a *single zero-bias layer* over unrestricted weights $w \in \mathbb{R}^d$; Chapters 9–10 show what changes when you add biases, multiplicative gates, depth, or bounded weight distributions.

#### Practitioner Checklist & Next Bridge
- **Remember the three geometric quotients:** unoriented lines (ReLU even), oriented rays (deep bias-free ReLU), and radius-resolved antipodal pairs $\{v, -v\}$ (Sigmoid/$\tanh$ odd, SiLU/GELU even).
- *Next:* Can we classify **every** continuous activation $\phi \in C(\mathbb{R})$ — including $\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, compact bumps, and exotic curves — with one single structure theorem? Chapter 8 proves it.

---

## Chapter 8 — A General Theory of What an Activation Can See
### *The Activation Structure Theorem (`ACT.MASTER` Part I), Four Radial Regimes, One-Sided Smooth Rigidity, and Log-Periodic Counterexamples*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Ad-hoc activation proofs break down whenever a new activation appears ($\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, $e^{-1/s^2}$), or a tempting folklore rule ("infinite-dimensional span means full separation") turns out to be false.
> - **Hidden Cause:** Different lines can only interact via polynomials; along a single line, nonpolynomial curves fall into four distinct radial dilation regimes — including sneaky log-periodic curves with infinite span that still collapse selected radii!
> - **Core Law (`ACT.1` & `ACT.1g+`):** For any continuous activation $C^\infty$ on $[0, \delta)$ (covering every ordinary activation in deep learning!), each parity channel on $s \ge 0$ is **either** a global polynomial (retaining exact power moments) **or** automatically **DIP** (separating every distinct radius on every line).
> - **5-Minute Check:** Write $f_+(s)$ and $f_-(s)$ for $s \ge 0$. Is it a polynomial on $[0, \infty)$? If not (and smooth at $0^+$), that parity channel separates every radius automatically!

#### Opening Failure & Intuition

You might guess that once a centered parity curve $f(s)$ has an infinite-dimensional span of stretched copies $\{f(rs) : r > 0\}$, distinct radii can never collide. **Counterexample (`ACT.1d`):** Take the continuous, nonpolynomial function
$$f(s) = |s|^{1.3}\exp\bigl(\cos(2\pi\log_2 |s|)\bigr) \quad (s \neq 0), \qquad f(0) = 0.$$
Its dilations span an **infinite-dimensional** space, yet substituting $2s$ shifts $\log_2|s|$ by $+1$, leaving $\cos(2\pi\log_2|s|)$ unchanged:
$$f(2s) = 2^{1.3} f(s) \qquad \forall s \in \mathbb{R}!$$
Putting mass $+2^{1.3}$ at $r = 1$ and $-1$ at $r = 2$ gives **exact zero** (`1.60e-15` in FP64)! Even subtler (`ACT.1e`): adding a base-2 and base-3 log-periodic wave $f = f_2 + f_3$ ($p \neq q$) has **zero** pairwise symmetries $f(as) = cf(s)$, yet still obeys a 4-radius collision $(D_2 - 2^p I)(D_3 - 3^q I)f = 0$ (`1.52e-15`)! No finite smoothness $C^K(\mathbb{R})$ rules this out (`ACT.1l`).

#### Exact Mathematics Built From Basics

Let the nonzero points of $V \subset \mathbb{R}^d$ lie on $q$ distinct unoriented lines $L_1, \dots, L_q$ with unit representatives $u_1, \dots, u_q$. Define the 1D line profiles $h_{\ell,+}(s) = \sum_r p_{\ell r} f_+(rs)$ and $h_{\ell,-}(s) = \sum_r d_{\ell r} f_-(rs)$ where $p_{\ell r} = t_{r u_\ell} + t_{-r u_\ell}$ and $d_{\ell r} = t_{r u_\ell} - t_{-r u_\ell}$.

> **Theorem 8.1 (Exact Activation Quotient Theorem — `ACT.1`, Finite-Set Zero-Bias Classification).**
> *For any finite set $V \subset \mathbb{R}^d$ and continuous activation $\phi \in C(\mathbb{R})$, $t \in K_\phi(V)$ **if and only if**:*
> 1. **Constant mode:** $\phi(0) M_0 = 0$ (and if all $p_{\ell r} = 0$, then $M_0 = t_0$ — `[FORMALIZED]` `origin_vanish_of_antipodal_sum`).
> 2. **Line-local radial quotient:** For every line $\ell$ and parity $\sigma \in \{+, -\}$, $h_{\ell,\sigma} \in \mathcal{P}_{\le q-2}$ (interpreted as $\{0\}$ if $q = 1$).
> 3. **Global angular polynomial compatibility:** Writing $h_{\ell,\sigma}(s) = \sum_{j=1}^{q-2} a_{\ell,\sigma,j} s^j$, every surviving degree $j$ obeys $\sum_{\ell=1}^q a_{\ell,\sigma,j} u_\ell^{\otimes j} = 0$.

*Whiteboard proof sketch of line decoupling (`ACT.1a`):* For each $j \neq i$, pick $a_j \perp u_j$ with $u_i^\top a_j = 1$. Applying the $q - 1$ finite-difference operators $\Delta_{s_j a_j} H(w) = H(w + s_j a_j) - H(w)$ annihilates every line $\ell \neq i$, leaving $\Delta_{s_1}\cdots\Delta_{s_{q-1}} h_i(x) = 0$ — forcing continuous $h_i$ to be a polynomial of degree $\le q - 2$. **Lines can talk to each other ONLY through ordinary polynomials.**

Call a centered parity channel $f$ **DIP (Dilation-Independent modulo Polynomials)** if $\sum_i a_i f(r_i s) \in \mathcal{P}$ ($0 < r_1 < \dots < r_m$) forces all $a_i = 0$. Every continuous parity channel falls into **Four Exact Regimes**:
1. **Polynomial** ($f(s) = \sum_{j \in J} c_j s^j$) $\implies$ imposes global tensor moments $M_j = 0$.
2. **Finite-Dimensional Nonpolynomial Dilation Module (`ACT.1c`):** $\dim\operatorname{span}\{f(r\cdot)\} < \infty \iff f(s) = \sum_\lambda s^\lambda P_\lambda(\log s)$ on $s > 0$ ($\operatorname{Re}\lambda > 0$). Retains finitely many radial power/log-power moments per line.
3. **Infinite-Dimensional with Finite Dilation Relations (`ACT.1d/1e`):** Log-periodic obstructions like $|s|^p e^{\cos(2\pi\log_2|s|)}$.
4. **DIP:** Separates every finite set of distinct positive radii cleanly!

> **Theorem 8.2 (One-Sided Smooth-at-Zero Dichotomy — `ACT.1g+`, `ACT.1g++`, `ACT.ORDINARY`).**
> *Let $f : [0, \infty) \to \mathbb{R}$ be continuous and admit a complete integer-power expansion at $0^+$ (in particular, $C^\infty$ on some $[0, \delta)$). Then **EITHER** $f|_{[0,\infty)}$ is globally a polynomial on $[0, \infty)$ (where matching-parity powers give global $M_j = 0$ and opposite-parity kinks give line-local $R_L^{(j)} = 0$, retaining $\min(m, |J_{\mathrm{kink}}|)$ radial degrees of freedom per line), **OR** $f$ is automatically **DIP**!*
> *(Additional DIP certificates: every nonzero compactly supported continuous function and every nonconstant ordinary-periodic function like $\sin, \cos$ is DIP — `ACT.1h/1i`.)*

<details>
<summary><strong>Complete Proof of One-Sided Smooth Rigidity (ACT.1g+, Core Formalized in Lean 4.33)</strong></summary>

Assume $\sum_{i=1}^m a_i f(r_i s) = P(s)$ on $s \ge 0$ with $0 < r_1 < \dots < r_m$, $a_m \neq 0$, and $P \in \mathcal{P}$.
1. Set $A_n := \sum_i a_i r_i^n$. Dividing by $r_m^n$ gives $A_n / r_m^n \to a_m \neq 0$, so $A_n \neq 0$ for all $n \ge N_1$ (`largest_dilation_eventually_nonzero` in Lean). Matching asymptotic coefficients at $0^+$ yields $c_n A_n = [s^n]P = 0$ for $n > \max(\deg P, N_1)$, so $c_n = 0$ for all large $n$.
2. Let $J(s)$ be the finite polynomial of nonzero $c_n$, and set $h := f - J$ on $[0, \infty)$. Then $h(s) = o(s^N)$ for all $N$, so $\sum a_i h(r_i s)$ is a polynomial that is $o(s^N)$ for all $N$, hence identically $0$.
3. Solving for $x = r_m s$ gives $h(x) = \sum_{i < m} b_i h(\rho_i x)$ with $0 < \rho_i = r_i / r_m < 1$. Choose $N$ with $\gamma_N = \sum_{i < m} |b_i| \rho_i^N < 1$ (`exists_contraction_degree` in Lean). On any $[0, R]$, flatness at $0^+$ plus continuity gives $C_R := \sup_{0 < x \le R} |h(x)| / x^N < \infty$, hence $|h(x)| \le C_R x^N$. Iterating gives $|h(x)| \le \gamma_N^k C_R x^N \to 0$ (`flat_dilation_contraction_zero` in Lean), forcing $h \equiv 0$ on $[0, \infty)$. Thus $f = J$ globally on $[0, \infty)$. $\square$
</details>

#### Complete Practical Activation Atlas (`ACT.ORDINARY`, Zero-Bias)

| Activation | Even ($s \ge 0$) | Odd ($s \ge 0$) | Exact Zero-Bias Kernel | Favored Geometry | Exact Blind Spot |
|---|---|---|---|---|---|
| **Identity** | $0$ | $s$ | $M_1 = 0$ | Global linear trends | All nonlinearities |
| **ReLU / LeakyReLU** | $\propto s$ | $\propto s$ | All $R_L^{(1)} = 0, M_1 = 0$ | One-sided directional spread & hinges | Higher odd moments; within-line radii |
| **$\mathrm{ReLU}^k$ ($k \ge 1$)** | $\frac{1}{2}s^k$ | $\frac{1}{2}s^k$ | $M_k = 0$ + opp.-parity $R_L^{(k)} = 0$ | Degree-$k$ directional spread | Collapses within-line radii to 1 moment |
| **$\tanh$ / $\sin$** | $0$ | DIP | All $D_v = 0$ | Antipodal contrasts & outlier immunity | All even/radial shells at $b = 0$ |
| **Sigmoid / HardSigmoid** | $0$ (centered) | DIP | All $D_v = 0, M_0 = 0$ | Antipodal contrasts + global mean | Centered even shells at $b = 0$ |
| **SiLU / GELU / HardSwish** | DIP | $\frac{1}{2}s$ | All $P_v = 0, M_1 = 0$ | Smooth even shells + linear pass-through | Nonlinear odd channel; origin $t_0$ |
| **Softplus** | DIP | $\frac{1}{2}s$ | All $P_v = 0, M_1 = 0, t_0 = 0$ | Positive smooth hinges + origin $t_0$ | Nonlinear odd channel at $b = 0$ |
| **ELU / SELU** | DIP | DIP | Every nonzero $t_v = 0$ | Smooth-left / linear-right asymmetry | Origin $t_0$ ($\phi(0) = 0$) |
| **SwiGLU / GEGLU** | *(gated)* | *(gated)* | All $D_v = 0, M_2 = 0$ | Higher-order odd bindings | Symmetric $P$ without ungated branch |
| **Exponential / Softmax** | DIP | DIP | Every $t_v = 0$ (fixed keys) | Smooth averaging & tropical needles | Irreducible needle floor (Ch. 21) |

#### When This Works — and Where It Breaks
- **Strengths:** Replaces ad-hoc case tables with a single classification theorem under explicit regularity assumptions.
- **Limitations & Failure Boundaries (Explicit Regularity Guard):** Never claim this classifies "every function without hypotheses!" The exact hypotheses require: finite evaluation set $V$, unrestricted weights $w \in \mathbb{R}^d$, and one-sided smoothness at $0^+$ for the dichotomy (`ACT.1g+`). Periodic activations can create global collisions on restricted weight sets; compactly supported bumps erase points outside their support on bounded weights; non-analytic smooth bumps ($e^{-1/s^2}$) invalidate Taylor-series arguments (which is why our proof uses flat contraction instead of analyticity!); and rank-deficient weight supports require support-relative classifications.

#### Practitioner Checklist & Next Bridge
- **Classify any candidate activation in 10 seconds:** check $\phi(0)$, then check whether $f_+(s)$ and $f_-(s)$ are global polynomials on $s \ge 0$.
- *Next:* Real neural networks have **biases**, **multiplicative gates**, and **depth**. Chapter 9 shows exactly which blind spots those levers remove — and one astonishing blind spot that even 1,000 layers of bias-free ReLU can *never* repair.

---

## Chapter 9 — What Biases and Gates Change
### *Affine Lifting, Gating Pullback, SwiGLU Parity Flip, and the Deep ReLU Ray Wall*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Adding a learnable bias eliminates every nonpolynomial activation's kernel, adding a SwiGLU gate suddenly unlocks odd 3-way interactions, yet stacking 100 bias-free ReLU layers STILL cannot distinguish $(2v, -1)$ from $(v, +2)$.
> - **Hidden Cause:** Variable bias lifts every point onto its own line $(v, 1) \in \mathbb{R}^{d+1}$; multiplicative gating pulls back masses via $g \odot t$ (flipping $P \leftrightarrow D$); and bias-free ReLU remains positively homogeneous at *every* depth.
> - **Core Law (`ACT.2a–2g`):** Variable bias kills $K_\phi$ for all nonpolynomial $\phi$; linear gating swaps $P \leftrightarrow D, M_j \mapsto M_{j+1}$; arbitrary-depth bias-free ReLU is forever stuck at the oriented-ray quotient, while depth-2 bias-free SiLU/GELU separates every nonzero point.
> - **5-Minute Check:** Never assume deep bias-free ReLU networks can separate radial shells along the same ray; include explicit biases, normalization, or non-homogeneous activations (SiLU/GELU/SwiGLU).

#### Opening Failure & Intuition

If zero-bias ReLU collapses lines, Sigmoid misses even shells, and SiLU misses odd interactions, what happens when we switch on the three architectural levers of real deep learning: **biases**, **multiplicative gates (SwiGLU/GEGLU)**, and **depth**? Each obeys a crisp functorial law.

#### Exact Mathematics Built From Basics

1. **Variable Bias as Affine Lifting (`ACT.2a`):** Rewrite $w^\top v + b = \widetilde w^\top \widetilde v$ with $\widetilde w = (w, b)$ and $\widetilde v = (v, 1) \in \mathbb{R}^{d+1}$. Can two distinct points $(v_1, 1)$ and $(v_2, 1)$ lie on the same line through the origin in $\mathbb{R}^{d+1}$? No: $(v_2, 1) = \lambda(v_1, 1) \implies \lambda = 1 \implies v_2 = v_1$. Thus every distinct point gets its own private line, and Theorem 8.1 immediately forces $K_{\phi(\cdot + b)}(V) = \{0\}$ for every continuous nonpolynomial $\phi$!
   - *Single Fixed Offset Trap (`ACT.2b`):* Fixing one constant $b$ replaces $\phi(s)$ by $\psi_b(s) = \phi(s+b)$, separating all points iff $\phi(b) \neq 0$ and both parity channels of $\psi_b$ are DIP. For $\sin(s + b) = \sin b\cos s + \cos b\sin s$, choosing $b = \pi/2$ kills the odd channel (rank drops `7 → 4` on $\{-3,\dots,3\}$), and $b = \pi$ kills the even channel (rank `3`).
2. **Multiplicative Gating as Parity-Flipping Pullback (`ACT.2c–2d`, `[FORMALIZED]` `silent_gate_iff`):**
   $$\sum_v t_v\bigl(g(v)\phi(w^\top v)\bigr) = \sum_v \bigl(g(v)t_v\bigr)\phi(w^\top v).$$
   When $g_u(v) = u^\top v$ is odd, $P_v(g_u \odot t) = (u^\top v)(t_v - t_{-v}) = (u^\top v)D_v(t)$ and $M_1(g_u \odot t) = M_2(t) u$: linear gating performs the exact swap **$P \leftrightarrow D,\; M_j \mapsto M_{j+1}$**, turning SiLU's $(P = 0, M_1 = 0)$ into SwiGLU's $(D = 0, M_2 = 0)$! Adjoining just ONE generic multiplier with $g(v) \neq g(-v)$ (`antipodal_complement_sum/diff`) resolves every nonzero point via a $2 \times 2$ invertible system.
3. **The Deep Bias-Free ReLU Ray Wall (`ACT.2f–2g`, `[FORMALIZED]` `pos_homog_comp`, `pos_homog_ray_blind`):**
   Because $\operatorname{ReLU}(cx) = c\operatorname{ReLU}(x)$ for all $c \ge 0$, **every bias-free ReLU network of arbitrary width and arbitrary depth remains positively homogeneous**: $F(rv) = r F(v)$ ($r \ge 0$). Depth 2 separates opposite rays $+\theta$ vs. $-\theta$, **yet even at depth 1,000**, any ray-balanced pair like $t_v = +2, t_{2v} = -1$ produces **exact `0.0`** (`0.0` across 5 random layers in FP64)! By contrast, **two hidden layers of bias-free SiLU or GELU** separate every nonzero point (`ACT.2g`).

#### When This Works — and Where It Breaks
- **Strengths:** Gives exact architectural separation rules for biases, gates, and depth without hand-waving.
- **Limitations & Failure Boundaries:** Homogeneity arguments stop working the instant you add nonzero biases, residual LayerNorm/RMSNorm (which projects onto a sphere of radius $\sqrt{d}$!), or non-homogeneous activations. Even more crucially: Chapter 9 proves *algebraic* zero kernel with variable bias — it does **NOT** prove statistical efficiency! That gap is Chapter 10.

#### Practitioner Checklist & Next Bridge
- **Use SwiGLU/GEGLU when you want odd/higher-order interaction visibility without sacrificing smooth gradients.**
- **Never expect bias-free ReLU depth to fix within-ray radial blindness.**
- *Next:* If variable bias gives *every* nonpolynomial activation zero kernel, why do ReLU, Sigmoid, GELU, and SwiGLU still differ by factors of **$199\times$** in real statistical sample efficiency? Chapter 10 closes the gap — and derives the exact **RMSNorm Jacobian** that unlocks Chapter 17's attention-sink rescue!

---

## Chapter 10 — Why a Tiny Direction Can Dominate a Network
### *Normalized Probe Gain, $199\times$ Outlier Dominance, Small-Bias Collapse, and RMSNorm Angular Sensitivity*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Even with biases enabled (zero algebraic kernel!), ReLU needs $199\times$ more samples than $\tanh$ under 1% radial outliers, tiny biases suffer silent grid collapse, and tiny-RMS tokens suddenly control downstream attention after RMSNorm.
> - **Hidden Cause:** Statistical SNR is governed by the **variance-normalized probe Gram** $C_\phi$ (not binary rank); unbounded ReLU lets 1% outliers hijack variance; tiny bias $b$ leaves a $\Theta(b)$ rarity bottleneck; and RMSNorm amplifies tangential perturbations by $1/r(k)$ while crushing radial changes!
> - **Core Law (`ACT.3a–3j` & RMSNorm Jacobian):** $\mathrm{SNR}_\omega^2 = \frac{n\theta^2}{\sigma^2}\langle g, C_\phi g\rangle$; small-bias conditioning decays as $s_{\min} = \Theta(b^{3/2})$ raw and $\lambda_{\min}(C_b) = \Theta(b)$ normalized; $DN(k) = \frac{I}{r(k)} - \frac{kk^\top}{d r(k)^3}$.
> - **5-Minute Check:** Check input outlier tails before using unbounded activations, never rely on tiny near-zero biases for radial separation, and inspect *post-RMSNorm cosine error* rather than raw pre-norm MSE alone.

#### Opening Failure & Intuition

Every PyTorch layer has a learnable bias. So a sharp practitioner asks: *"If ReLU + bias and Sigmoid + bias both have zero kernel (Chapter 9), why do they still behave totally differently on real data?"*

Because **algebraic visibility ($\lambda > 0$) tells you whether an infinite sample suffices; normalized probe gain ($\lambda$ magnitude) tells you how many samples you actually need!**


> *Figure 10.1 — Why Tiny Directions Dominate: `199x` outlier variance hijack on ReLU vs. bounded tanh, `Theta(b)` small-bias rarity decay, and RMSNorm `1/r(k)` tangential amplification.* *(Interactive SVG rendered in the web edition.)*


#### Exact Mathematics Built From Basics

##### 1. Normalized Probe Gain $C_\phi$ & Three-Point Dominance (`ACT.3a`, `ACT.4a`)
For unit-variance centered target $g(X)$ under $Y = \theta g(X) + \varepsilon$ ($\operatorname{Var}(\varepsilon) = \sigma^2$), standardize neuron $h_\omega(X) = \phi(w^\top X + b)$ into $a_\omega(X) := (h_\omega - \mathbb{E}h_\omega)/\sqrt{\operatorname{Var}(h_\omega)}$. Its squared Pearson correlation is $G_\omega(g) = \langle g, a_\omega\rangle^2$, giving $\mathrm{SNR}_\omega^2 = \frac{n\theta^2}{\sigma^2} G_\omega(g)$ and expected probe gain $\mathbb{E}_\mu[G_\omega(g)] = \langle g, C_\phi g\rangle$ with Gram operator $C_\phi = \mathbb{E}_\mu[a_\omega \otimes a_\omega]$.

On the simplest possible dataset $X \sim \operatorname{Unif}\{-1, 0, +1\}$, with odd slope $A = \frac{h(1) - h(-1)}{2}$ and even bend $B = \frac{h(1)+h(-1)}{2} - h(0)$, exact arithmetic (`[FORMALIZED]` `three_point_identities`) gives $\rho_{\mathrm{odd}}^2 = \frac{3A^2}{3A^2+B^2}$, $\rho_{\mathrm{even}}^2 = \frac{B^2}{3A^2+B^2}$, $\rho_{\mathrm{right}}^2 = \frac{(3A+B)^2}{4(3A^2+B^2)}$:

| Feature ($X \in \{-1, 0, +1\}$) | Odd ($X$) | Even ($X^2 - \frac{2}{3}$) | One-Sided ($\mathbf{1}_{X=1}$) |
|---|---:|---:|---:|
| **ReLU** ($A = B = 0.5$) | `0.7500` | `0.2500` | **`1.0000`** |
| **$\tanh$ / Sigmoid** ($B = 0$) | **`1.0000`** | `0.0000` | `0.7500` |
| **SiLU** | `0.9335` | `0.0665` | `0.9325` |
| **GELU** | `0.8655` | `0.1345` | `0.9782` |
| **SwiGLU ($X\operatorname{SiLU}(X)$)** | `0.3905` | `0.6095` | `0.8677` |
| **Square ($X^2$)** ($A = 0$) | `0.0000` | **`1.0000`** | `0.2500` |

Three different activations score $R^2 = 1.0000$ on three different geometries on the exact same 3 points!

##### 2. Sharp $199\times$ Outlier Dominance & Small-Bias Collapse (`ACT.4`, `ACT.3h–3j`)
- **Outliers:** Let symmetric $X$ have $|X| = 1$ with probability $1 - \eta = 0.99$ and extreme outlier $|X| = R \to \infty$ with probability $\eta = 0.01$, with antipodal target $g(X) = \operatorname{sign}(X)$. Unbounded ReLU's variance is hijacked by the 1% outliers: $\rho_{\mathrm{ReLU}}^2 \to \frac{\eta}{2-\eta} \approx 0.005025$, whereas saturating $\tanh(aX)$ reaches $\rho^2 \to 1.0000$ — an exact **$\frac{2-\eta}{\eta} = 199\times$** sample-efficiency advantage!
- **Small-Bias Conditioning:** On $V = \{-3, \dots, 3\}$, even though any $b > 0$ gives ReLU full algebraic rank 7, raw conditioning collapses as $s_{\min}(A_b) = \Theta(b^{3/2})$ (measured FP64 slope `1.4986`), and variance normalization removes amplitude cost but **never** threshold rarity cost: $\lambda_{\min}(C_b|_{\mathbf{1}^\perp}) = \Theta(b)$ (measured slope `0.9837`). On a finite neuron weight grid of step $\Delta$, every $0 < b \le \Delta$ suffers **exact rank collapse `7 → 5`**!

##### 3. RMS Normalization and Angular Sensitivity (Direct Bridge to Chapter 17!)
Modern Transformers (Qwen, Llama, Gemma) place **RMSNorm** directly on hidden states — and per-head **QK-Norm** directly on attention keys $k$:
$$N(k) := \frac{k}{r(k)}, \qquad r(k) := \sqrt{\|k\|_2^2 / d + \epsilon}.$$
Differentiate $N(k)$ directly using the product and chain rules:
$$DN(k) = \frac{I}{r(k)} - \frac{k k^\top}{d\,r(k)^3}.$$
Test its action on two orthogonal perturbation directions:
- **Tangential perturbation ($h \perp k$):** $DN(k)h = \mathbf{\frac{h}{r(k)}}$! A token whose pre-norm RMS $r(k)$ is $10\times$ smaller has its directional perturbations **amplified $10\times$**!
- **Radial perturbation (parallel to $k$):** $DN(k)k = \frac{\epsilon}{r(k)^3} k \to \mathbf{0}$ as $\epsilon \to 0$: radial scale changes vanish while angular changes survive!

Remember that formula — in **Chapter 17**, this exact $1/r(k)$ amplification turns a `0.0004%`-energy attention-sink token into a full-model quantization catastrophe!

#### When This Works — and Where It Breaks
- **Strengths:** Bridges algebraic rank cleanly to finite-sample SNR, outlier robustness, bias conditioning, and RMSNorm amplification.
- **Limitations & Failure Boundaries:** No single activation dominates globally (`ACT.MASTER` boundary): if the true target *is* proportional to magnitude $|X|$ rather than $\operatorname{sign}(X)$, $\tanh$ saturation destroys the signal and ReLU wins! Likewise, RMSNorm amplification cuts both ways — it rescues tiny-RMS signals from vanishing, while also amplifying quantization noise on tiny-RMS keys.

#### Practitioner Checklist & Next Bridge
- **Pair activation choice to tail geometry** (bounded activations or normalization for outlier-contaminated sign contrasts; hinges for one-sided magnitude signals).
- **Inspect post-RMSNorm cosine error alongside raw MSE** whenever analyzing normalized layers.
- *Next:* Chapter 11 finishes Part III with the exact calculus identity showing *how* an activation's second derivative $\phi''$ acts as a threshold filter, linking Radon curvature, Hermite spectra, and Walsh finite differences.

---

## Chapter 11 — Curvature, Frequencies, and Hidden Interactions
### *Radon Curvature Transfer, Hermite Spectra, and Walsh Finite Differences*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Folklore claims "ReLU detects skewness," yet unbiased ReLU returns exact zero on symmetric odd third moments, while SwiGLU detects 3-way binary parity quadratically faster than $\tanh$.
> - **Hidden Cause:** Integrating by parts twice reveals that any neuron's nonlinear response is the average of ReLU threshold cuts weighted by its second derivative $\phi''$; on Gaussian/binary inputs, Hermite and Walsh expansions separate degrees cleanly.
> - **Core Law (`ACT.3d–3f`):** $\int \phi(z)\,d\nu_w(z) = \int H_w(s)\,\phi''(s)\,ds$; Gaussian modes scale by $c_k = \mathbb{E}[\phi^{(k)}(Z)]/\sqrt{k!}$; binary cube correlations follow iterated finite differences $\prod_{i\in S}\delta_{w_i}\phi$.
> - **5-Minute Check:** Inspect $\phi''(s)$ (even vs. odd, localized vs. global) to know immediately which thresholds and parity orders an activation sees.

#### Opening Failure & Intuition

Why does ReLU excel at sharp piecewise boundaries, GELU smooth them cleanly, Sigmoid isolate opposite signs, and SwiGLU beat $\tanh$ on 3-way binary interactions $X_1 X_2 X_3$? One elementary integration-by-parts identity answers all four questions at once.

#### Exact Mathematics Built From Basics

1. **Activation Curvature $\phi''$ as a Threshold Filter (`ACT.3d`):** Project a zero-mean, zero-linear discrepancy onto direction $w$ ($z = w^\top x$, signed measure $\nu_w$) and define the ReLU hinge sweep $H_w(s) := \int (z - s)_+\,d\nu_w(z)$ (so $H_w'' = \nu_w$). Integrating by parts twice yields:
   $$\int \phi(z)\,d\nu_w(z) = \int H_w(s)\,\phi''(s)\,ds.$$
   - **ReLU:** $\phi'' = \delta_0$ (unit spike at threshold $0$; shifted ReLU puts the spike at $-b$). *Precision fix:* Zero-bias ReLU is 100% blind to centered odd third moments; it detects **one-sided directional spread and threshold imbalance**, while *shifted* ReLU localizes asymmetric tails!
   - **Softplus:** $\phi'' = \sigma'(s) > 0$ (bell-shaped positive hinge average).
   - **Sigmoid / $\tanh$:** $\phi''$ is **odd** (subtracts negative-side hinges from positive-side hinges, isolating antipodes).
   - **GELU:** $\phi''(s) = (2 - s^2)\varphi(s)$ (even Gaussian-weighted curvature, FP64-verified to `3.43e-9`).
   - **Exponential:** $\phi''(s) = e^s$ (exponentially focuses on the largest positive projections — foreshadowing Chapter 19!).
2. **Gaussian Hermite & Binary Walsh Spectra (`ACT.3e–3f`):**
   - For $X \sim \mathcal{N}(0, I_d)$ and $\|w\| = 1$, $\mathbb{E}[g(X)\phi(w^\top X)] = \sum_{k=0}^\infty c_k \mathbb{E}[g(X)\operatorname{He}_k(w^\top X)]$ with $c_k = \mathbb{E}[\phi^{(k)}(Z)]/\sqrt{k!}$. ReLU has $c_{2m+1} = 0$ ($m \ge 1$) and slow algebraic even decay $|c_{2m}| \asymp m^{-5/4}$ (`< 6e-17` FP64 error); Sigmoid/$\tanh$ has every even $c_{2m} = 0$ and every odd $c_{2m+1} \neq 0$.
   - On binary cubes $X \in \{-1, +1\}^d$, $\mathbb{E}[\chi_S(X)\phi(b + w^\top X)] = \mathbb{E}_{X_{S^c}}[\prod_{i \in S}\delta_{w_i}\phi(b + \sum_{j \notin S} w_j X_j)]$ where $\delta_a f(z) = \frac{1}{2}(f(z+a)-f(z-a))$. On $g = X_1 X_2 X_3$ at $b = 0$: unbiased ReLU/SiLU give `0.0`, $\tanh(a(X_1+X_2+X_3)) = -2a^3 + O(a^5)$ (**cubic**, slope `2.998`), whereas parent-gated SwiGLU $X_1\operatorname{SiLU}(a(X_2+X_3)) = \frac{a}{2}\tanh(a) = +\frac{1}{2}a^2 + O(a^4)$ (**quadratic**, slope `2.000`)!

#### Worked Example & Executable Python Lab

```python
import itertools, numpy as np
from scipy.special import expit

# 1. Exact three-point dominance on {-1, 0, 1}
x = np.array([-1.0, 0.0, 1.0])
for name, h in [("ReLU", np.maximum(x, 0)), ("tanh", np.tanh(x)), ("SiLU", x * expit(x))]:
    A, B = (h[2] - h[0]) / 2.0, (h[2] + h[0]) / 2.0 - h[1]
    den = 3 * A**2 + B**2
    print(f"{name:5s} | odd={3*A**2/den:.4f} | even={B**2/den:.4f} | right={(3*A+B)**2/(4*den):.4f}")

# 2. Eight-row binary cube: zero vs cubic vs quadratic signal on g = X1*X2*X3
X = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
g, S, a = X.prod(axis=1), X.sum(axis=1), 0.01
c_relu = float(np.mean(g * np.maximum(a * S, 0)))
c_tanh = float(np.mean(g * np.tanh(a * S)))
c_swig = float(np.mean(g * X[:, 0] * (a * (X[:, 1] + X[:, 2])) * expit(a * (X[:, 1] + X[:, 2]))))
print(f"X1*X2*X3 (a=0.01) | ReLU={c_relu:.1e} | tanh={c_tanh:.2e} (cubic) | SwiGLU={c_swig:.2e} (quadratic)")
assert abs(c_relu) < 1e-15 and abs(c_swig) > 10 * abs(c_tanh)
```
*Verified output:* `ReLU=-4.3e-19` (machine zero), `tanh=-2.00e-06` (cubic), `SwiGLU=5.00e-05` (quadratic — `25×` stronger already at `a = 0.01`!).

#### When This Works — and Where It Breaks
- **Strengths:** Connects curvature, Hermite frequencies, and Walsh finite differences through one unifying elementary lens.
- **Limitations & Failure Boundaries:** Exact Radon integration requires compact support (or sufficient tail decay) and locally finite $\phi''$; Hermite orthogonality assumes isotropic Gaussian inputs (non-Gaussian or heavy-tailed inputs couple degrees, requiring empirical whitening as in Chapter 14).

#### Practitioner Checklist & Next Bridge
- **Match $\phi''$ to your residual geometry** (localized kink vs. odd contrast vs. smooth even bell vs. multiplicative gate).
- *Next:* Part III mapped what a static bank of neurons can see. **Part IV** turns on gradient descent and shows what networks actually *learn* first — and how to prove your discovery is real.

---

# PART IV — HOW NEURAL NETWORKS LEARN HIDDEN INFORMATION

Part III asked what a fixed bank of neurons can *see*. Now we turn the optimizer on. Why does gradient descent learn some visible signals $1{,}000\times$ faster than others? Why does an overparameterized neural network starve weak signals even from isotropic initialization? Why do fast shortcuts hijack training? And once a model *does* converge, how do you prove statistically — without fooling yourself via data leakage, wrong denominators, or floating-point floors — that it discovered something real?

---

## Chapter 12 — What Neural Networks Learn First
### *Spectral Learning Speed, the SwiGLU Binding Leap, and Fidelity Debt*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** Two patterns are both 100% visible to your architecture, yet gradient descent masters one in 10 steps while the other stalls indefinitely.
> - **Hidden Cause:** Fixed-feature learning time scales inversely with probe Gram eigenvalue ($t_\epsilon = \log(1/\epsilon)/\lambda_j$), while higher-order interactions like $H_3(w_*^\top X)$ sit on flat cubic saddles unless an already-learned lower-order *parent* feature flips curvature negative.
> - **Core Law (SwiGLU Binding Leap):** With parent alignment $\alpha = u^\top w_* > 0$, the cubic saddle of $H_3$ flips into a quadratic downward ridge with exact curvature $-6 c_2 \alpha < 0$; across $k$-step chains, effective signal decays as $\alpha_{\mathrm{eff}} = \prod_{j=1}^{k-1}\alpha_j$.
> - **5-Minute Check:** Check whether target interactions have observable lower-order parents; use multiplicative gating (SwiGLU/GEGLU) when a hierarchical staircase exists, and verify parent fidelity before stacking depth.

#### Opening Failure & Intuition

Train a wide fixed-feature neural network by gradient descent on squared loss $\mathcal{L} = \frac{1}{2}\mathbb{E}[(f(X) - g(X))^2]$. Suppose the true target $g$ contains two completely observable components: Component 1 has normalized probe eigenvalue $\lambda_1 = 10$, and Component 2 has eigenvalue $\lambda_2 = 0.01$. Both lie outside the kernel! Yet after 1,000 steps, Component 1 sits at 99.99% accuracy while Component 2 has barely moved.

Now switch to a *trainable* SwiGLU layer trying to learn the 3-way cubic interaction $g(X) = H_3(w_*^\top X) = (w_*^\top X)^3 - 3(w_*^\top X)$ in $d = 64$ dimensions:
- Starting from random weights with zero parent alignment ($\alpha = 0$): **0 out of 128 runs** escape the origin.
- Giving the gate's multiplier $u$ an imperfect, noisy "parent" alignment $\alpha = u^\top w_* = 0.7$: **128 out of 128 runs** snap cleanly onto $w_*$ in median time **`3.16`**!

#### Exact Mathematics Built From Basics

##### 1. Fixed-Feature Spectral Learning Speed (`ACT.3b`)
In the continuous-time small-step limit (**gradient flow**) on a fixed feature space with normalized Gram operator $C_\phi$, the prediction residual $e_t := f_t - g$ obeys the linear differential equation:
$$\dot e_t = -C_\phi\, e_t \quad \Longrightarrow \quad e_t = e^{-t C_\phi}\, e_0.$$
In the eigenvector basis $C_\phi e_j = \lambda_j e_j$, each mode decays independently as $\langle e_t, e_j\rangle = e^{-\lambda_j t}\langle e_0, e_j\rangle$. Reducing error on mode $j$ to fraction $\epsilon$ takes time
$$t_\epsilon = \frac{\log(1/\epsilon)}{\lambda_j}.$$
So $\lambda_1 = 10$ vs. $\lambda_2 = 0.01$ is a literal **$1{,}000\times$ training-time gap**. When internal weights also train (true feature learning), the operator evolves as $\dot e_t = -J_t J_t^* e_t$, letting networks escape fixed-kernel limits — and also creating nonlinear saddles.

##### 2. The SwiGLU Partial-Parent Binding Leap
For $X \sim \mathcal{N}(0, I_d)$, target $g(X) = H_3(w_*^\top X)$, and a unit-norm SwiGLU neuron $B_{u,v}(X) = (u^\top X)\operatorname{SiLU}(v^\top X)$ with parent alignment $\alpha = u^\top w_*$, gate alignment $z = v^\top w_*$, and cross-overlap $h = u^\top v$, exact Gaussian integration yields:
$$\mathcal{C}(u, v) = \mathbb{E}\bigl[g(X)\,B_{u,v}(X)\bigr] = 3 c_2 \alpha z^2 + D_\sigma h z^3,$$
where for SiLU, $c_2 \approx 0.350845$ and $D_\sigma \approx -0.185206$.

Evaluate the negative-correlation loss $\mathcal{J}(v) = -\mathcal{C}(u, v)$ moving away from an orthogonal start ($z = 0$) along $v(t) = v_0 \cos t + w_* \sin t$:
- **Without a parent ($\alpha = 0$):** $\mathcal{J}(v(t)) = -D_\sigma h t^3 + O(t^4)$ — both first and second derivatives vanish at $t = 0$, trapping gradient descent on a flat **cubic saddle** with polynomial escape time $\Theta(z_0^{-1})$.
- **With ANY imperfect parent ($\alpha > 0$):** the second derivative immediately turns strictly negative:
  $$\left.\frac{d^2}{dt^2}\mathcal{J}(v(t))\right|_{t=0} = -6 c_2 \alpha < 0!$$
  Escape time drops from polynomial $\Theta(z_0^{-1})$ to logarithmic $T(z_0 \to z_1) = \frac{1}{6 c_2 \alpha}\log(z_1/z_0) + O(1)$. At $\alpha = 0.7$, $-6 c_2(0.7) = -1.473551$ and $T(10^{-3}\to 0.1) = 3.125$; our preregistered $d = 64$ experiment (`PARITY-DYN-02`) measured curvature **`-1.473551`** (error `7.5e-9`) and **`128/128`** escapes at median time **`3.16`** vs. **`0/128`** at $\alpha = 0$.

#### When This Works — and Where It Breaks
- **Strengths:** Explains concretely why multiplicative gating (SwiGLU/GEGLU) accelerates hierarchical compositional learning without invoking mystique.
- **Limitations & Failure Boundaries (Fidelity Debt):** Chaining $k - 1$ imperfect parents with alignments $\alpha_1, \dots, \alpha_{k-1} \in (0, 1)$ yields effective signal $\alpha_{\mathrm{eff}} = \prod_{j=1}^{k-1}\alpha_j$ and sample complexity scaling as $\alpha_{\mathrm{eff}}^{-2}$. If each rung aligns at $0.5$, a 10-step chain loses $4^9 = 262{,}144\times$ in signal power! For unstructured $k$-way parity with no intermediate lower-order signals, the exponential Correlational Statistical Query (CSQ) wall remains unbroken.

#### Practitioner Checklist & Next Bridge
- **Separate *representability* (Part III) from *learning speed* (Part IV).** An activation can represent a function and still take infeasible steps to learn it.
- **Verify whether intermediate parent signals exist before adding multiplicative depth.**
- *Next:* Even when two signals are both learnable, they **compete** during gradient descent — and a fast shortcut can silently starve the true mechanism.

---

## Chapter 13 — When Learning One Pattern Prevents Learning Another
### *Riccati Mode Starvation, Coverage vs. Weight Decay, Environment Agreement, and the `ShiftDepth` Shortcut Catch*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide neural network fits the training set cleanly — even achieving 100% validation accuracy — yet collapses to 0% under a slight change in task depth or deployment environment.
> - **Hidden Cause:** Feature learning obeys logistic Riccati competition that polynomially starves weaker modes; ordinary weight decay kills weak signals outright; and fast shortcuts hijack training whenever benchmark splits share a subtle positional or environmental correlation.
> - **Core Law (Riccati Starvation & Environment Agreement):** When strong mode $\alpha_1$ reaches half-saturation, weak mode $\alpha_2$ is starved to $c_0^{1-\alpha_2/\alpha_1}$; penalizing inter-environment residual-gradient variance against unit-normalized shortcuts lifts acquisition rate to $C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e)$.
> - **5-Minute Check:** Always include an equal-parameter baseline AND a depth/environment-shifted control (`ShiftDepth`) before celebrating 100% benchmark accuracy.

#### Opening Failure & Intuition

Suppose you train a 256-neuron network from perfectly isotropic random weights on a task with two genuine signals: strong $\alpha_1 = 1.0$ and weaker $\alpha_2 = 0.2$. Surely 256 neurons keep ample capacity on $\alpha_2$? **Wrong:** by the time $\alpha_1$ is half-learned, gradient flow has starved $\alpha_2$ toward zero.

Even more vividly, consider a real bug we caught in our own Stage 2 looped-Transformer benchmark (`Qwen/Qwen3-4B` register-tracking pilot, 2026):
- In **v1** of our synthetic multi-hop register-tracking generator, both a looped model (`G3`) and an equal-parameter nonrecurrent control (`B3`) shot straight to **`100.0%` accuracy** on in-distribution validation (`confirm_id`) AND **`100.0%` accuracy** on a reformatted prompt (`shifted_format`)!
- Yet on the preregistered **`shifted_depth`** split (changing hop count from $5 \to 7$), **BOTH models collapsed to `0.0%`!!**
- Why? One subtle line in the data generator (`chain_vars = [vars_used[i % n_vars] ...]`) caused the target variable to inherit the *first printed digit* whenever `hops < n_vars`, and always overwrite it when `hops == n_vars`. Both networks ignored the 5-step register updates completely and memorized the 1-hop positional shortcut! Without our equal-parameter `B3` control and `ShiftDepth` anti-shortcut gate, a naive evaluation would have reported a spurious `100%` breakthrough.

#### Exact Mathematics Built From Basics

##### 1. The Learned-Cut Riccati Equation & Mode Starvation
Fitting a centered quadratic teacher $Y = (X^\top D X - \operatorname{tr} D)/\sqrt{2}$ ($X \sim \mathcal{N}(0, I_d)$, eigenvalues $\alpha_1 > \alpha_2 > \dots > 0$) with learned feature Gram $C(t) = W(t)^\top W(t)$ under MSE gradient flow yields the exact matrix Riccati ODE (scalar logistic growth on each eigenmode from $C(0) = c_0 I$):
$$\dot C = D C + C D - 2 C^2 \quad \Longleftrightarrow \quad \dot c_j = 2\alpha_j c_j - 2 c_j^2, \qquad c_j(t) = \frac{\alpha_j c_0}{c_0 + (\alpha_j - c_0)e^{-2\alpha_j t}}.$$
At time $T_1 = \frac{1}{2\alpha_1}\log((\alpha_1 - c_0)/c_0)$ when dominant mode $\alpha_1$ reaches half-saturation ($c_1(T_1) = \alpha_1/2$), weaker mode $\alpha_2$ sits at:
$$c_2(T_1) \;\approx\; c_0^{\,1 - \alpha_2/\alpha_1} \;\xrightarrow{c_0 \downarrow 0}\; 0!$$
Now compare two regularizers:
- **Ordinary weight decay** $\frac{\lambda}{2}\|W\|_F^2$ shifts every growth rate to $\alpha_j - \lambda$ — **permanently killing** every genuine mode with $\alpha_j \le \lambda$.
- **Coverage regularization** $\frac{\gamma}{4}\|C - \tau I\|_F^2$ produces steady state $C_\infty = \frac{D + \gamma\tau I}{1 + \gamma}$, guaranteeing a strict measurement floor $\lambda_{\min}(C_\infty) \ge \frac{\gamma\tau}{1 + \gamma} > 0$ in every direction!

##### 2. Shortcut Starvation & Unit-Normalized Environment Agreement
Suppose a fast linear shortcut $S$ correlates with true invariant feature $G$ at level $\rho_e$ inside environment $e \in \mathcal{E}$. In one environment, the shortcut starves the invariant feature by $(1 - \rho^2)$: as $|\rho| \to 1$, capture time explodes as $\Theta\bigl(\frac{1}{\epsilon(1-\rho^2)}\bigr)$.

When training spans multiple environments with *same-sign* varying correlations — e.g., $\rho_1 = +0.995$ and $\rho_2 = +0.85$ (so environment reweighting cannot cancel them!) — normalize the shortcut per environment via $P_i := S_i / \widehat{\mathbb{E}}_{e(i)}[S^2]$ so $\frac{1}{n_e}\sum_{i \in e} P_i S_i = 1$ identically in every environment, and penalize inter-environment variance of $g_e := \frac{1}{n_e}\sum_{i \in e} P_i r_{\theta, i}$:
$$\mathcal{J}(\theta) = \frac{1}{2}\sum_e \omega_e \mathbb{E}_e[r_\theta^2] + \frac{\lambda}{2}\operatorname{Var}_\omega(g_e) \quad \Longrightarrow \quad C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e).$$
In our preregistered benchmark `SHORTCUT-CAP-03B` ($\rho = +0.995, +0.85$), both pooled ERM and balanced ERM stalled at shifted MSE **`3.7704`**, while unit-normalized environment agreement slashed shifted MSE **`28,498×`** to **`0.000132`** (`cos = 0.99999`).

#### When This Works — and Where It Breaks
- **Strengths:** Explains both *why* weak features vanish under gradient descent and *how* multi-environment gradient variance breaks same-sign shortcuts without discarding data.
- **Limitations & Failure Boundaries:** (1) **Observational identifiability ceiling:** If a shortcut's correlation $\rho_e$ is *identical* across every training environment ($\operatorname{Var}_\omega(\rho_e) = 0$) and only shifts at deployment, **no purely observational method can detect it.** (2) Overshooting the coupled-Hessian step-size ceiling destabilizes environment-variance penalties.

#### Practitioner Checklist & Next Bridge
- **Never trust an in-distribution 100% score without a symmetry/depth-shifted control (`ShiftDepth`) and an equal-parameter baseline.**
- **Use coverage regularization instead of heavy weight decay when weak secondary features matter.**
- *Next:* Once a model passes your first sanity checks, how do you run an airtight statistical and numerical audit so you never ship a false discovery? Chapter 14 is our Experimental Hygiene Checkpoint.

---

## Chapter 14 — How to Know Whether a Hidden Signal Is Real
### *Empirical Whitening, Dense-Signal Floors, the Four-Certificate Gate, Denominator Traps, and BF16 Precision Audits*

> **Badges:** `[PROVED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

> **TL;DR — Diagnostic Card**
> - **Symptom:** A freshly discovered feature or causal-intervention metric shows an exciting effect ($p < 10^{-6}$ or a large interaction term), yet fails to replicate in deployment or vanishes under higher precision.
> - **Hidden Cause:** Four silent traps ruin real ML studies: (1) post-selection / row-splitting leakage, (2) forced low-rank distillation destroying dense signals, (3) miscounted effective sample denominators, and (4) low-precision floating-point (`BF16`) ULP floors faking causal interactions.
> - **Core Law (Four-Certificate Gate):** Do ALL adaptive search, whitening, and distillation strictly inside an entity-split Discovery partition; freeze candidates (keeping undistilled dense models eligible!); certify strictly on independent Confirmation + Shifted Deployment splits with precision-floor controls.
> - **5-Minute Check:** Split at the entity level, log exact scored-position denominators, and rerun any small mechanistic perturbation in FP32 to verify it sits comfortably above 1 ULP.

#### Opening Failure & Intuition

Four real illusions — every single one caught directly in our own preregistered audits — show how easily smart engineers fool themselves:

1. **Row-splitting instead of entity-splitting (`40.6×` illusion):** Splitting child transactions instead of parent customers on pure noise (`REL-PARENT-06`) produced a fake validation MSE of **`0.0246`** vs. true unseen-parent MSE **`1.000`**!
2. **Mandatory low-rank distillation (`95%` signal loss):** On a genuinely *dense* isotropic quadratic signal $Y = (\|Z\|^2 - d)/\sqrt{2d}$ ($d = 40$, `NEURAL-DISTILL-04`), Eckart–Young proves **every rank-$r$ distilled formula loses at least $1 - r/d$ variance**: forcing rank-2 distillation crashed $R^2$ from **`0.9974 → 0.0478`**, throwing away a real discovery!
3. **The Wrong-Denominator Trap (`2,040` vs. `4,096`):** In our early GGUF calibration probes, nominal calibration logs reported `4,096` input tokens across 8 windows of length 512. Auditing exact top-1 agreement fractions (`1797/2040 = 88.088%`, `1821/2040 = 89.265%`) revealed that `llama-perplexity` scored only the second half of each window: **`8 × 255 = 2,040` scored positions** — meaning `P99` KL was controlled by just **~20 extreme tokens** across only **8 independent context windows**!
4. **The `BF16` Sub-ULP Precision Illusion (`~450×`–`~890×` fake signal!):** During our 3-way factorial causal-cut experiment on `Qwen/Qwen3.8-27B` (`EXT-13`), evaluating a small single-token perturbation ($\sim 0.004$/element) across a `104 × 5120` suffix in raw `BF16` — where 1 ULP near unity is **`~0.0078125`** — caused cuBLAS GEMM tiling differences alone to produce `‖mlp_u - mlp_s‖ = 0.677` on identical inputs! That noise spuriously inflated our sanity gate (`Gate 3 = 1.34`) and faked a massive non-additive interaction (`I = 1.34`). Switching the 4-layer measured core to **FP32** (keeping exact BF16 prefix states) immediately dropped `Gate 3` **`~450×`** on `M_9` (`1.34 → 0.0030`) and **`~890×`** on `M_8` (`1.34 → 0.0015`), and collapsed the fake interaction to `8.3 × 10⁻⁶`!

#### Exact Mathematics Built From Basics

##### The Four-Certificate Discovery Protocol
To certify any hidden-information discovery with **zero post-selection penalty** (`Theorem 4.4`), separate exploration from confirmation cleanly:

1. **Quarantine at the True Deployment Unit BEFORE Looking:** Partition entities (customers, documents, subjects — NEVER child rows!) into **Discovery**, **Confirmation** (multi-environment), and **Untouched Shifted Deployment**.
2. **Search Freely Inside Discovery Only:** Run arbitrary nonconvex training, Discovery-only empirical whitening $\widehat W = \widehat\Sigma^{-1/2}$ (removing covariance conditioning dependence), cross-fitted baseline subtraction $Y - F(B)$ (second-order product bias $\le \|F - f_0\|_2 \|H - h_0\|_2$), and symbolic distillation. Freeze a small slate of $Q$ candidates — **keeping both distilled probes AND undistilled neural models eligible** so dense signals survive!
3. **Audit Frozen Candidates Across Four Independent Gates:**
   - **Gate I (Matched-Baseline Novelty):** Test residual prediction on matched-baseline pairs ($B_1 = B_2$, where baseline underfitting cancels identically).
   - **Gate II (Directional Concordance):** Exact Clopper–Pearson lower confidence bound on paired ordering above 50%, Bonferroni-adjusted over $Q$ frozen candidates.
   - **Gate III (Cross-Environment Stability):** Confirm consistent direction across distinct environments.
   - **Gate IV (Untouched Shifted Utility):** Verify practical gain on the locked shifted split. Across `666` Clopper–Pearson endpoints in our validation suite, this protocol certified real signals (`51/51` exact, `46/46` empirical, vetoing `dense-Q/rank2` at `LCB = 0.495 < 0.50` while passing `dense-Q/full` at $R^2 = 0.9974$) and passed **`0/18`** pure-null controls!

##### Reporting Hygiene Standards (Applied Throughout Parts V–VI)
- Always log the **exact scored-position denominator** and independent clustering unit (e.g., sequences, not tokens) for bootstrap confidence intervals.
- Always name the **exact paired statistical test** (e.g., exact two-sided binomial sign test vs. Wilcoxon signed-rank test) alongside discordant win/loss counts.
- Once a locked confirmation split has been inspected and used to motivate a new hypothesis or algorithm version, **retire it as a historical certification suite** — never treat post-inspection tuning on the same split as fresh preregistered confirmation.

#### When This Works — and Where It Breaks
- **Strengths:** Completely eliminates p-hacking, entity leakage, low-rank blind spots, and sub-ULP numerical mirages.
- **Limitations & Failure Boundaries:** (1) Strict sample splitting reduces training data available to Discovery; on tiny datasets ($N < 200$), cross-fitting helps estimation but cannot manufacture independent confirmation environments. (2) A passed statistical gate ($p < 0.05$) proves stability on the *tested* distribution, never universal generalization beyond it.

#### Practitioner Checklist & Next Bridge
- **Split at the entity/document level; log exact scored denominators; name every paired test.**
- **Add a zero-perturbation precision control (`Gate 3`) whenever measuring small mechanistic effects in `BF16`/`FP16`.**
- *Next:* Armed with Part IV's experimental hygiene, we pivot in **Part V** from *finding* hidden information to **reshaping and compressing trained neural networks** — uncovering hidden coordinate symmetries, the `0.0004%` attention-sink quantization trap, and what happens when a Transformer loops over its own weights.

---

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


> *Figure 17.1 — The `0.0004%` Attention-Sink Disaster & Rescue: unweighted Hessian `H_0` drops final attention output `0.9849 -> 0.0004`, while trace-normalized `H_sink` restores `0.9885` with zero extra calibration tokens.* *(Interactive SVG rendered in the web edition.)*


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


> *Figure 18.1 — Looped Computation: Coherent Perturbation Resonance (`R_4 = 3.2 -> 0.0` via equal-index paired codebooks) and Finite Optimal Depth `T*(sigma)` even as observability `sigma_min(O_T)` strictly rises.* *(Interactive SVG rendered in the web edition.)*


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
- **Strengths:** Proves equal-storage paired quantization can beat tied quantization when cross-pass Jacobians are non-collinear and residual error aligns with differential directions (`D_\perp^\top r \neq 0`); establishes exact frozen-KV isolation (`U.L2-A`) and finite depth ceilings (`U.L4-B`).
- **Limitations & Failure Boundaries:** (1) Stage 3 `PQ4` tested `M_9 down_proj` (not full 64-layer deployment); coupled Schur `PQ4` won NLL (`-0.01153`) yet trailed on KL (`1.0019×`) due to 16-block calibration variance. (2) Stage 2 has NOT yet demonstrated multi-hop algorithmic reasoning surpassing conventional fine-tuning — that remains an open preregistered test (`ADCL`). (3) Distinguish index width (`4-bit`) from packed page payload (`4.000 bpw` Kraft) and total artifact bytes (`4.125 bpw` Track A).

#### Practitioner Checklist & Next Bridge
- **Audit coherent error ($\mathcal{R}_T$) before deploying quantized weight-tied loops**, and compare any multi-table scheme strictly at equal total serialized bytes against fitted tied codebooks (`TIED_FIT16`).
- **Always run an ablation gate (disabling the channel at test time) before claiming a recurrent sidecar drives task reasoning.**
- *Closing question leading into Part VI:* If repeated computation can reuse a frozen KV cache across depth passes (`+0.25%` PPL on `Qwen3.8-27B`!), **how much of the original KV cache actually needs to be stored in the first place?** Part VI delivers the complete answer — and the exact irreducible floor.

---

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


> *Figure 19.1 — Four-Axis KV-Cache Reduction vs. The Irreducible Floor: Smooth Moment Collapse (`R_g <= 8`, `120 -> 4` slots) vs. Tropical Needle Retention (`R_g > 8`, `32 -> 8` unbreakable `0.8648` RMS wall).* *(Interactive SVG rendered in the web edition.)*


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
Attention Matching fits mass multipliers $B = e^\beta$ and values $V'$ from calibration queries ($X\Theta \approx Y$). Whenever an unseen user question attends to a retained token unspanned by calibration queries ($u \in \ker X$), ordinary least squares or zero-centered ridge outputs **$P_{\ker X}\Theta_0 = 0$**, silently erasing retained tokens!

The 1-line fix shrinks toward the unmodified retained cache $\Theta_{\mathrm{prior}} = (\mathbf{1}, V_{\mathrm{sel}})$:
$$\widehat\Theta = \Theta_{\mathrm{prior}} + X^\top(X X^\top + \lambda I)^{-1}(Y - X\Theta_{\mathrm{prior}}) \quad \Longrightarrow \quad P_{\ker X}\widehat\Theta = P_{\ker X}\Theta_{\mathrm{prior}}!$$
On unseen queries, `PA-AM` falls back **identically** to unmodified Top-$k$ attention, runs `2.5×–3.9×` faster, eliminated `Pythia-160M`'s `228.9M` collapse (`9/9` wins on `WikiText-103/test`), and jumped `Qwen3-4B` `QuALITY 10× prefill` from **`35.20% → 57.54%`** (`+22.34 pp`, $p = 4.71 \times 10^{-6}$).

##### 2. Coupled Hierarchical Empirical Bayes + Deletion + Value-Freeze (`Q.5` & `exp_b2_del_vfreeze`)
On `Qwen3-4B` (`32Q:8KV` GQA + QK-Norm), giving each of the $G = 4$ query heads its own scalar bias $\beta^{(g)}$ costs just $4/(128 + 128) = \mathbf{1.56\%}$ slot overhead. Shrink each head toward the pooled shared estimate $\widehat B_{\mathrm{shared}}$ (not $0$ or $\mathbf{1}$!):
$$\widehat B^{(g)} = \widehat B_{\mathrm{shared}} + M^{(g)\top}\bigl(M^{(g)} M^{(g)\top} + \lambda_h I\bigr)^{-1}\bigl(\mathbf{1} - M^{(g)}\widehat B_{\mathrm{shared}}\bigr),$$
paired with gauge-invariant single-deletion needle selection and **frozen original values** $V_{\mathrm{sel}}$ (`eb_coupled_del_vfreeze`). On untouched `Qwen/Qwen3-4B` `WikiText-103/test`, this swept `#1` across every compression ratio:
- **`4×`:** PPL **`11.3444`** (beat `PA-AM` `23/24`, $p = 2.38\times 10^{-7}$; beat `TopK` `21/24`, $p = 5.33\times 10^{-5}$),
- **`8×`:** PPL **`11.5235`** (beat `PA-AM` `24/24`, $p = 1.19\times 10^{-7}$; beat `TopK` `21/24`, $p = 3.93\times 10^{-6}$),
- **`16×`:** PPL **`12.0751`** (beat `PA-AM` `21/24`, $p = 1.67\times 10^{-6}$; beat `TopK` `19/24`, $p = 5.33\times 10^{-5}$),
while raising `QuALITY 10× prefill` to **`59.22%`** (`106/179`).

##### 3. Axis III (`V–O` Rank & Key Protection) and Axis IV (Hybrid $3:1$ Recurrent Causal Cuts)
- **Channel Truncation & Asymmetric Quantization (`KV.U1f`, `Q.3b`, `Q.6`):** Using Chapter 15's `V–O` gauge, weighted SVD on $O\Sigma_h^{1/2}$ compresses stored value width $d_v \to r_v$ with exact MSE $\sum_{j>r_v}\sigma_j(O\Sigma_h^{1/2})^2$. Meanwhile key-value quantization obeys $\|F - \widehat F\|_2 \le D_V\tanh(\frac{1}{4}\operatorname{osc}_i(q^\top\Delta k_i + \Delta\log a_i)) + \sum_i \widehat p_i \|\Delta v_i\|_2$: because key errors sit *inside `exp`*, under `8×` compaction `k_proj / v_proj` sensitivity jumped from `3.25× → 9.26×` — **always protect keys at higher precision than values!**
- **Bounded-Logit Recurrent State (`KV.U1g++`) & Live Hybrid $3:1$ Causal-Cut Law (`EXT-13/14B`, `S.5`):** For bounded logits $|q^\top k_i| \le B$, degree-$m$ Taylor moments compress $L$ tokens into length-independent additive state (`1,000` tokens $\to$ `14` scalars, max error `4.52e-8` in FP64 with exact `KV.U1g++` envelope `3.4×–4.5×` tighter than generic bounds!). In real `Qwen/Qwen3.8-27B` (`3:1` GatedDeltaNet : FullAttn), our FP32-core 3-way factorial causal-cut dissection across `cut = 24` proved:
  - **Live `T = 1` (`long_suffix [64..127]`):** **`78–84%`** of long-range causal transport ALREADY flows additively through the $O(1)$-memory GatedDeltaNet recurrent matrices (`M_9`: $\phi_D = 0.839, \phi_K = 0.161, \phi_C = 0.000$; `M_8`: $\phi_D = 0.783, \phi_K = 0.215$).
  - **Frozen Full-Attn KV at `t = 2` (`EXT-14B`):** Shifts the causal cut cleanly to **`99.99% D / 0.00% K / 0.01% C`** (`Gate 3 max = 0.0027`, interaction `1.9e-5`), costing only **`+0.00247 nats` (`+0.25%` PPL)** across `T = 3` passes!

#### When This Works — and Where It Breaks
- **Strengths:** Stacks all four orthogonal axes — smooth collapse, prior-anchored/EB needle preservation, `V–O` channel compression, and $O(1)$ hybrid recurrent layers — cleanly without collapsing unseen queries.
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

# APPENDIX — MATHEMATICAL TOOLKIT, GRADUATE-TERM BRIDGE, LAB GUIDE & FORMAL REGISTRY

This reference appendix supports all 21 chapters so that a practitioner armed with linear algebra, calculus, probability, and statistics never hits an unexplained term or an unverified claim.

---

## Appendix A — Four-Prerequisite Toolkit & Book-Wide Notation Guard

### A.1 Core Four Prerequisites Used in Every Proof
1. **Linear Algebra:** Dot products, rank, nullspace $\ker(A)$, Moore–Penrose pseudoinverse $A^\dagger$, Singular Value Decomposition $A = U\Sigma V^\top$, orthogonal projection $P_S$, trace $\operatorname{Tr}$, determinant $\det$, positive semidefinite order $A \succeq B$, and $2 \times 2$ Schur elimination.
2. **Calculus:** Partial derivatives, chain rule, Taylor polynomials with remainder, integration by parts, finite differences $\Delta_h f(x) = f(x+h) - f(x)$, and scalar ordinary differential equations (logistic / Riccati flow).
3. **Probability:** Expectations, variance, covariance, correlation $R^2$, Gaussian and $\chi^2$ distributions, Cauchy–Schwarz inequality, total variation distance $\operatorname{TV}(p, q) = \frac{1}{2}\sum_i |p_i - q_i|$, and KL divergence $D_{\mathrm{KL}}(p \| q) = \sum_i p_i \log(p_i / q_i)$.
4. **Statistics:** Ordinary least squares, ridge regression (prior-anchored dual form), empirical Bayes shrinkage, Clopper–Pearson confidence intervals, Wilcoxon signed-rank and exact binomial sign tests, and sequence-clustered bootstrap.

### A.2 Book-Wide Notation Guard (Zero Symbol Collisions)
- **$H_{\mathrm{Sh}}(X)$, $H_{\mathrm{Sh}}(X \mid Y)$:** Shannon entropy / conditional entropy (Chapter 4).
- **$H_0, H_{\mathrm{sink}}, H_{\mathrm{reg}}$:** Activation covariance / curvature (Hessian) matrices (Chapters 16–17).
- **$P_{\mathrm{check}}$:** Binary parity-check matrix of a fault-tolerant probe code (Chapter 5).
- **$\mathcal{O}_\phi$ / $\mathcal{O}_T$:** Activation probe operator (Ch. 7–8) vs. $T$-step recurrent observability matrix (Ch. 18).
- **$I_{\mathrm{KL}} := 100(1 - K_{\mathrm{new}} / K_{\mathrm{ref}})$:** Signed relative KL improvement (positive = better; negative = loss increase).

---

## Appendix B — Graduate-Term Bridge Table (All 21 Chapters)

| Technical Term | Plain-English Translation | First Met |
|---|---|---|
| **Fiber** $M^{-1}(y)$ | Bucket of all distinct raw realities producing the exact same summary $y$. | Ch. 1 |
| **Quotient** $\mathcal{A}/E_M$ | The simplified world obtained by gluing every fiber into a single point. | Ch. 1, 8 |
| **Transportation cycle** | Alternating $+1, -1, +1, -1$ rectangle in a table that leaves all row/column sums untouched. | Ch. 2 |
| **Double centering** $P_I C P_J$ | Subtracting row means and column means to strip away purely additive effects. | Ch. 2, 18 |
| **Walsh basis** $\chi_S(X)$ | Orthogonal products of binary $\pm 1$ features exposing hidden interactions (XOR, parity). | Ch. 4, 11 |
| **Proximity-gap guarantee** | Theorem separating common structured agreement from bounded random-probe false positives. | Ch. 5 |
| **Hasse derivative** $D^{[j]}f$ | Coefficient of $T^j$ in $f(X+T)$ — agrees with $f^{(j)}/j!$ over $\mathbb{R}$, survives mod-2 arithmetic! | Ch. 5 |
| **Saturated core** $S_*$ | Bottleneck subset maximizing excess rows minus subspace dimension ($b(S) - \dim W(S)$). | Ch. 6 |
| **DIP** | *Dilation-Independent modulo Polynomials* — stretched copies $f(rs)$ never collapse to a polynomial. | Ch. 8 |
| **Euler–Cauchy module** | Finite-dimensional stretch space spanned by power/log-power curves $s^\lambda(\log s)^k$. | Ch. 8 |
| **Radon curvature transfer** | Twice integrating by parts: $\int \phi\,d\nu_w = \int H_w(s)\phi''(s)\,ds$. | Ch. 11 |
| **Hermite polynomials** $\operatorname{He}_k$ | Orthogonal polynomials under the standard normal bell curve. | Ch. 11 |
| **Riccati ODE** | Matrix differential equation $\dot C = DC + CD - 2C^2$ governing logistic feature competition. | Ch. 13 |
| **Gauge symmetry** | Coordinate change $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ preserving exact real-arithmetic output. | Ch. 15 |
| **Hankel singular values** $\sigma_j$ | Square roots of eigenvalues of $PQ$ — gauge-invariant importance of each internal channel. | Ch. 15 |
| **Schur complement** $S_j$ | Conditional variance $\operatorname{Var}(x_j \mid x_{>j})$ surviving optimal linear error compensation. | Ch. 16 |
| **Woodbury identity** | Exact fast inverse of block-diagonal plus rank-$r$ update $(D + UU^\top)^{-1}$. | Ch. 17 |
| **Kraft prefix code** | Variable-length binary code ($\sum 2^{-\ell_j} \le 1$) packing 4-bit pages at exact `4.000 bpw`. | Ch. 18 |
| **Krylov plateau** | Step where appending further powers $CA^T$ adds no new linearly independent rows to $\mathcal{O}_T$. | Ch. 18 |
| **Tropical limit** | Regime where Softmax collapses from smooth averaging to sharp `max` needle selection. | Ch. 19 |
| **Metric covering number** | Minimum number of $\epsilon$-balls needed to cover all possible query-response functions. | Ch. 21 |

---

## Appendix C — Executable Pure-Python / NumPy Lab Index

Every embedded Python snippet in this book is mechanically executed during build verification (`100% PASS`, deterministic seeds, pure Python stdlib + NumPy/SciPy, `< 1s` each):

| Lab | Chapter | What It Demonstrates Live |
|---|---|---|
| **Lab A** | Ch. 1 | Automatic First-Loss Breakpoint collision finder (`{(2, 1010, 1): [0, 1]}`) |
| **Lab B** | Ch. 2 | Double-centering attribution audit (`rank(P C P, tol=1e-10)` = `0` vs `1`) |
| **Lab C** | Ch. 5 | `[18,13,3]_2` (19 1-error patterns) & `[36,13,6]_2` (667 2-error patterns) fault-tolerant probe banks |
| **Lab D** | Ch. 6 | Gaussian surplus cliff ($r = 0$ Cauchy explosion vs. $r \ge 2$ finite variance) |
| **Lab E** | Ch. 11 | 3-point activation dominance (`1.0000` peaks) & 8-row cube (`ReLU 0`, `tanh` cubic, `SwiGLU` quadratic) |
| **Lab F** | Ch. 17 | The `0.0004%` attention-sink quantization disaster (`0.9849 → 0.0004`) & trace-normalized rescue (`0.9885`) |
| **Lab G** | Ch. 18 | 17-weight 16-level equal-index paired codebook (`T=0.5, R4=3.2 → P=0.0, R4=0.0`, 9 bytes) |
| **Lab H** | Ch. 18 | Monotone $\sigma_{\min}(\mathcal{O}_T)$ yet finite optimal depth $T^\star(\sigma) \in \{20, 12, 7, 4\}$ |
| **Lab I** | Ch. 21 | Smooth `120 → 4` virtual-slot collapse (`err = 0.001461`) vs. tropical `32 → 8` needle wall (`0.8648`) |

---

## Appendix D — Evidence Badges & Honest Seams Table

### D.1 Fixed Evidence Vocabulary
- **`[PROVED]`** — Complete mathematical argument under explicit stated hypotheses.
- **`[FORMALIZED]`** — Linked Lean 4.33 declaration built with `0` errors, `0` warnings, `0` `sorry`, strictly standard axioms (`[propext, Classical.choice, Quot.sound]`). *Never implies the surrounding empirical system satisfies the algebraic hypotheses!*
- **`[NUMERICALLY CHECKED]`** — Deterministic FP64 or exact integer test verified by automated script.
- **`[PREREGISTERED]`** — Hypotheses, splits, budgets, and kill-switches frozen before inspecting locked test data.
- **`[EMPIRICAL]`** — Observed result on real datasets or pretrained LLMs with named comparators and statistical tests.
- **`[COUNTEREXAMPLE]`** — Explicit construction refuting a tempting universal generalization.
- **`[FAILED GATE]`** — Prespecified success criterion NOT met — reported prominently alongside wins!
- **`[OPEN]`** — Unresolved mathematical or empirical question requiring future confirmation.

### D.2 Honest Cross-Domain Seams Table
| Property | Continuous Neural Approximation | Fault-Tolerant Coding | Randomized Structured Agreement |
|---|---|---|---|
| **State geometry** | Real vector spaces | Finite alphabets | Structured families over a specified field/domain |
| **Typical discrepancy** | Euclidean, KL, task margin | Hamming distance | Agreement or proximity event |
| **Failure mechanism** | Singular-value amplification / distortion | Intersecting corruption balls | Lack of a common structured explanation |
| **Recovery guarantee** | Usually approximate ($\varepsilon\|BA^\dagger\|_2$) | Exact ($d_T \ge 2t + s + 1$) | Probabilistic under explicit hypotheses |
| **What does NOT equate** | Singular values $\neq$ Hamming distance; small KL $\neq$ margin/coding cert; Hasse derivative $\neq$ Hessian; observable rank $\neq$ learned reasoning | — | — |

---

## Appendix E — Formal Theorem Index & Lean 4.33 Correspondence

| Family | Key Results | Primary Proof / Formalization Artifact | Scope Boundary Outside Lean |
|---|---|---|---|
| **`U.1–U.2` & `U.1-R/2-R/2-L`** | Fiber-kernel, First-Loss Breakpoint, Two-Fiber Sandwich, Linear Minimax $\varepsilon\|BA^\dagger\|_2$ | Companion monograph + `Filtered.lean` (`LocalSymmetry/gnomon-public`) | Continuous noise laws & empirical shift benchmarks |
| **`CODE.U1–U3`** | $d_T \ge 2t+s+1$, `[18,13,3]_2`, 2-error deletion equivalence, joint agreement, Hasse derivatives | `Signs.lean`, `Recovery.lean` (11 axiom-free decls), Lab C | Specialized finite-field proximity-gap research lives in separate archive |
| **`ACT.MASTER` I–III** | Parity decoupling, One-Sided Dilation Rigidity, gating pullback, deep ReLU ray wall, 3-pt identities | `Vor.Gnomon.ActivationStructure` (22 Lean 4.33 decls) + `Kernels.lean` (17 decls) | Finite ridge cancellation (`ACT.1a`), Euler–Cauchy ODE (`ACT.1c`), Radon (`ACT.3d`) proved on paper + FP64 |
| **`U.5–U.6`** | Saturated-core $q_*(b;\ell)$, Stable Dilworth `30→35→40`, Riccati ODE, SwiGLU leap, 4-Gate FWER | `Budget.lean`, `Price.lean`, `Superposition.lean` (17 decls) + empirical suite | Dynamic gradient-flow ODEs & empirical confirmation runs |
| **`U.7` & `Q.*`** | 2D Kron-GPTQ (`Q.2`), `GL_d` balancing (`Q.3/Q.8`), `Q.DISC-A`, `Q.2-SINK`, `Q.KL-FLIP`, `Q.RD` | `OperatorQuotientV2.lean` + `audit_round3.py` + `Qwen3-4B` v2.1 suite | Native discrete GGML codebooks & LLM benchmarks (incl. `IQ3_XXS` failed gate!) |
| **`L.*` & `U.L1–U.L4`** | Spherical decomposition, `L.4/Q.10` resonance, `U.L2` causal cut, `U.L3` 17-wt paired codebook, `U.L4` horizon | `RecurrentDepthTheorems.lean` (24), `RunStructure.lean` (18), `UniversalLooper` (49 decls = 91 total!) | Full-model multi-layer deployment & open `ADCL` capability experiment |
| **`KV.U1–KV.U2`** | `KV.U1-E`, sharp `KV.U1a+`/`MOM.3`/`KV.U1g++`, `PA-AM`, coupled EB, 4-axis composition, needle floors | `MomentMatchedAttention.lean` + `ActivationStructure.lean` + `Qwen3-4B`/`27B` suites | Natural-Context Low-Complexity Hypothesis remains `[OPEN / EMPIRICAL]` |
