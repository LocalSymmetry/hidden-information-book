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

## Part I Practice Problems & Worked Solutions
### *Fibers, Transportation Cycles, Distribution-Shift Paradoxes, and Temporal Binding*

Work through these four graded problems before advancing to Part II. Every calculation requires only elementary algebra, matrix multiplication, and basic probability — and every numerical answer is self-contained.

#### Problem 1.1 (★ Computation) — First-Loss Breakpoint & Exact Midpoint Floor

A fraud pipeline processes raw customer transaction logs through three stages:

- **Raw state $\mathcal{A}$:** Each customer has two transactions `(amount, risk_tier)`.
  - Customer $x_A$ (true risk score $T(x_A) = 80$): `($1,200, high_risk)` and `($200, low_risk)`.
  - Customer $x_B$ (true risk score $T(x_B) = 20$): `($200, high_risk)` and `($1,200, low_risk)`.
- **Stage $M_1$ (SQL rollup):** `GROUP BY customer_id` outputting `(n_txns, sum_amount, n_high_risk)`.
- **Stage $M_2$ (Feature scaling):** Standardizes each column of $M_1$ to zero mean and unit variance.
- **Stage $M_3$ (Model):** A 200-tree gradient booster trained on $M_2$ to minimize worst-case absolute error $|D(y) - T(x)|$.

**(a)** Compute $M_1(x_A)$ and $M_1(x_B)$ and identify the exact **First-Loss Breakpoint** $i_*$.  
**(b)** Apply Theorem 1.1 (`U.2-R`) to compute the **exact worst-case absolute error lower bound** on $\{x_A, x_B\}$ for *any* downstream decoder $D$, and find the unique constant prediction $\hat z^\star$ that attains this minimax floor.  
**(c)** Write a minimal one-line SQL aggregation expression added strictly *before* stage $i_*$ that makes the fiber target-pure and collapses worst-case error to `0`.

<details>
<summary><strong>Show Worked Solution (Problem 1.1)</strong></summary>

**(a) First-Loss Breakpoint:**  
At stage $M_1$, both customers collapse to the identical tuple:
$$M_1(x_A) = (2,\; 1400,\; 1) = M_1(x_B).$$
Because $T(x_A) = 80 \neq 20 = T(x_B)$, the pair $(x_A, x_B)$ is a collision witness of $M_1$ ($E_{M_1} \not\subseteq E_T$), whereas raw transactions separate them cleanly. Thus the First-Loss Breakpoint is **$i_* = M_1$** (no downstream scaler $M_2$ or model $M_3$ can undo it).

**(b) Exact Minimax Floor (`U.2-R`):**  
Because both states map to the same observation $y = (2, 1400, 1)$, any decoder $D$ must output a single number $\hat z = D(y)$ for both. By Theorem 1.1 (`U.2-R`):
$$\max\bigl(|\hat z - 80|,\; |\hat z - 20|\bigr) \;\ge\; \frac{1}{2}|T(x_A) - T(x_B)| = \frac{1}{2}|80 - 20| = \mathbf{30}.$$
Equality holds uniquely at the midpoint $\hat z^\star = \frac{80 + 20}{2} = \mathbf{50}$, where $|50 - 80| = |50 - 20| = 30$.

**(c) Upstream Schema Patch:**  
Add one pre-pooling interaction column inside the `GROUP BY` (strictly *before* discarding individual rows at $M_1$):
```sql
SUM(CASE WHEN risk_tier = 'high_risk' THEN amount ELSE 0 END) AS high_risk_amount
```
Now $M_1'(x_A) = (2, 1400, 1, \mathbf{1200})$ and $M_1'(x_B) = (2, 1400, 1, \mathbf{200})$, cleanly splitting the fiber and reducing worst-case error from `30` to `0`.
</details>


#### Problem 1.2 (★★ Whiteboard Proof) — Transportation Cycles & Double-Centering Rank

Let $P_m := I_m - \frac{1}{m}\mathbf{1}_m\mathbf{1}_m^\top$ denote the centering projection on $\mathbb{R}^m$, and consider the two $3 \times 3$ query matrices
$$C_1 = \begin{pmatrix} 5 & 7 & 10 \\ 8 & 10 & 13 \\ 4 & 6 & 9 \end{pmatrix}, \qquad C_2 = \begin{pmatrix} 5 & 7 & 10 \\ 8 & 10 & 13 \\ 4 & 6 & 12 \end{pmatrix}.$$

**(a)** *(Whiteboard proof, $\le 6$ lines)* Prove that for any $I \times J$ matrix $C$, $P_I C P_J = 0$ **if and only if** $C$ is purely additive: $C_{ij} = \alpha_i + \beta_j$ for some $\alpha \in \mathbb{R}^I$ and $\beta \in \mathbb{R}^J$.  
**(b)** Compute $P_3 C_1 P_3$ and $P_3 C_2 P_3$ explicitly, and determine $\operatorname{rank}(P_3 C_1 P_3)$ and $\operatorname{rank}(P_3 C_2 P_3)$ (together with the nonzero singular value of $P_3 C_2 P_3$).  
**(c)** Exhibit an explicit $3 \times 3$ transportation cycle $\Delta \neq 0$ with zero row sums and zero column sums ($\Delta \mathbf{1} = 0$, $\Delta^\top \mathbf{1} = 0$) such that $\langle C_1, \Delta \rangle = 0$ while $\langle C_2, \Delta \rangle = 3 \neq 0$, demonstrating directly why marginal rollups determine $\langle C_1, W\rangle$ uniquely but fail on $\langle C_2, W\rangle$.

<details>
<summary><strong>Show Worked Solution (Problem 1.2)</strong></summary>

**(a) Whiteboard Proof:**  
- *($\Leftarrow$)* If $C = \alpha \mathbf{1}_J^\top + \mathbf{1}_I \beta^\top$, then $P_I \mathbf{1}_I = 0$ and $\mathbf{1}_J^\top P_J = 0$, so
  $$P_I C P_J = (P_I \alpha)(\mathbf{1}_J^\top P_J) + (P_I \mathbf{1}_I)(\beta^\top P_J) = 0 + 0 = 0.$$
- *($\Rightarrow$)* Write $\bar c_{i\cdot} = \frac{1}{J}\sum_j C_{ij}$, $\bar c_{\cdot j} = \frac{1}{I}\sum_i C_{ij}$, and $\bar c_{\cdot\cdot} = \frac{1}{IJ}\sum_{i,j} C_{ij}$. Expanding $(P_I C P_J)_{ij} = C_{ij} - \bar c_{i\cdot} - \bar c_{\cdot j} + \bar c_{\cdot\cdot} = 0$ immediately gives $C_{ij} = \alpha_i + \beta_j$ with $\alpha_i := \bar c_{i\cdot} - \bar c_{\cdot\cdot}$ and $\beta_j := \bar c_{\cdot j}$. $\square$

**(b) Explicit Double-Centering:**  
For $C_1$, every entry equals $\alpha_i + \beta_j$ with $\alpha = (5, 8, 4)^\top$ and $\beta = (0, 2, 5)^\top$, so $P_3 C_1 P_3 = \mathbf{0}$ and **$\operatorname{rank}(P_3 C_1 P_3) = 0$**.  
For $C_2 = C_1 + 3 e_3 e_3^\top$, linearity gives:
$$P_3 C_2 P_3 = 3 (P_3 e_3)(P_3 e_3)^\top = 3 \begin{pmatrix} -1/3 \\ -1/3 \\ 2/3 \end{pmatrix}\begin{pmatrix} -1/3 & -1/3 & 2/3 \end{pmatrix} = \frac{1}{3}\begin{pmatrix} 1 & 1 & -2 \\ 1 & 1 & -2 \\ -2 & -2 & 4 \end{pmatrix}.$$
Since $P_3 C_2 P_3$ is a nonzero rank-1 outer product, **$\operatorname{rank}(P_3 C_2 P_3) = 1$** (one pre-pooling interaction binding suffices). Its single nonzero singular value is $3\|P_3 e_3\|_2^2 = 3 \cdot \frac{1 + 1 + 4}{9} = \mathbf{2}$.

**(c) Explicit Transportation Cycle Witness:**  
Take the corner cycle
$$\Delta = \begin{pmatrix} +1 & 0 & -1 \\ 0 & 0 & 0 \\ -1 & 0 & +1 \end{pmatrix}.$$
All row and column sums of $\Delta$ vanish, so replacing table $W$ by $W + t\Delta$ leaves every row and column marginal identical. Computing inner products:
$$\langle C_1, \Delta \rangle = 5 - 10 - 4 + 9 = \mathbf{0}, \qquad \langle C_2, \Delta \rangle = 5 - 10 - 4 + 12 = \mathbf{3} \neq 0.$$
Thus any marginal rollup is provably blind to $\langle C_2, W\rangle$ by arbitrary multiples of $3$.
</details>


#### Problem 1.3 (★★★ Debugging Clinic) — The Shift Paradox & Non-Gaussian Mean-Pooling Subtlety

A colleague claims two things: *(i) "Adding a feature that cuts clean MSE in half cannot hurt under shift as long as the feature stays positively correlated with the residual,"* and *(ii) "By Theorem 3.1, mean pooling always renders within-group differences statistically independent of the mean."* Refute **both** claims concretely:

**(a) Shifted Risk Degradation:** Suppose $Y = 2Z + \eta$ where $Z$ and $\eta$ are independent mean-zero variables with $\mathbb{E}[Z^2] = \mathbb{E}[\eta^2] = 1$. On clean training distribution $P$, we observe invariant feature $Z$ plus an extra feature $S = \eta + \xi$ ($\xi$ independent, $\mathbb{E}[\xi^2] = 1$).
1. Compute the clean MSE of the invariant predictor $f_0(Z) = 2Z$ and the full OLS predictor $f_1(Z, S) = 2Z + g(S)$.
2. Now evaluate **both** frozen predictors under a shifted test distribution $Q$ where $S = 0.2\,\eta + \xi_Q$ with $\mathbb{E}_Q[\xi_Q^2] = 1.96$ (note that $S$ is still *positively* correlated with $\eta$!). Using Theorem 3.2's exact criterion $\operatorname{MSE}_Q(f_1) - \operatorname{MSE}_Q(f_0) = \mathbb{E}_Q[g^2] - 2\mathbb{E}_Q[r_0 g]$, compute $\operatorname{MSE}_Q(f_1)$ and explain why $f_1$ loses to $f_0$.

**(b) Non-Gaussian Mean-Pooling Trap:** Let $X_1, X_2 \in \{0, 1\}$ be binary readings pooled to their mean $\bar X = (X_1 + X_2)/2$. Show that **Gaussian independence fails** ($\bar X$ deterministically reveals the magnitude $|X_1 - X_2|$!), yet prove that the signed order $T(X_1, X_2) = X_1 - X_2$ still suffers an exact fiber collision at $\bar X = \frac{1}{2}$.

<details>
<summary><strong>Show Worked Solution (Problem 1.3)</strong></summary>

**(a) Positive-Correlation Shift Collapse:**  
1. *On clean $P$:* For $f_0(Z) = 2Z$, the residual is $r_0 = Y - f_0(Z) = \eta$, giving $\operatorname{MSE}_P(f_0) = \mathbb{E}_P[\eta^2] = \mathbf{1.00}$.  
   Since $\mathbb{E}_P[S^2] = 1 + 1 = 2$ and $\mathbb{E}_P[\eta S] = 1$, OLS sets $g(S) = \frac{1}{2} S$, so $f_1(Z, S) = 2Z + \frac{1}{2}S$. Its clean MSE is
   $$\operatorname{MSE}_P(f_1) = \mathbb{E}_P\bigl[(\eta - \tfrac{1}{2}\eta - \tfrac{1}{2}\xi)^2\bigr] = \frac{1}{4}(1) + \frac{1}{4}(1) = \mathbf{0.50} \quad (\text{50\% clean reduction!}).$$
2. *Under shifted $Q$:* Here $\mathbb{E}_Q[S^2] = 0.2^2(1) + 1.96 = 2.00$, while $\mathbb{E}_Q[r_0 S] = \mathbb{E}_Q[\eta(0.2\eta + \xi_Q)] = 0.20$. Therefore:
   $$\mathbb{E}_Q[r_0 g] = \frac{1}{2}(0.20) = \mathbf{0.10}, \qquad \mathbb{E}_Q[g^2] = \frac{1}{4}(2.00) = \mathbf{0.50}.$$
   Because $2\mathbb{E}_Q[r_0 g] = 0.20 < 0.50 = \mathbb{E}_Q[g^2]$, Theorem 3.2 gives
   $$\operatorname{MSE}_Q(f_1) = 1.00 + 0.50 - 0.20 = \mathbf{1.30} \;>\; \mathbf{1.00} = \operatorname{MSE}_Q(f_0)!$$
   Even when $S$ remains positively correlated with the residual, over-trusting a weakened, noisier channel causes its prediction variance $\mathbb{E}_Q[g^2]$ to outweigh twice its surviving covariance!

**(b) Non-Gaussian Mean Pooling:**  
Enumerate all four binary pairs $(X_1, X_2)$:
- $\bar X = 0 \iff (0, 0) \implies |X_1 - X_2| = 0$;
- $\bar X = 1 \iff (1, 1) \implies |X_1 - X_2| = 0$;
- $\bar X = \frac{1}{2} \iff \{(0, 1), (1, 0)\} \implies |X_1 - X_2| = 1$.

Thus $\bar X$ predicts $|X_1 - X_2|$ with **100% accuracy** — refuting statistical independence outside the Gaussian hypothesis of Theorem 3.1. **However**, the fiber $\bar X^{-1}(\frac{1}{2}) = \{(0,1), (1,0)\}$ still contains both signed orders $X_1 - X_2 = -1$ and $X_1 - X_2 = +1$, so no post-pooling function of $\bar X$ can recover temporal order (worst-case absolute error $\ge 1$ by Theorem 1.1).
</details>


#### Problem 1.4 (★★★★ Systems Challenge) — Antisymmetric Temporal Binding $R_{\mathrm{ord}}$ & Typed `LEFT JOIN` Patch

Consider two 4-event transaction histories with identical unordered multisets of `(amount a_i, risk_flag b_i)`:

- **Sequence A** (timestamps $t = 1, 2, 3, 4$): `[(10, 0), (20, 1), (100, 0), (500, 1)]`
- **Sequence B** (exact time reversal): `[(500, 1), (100, 0), (20, 1), (10, 0)]`

Recall the antisymmetric temporal binding statistic $R_{\mathrm{ord}} := \sum_{t_i < t_j}(a_i b_j - a_j b_i)$.

**(a)** Compute $R_{\mathrm{ord}}(A)$ and $R_{\mathrm{ord}}(B)$ directly, and write the exact **$O(n)$ streaming prefix-sum algorithm** that computes $R_{\mathrm{ord}}$ in a single pass over timestamp-sorted events (verifying step-by-step that it gives the exact same value on Sequence A).  
**(b)** Prove in 3 lines that $R_{\mathrm{ord}}$ is strictly **invariant** to physical disk row order (nuisance $E_N$) while **negating** under exact time reversal ($t_i \mapsto -t_i$).  
**(c)** Suppose Sequence A's risk table is attached via a `LEFT JOIN` on `merchant_id`, where downstream analytics previously ran `COALESCE(risk_score, 0)`. Design a minimal **3-column typed projection** `(b_match, b_null_val, score_clean)` that makes all three distinct database states (`unmatched merchant`, `matched merchant with NULL score`, `matched merchant with score = 0`) mutually separable.

<details>
<summary><strong>Show Worked Solution (Problem 1.4)</strong></summary>

**(a) Exact Computation & $O(n)$ Streaming Prefix Sum:**  
Evaluating all $\binom{4}{2} = 6$ ordered pairs $(i < j)$ on Sequence A `[(10,0), (20,1), (100,0), (500,1)]`:
- $(1,2)$: $10\cdot 1 - 20\cdot 0 = +10$
- $(1,3)$: $10\cdot 0 - 100\cdot 0 = 0$
- $(1,4)$: $10\cdot 1 - 500\cdot 0 = +10$
- $(2,3)$: $20\cdot 0 - 100\cdot 1 = -100$
- $(2,4)$: $20\cdot 1 - 500\cdot 1 = -480$
- $(3,4)$: $100\cdot 1 - 500\cdot 0 = +100$

Summing gives **$R_{\mathrm{ord}}(A) = 10 + 0 + 10 - 100 - 480 + 100 = \mathbf{-460}$**, and by antisymmetry **$R_{\mathrm{ord}}(B) = \mathbf{+460}$**.

For **$O(n)$ streaming**, group terms by the later index $j$:
$$R_{\mathrm{ord}} = \sum_{j=1}^n \left[\left(\sum_{i < j} a_i\right) b_j - \left(\sum_{i < j} b_i\right) a_j\right] = \sum_{j=1}^n \bigl(S_a^{(j-1)} b_j - S_b^{(j-1)} a_j\bigr).$$
Tracing Sequence A in one pass (`sa = sb = total = 0`):
1. `(10, 0)`: `total += 0*0 - 0*10 = 0`; `sa = 10, sb = 0`
2. `(20, 1)`: `total += 10*1 - 0*20 = +10`; `sa = 30, sb = 1`
3. `(100, 0)`: `total += 30*0 - 1*100 = -100` (`total = -90`); `sa = 130, sb = 1`
4. `(500, 1)`: `total += 130*1 - 1*500 = -370` (`total = -460`); `sa = 630, sb = 2`.  
Exact match: **`-460`** in $O(n)$ time and $O(1)$ auxiliary memory!

**(b) Invariance & Time-Reversal Proof:**  
1. *Disk-order invariance:* The index set $\{(i, j) : t_i < t_j\}$ depends only on the event timestamps $t_i$, so any permutation of physical rows leaves the unordered set of pairs — hence the sum $R_{\mathrm{ord}}$ — identical.
2. *Time-reversal antisymmetry:* Replacing $t_i \mapsto -t_i$ reverses every inequality $t_i < t_j \leftrightarrow (-t_j) < (-t_i)$, swapping $(i, j)$ in every summand: $a_j b_i - a_i b_j = -(a_i b_j - a_j b_i)$, so $R_{\mathrm{ord}} \mapsto -R_{\mathrm{ord}}$. $\square$

**(c) Typed `LEFT JOIN` Projection:**  
Define from the joined right table `r`:
- `b_match = (r.merchant_id IS NOT NULL)` (1 if joined, 0 if unmatched),
- `b_null_val = (r.merchant_id IS NOT NULL AND r.risk_score IS NULL)` (1 if matched but value missing),
- `score_clean = COALESCE(r.risk_score, 0)`.

The three previously collapsed states now map to three disjoint tuples:
- Unmatched merchant $\mapsto (0, 0, 0)$,
- Matched with `NULL` score $\mapsto (1, 1, 0)$,
- Matched with literal `0` score $\mapsto (1, 0, 0)$.
</details>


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
> - **Hidden Cause:** Minimal measurements have Hamming distance $d_T = 1$ (overlapping error balls), and individual agreement does not guarantee *common-coordinate* agreement.
> - **Core Law (`CODE.U1` & `CODE.U2-A`):** Exact recovery under $s$ known erasures and $t$ arbitrary corruptions is possible **if and only if** target-distinct codewords satisfy $d_T \ge 2t + s + 1$; individual agreements $S_1, \dots, S_m$ guarantee only $|\bigcap_i S_i| \ge n - \sum_i (n - |S_i|)$.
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

## Part II Practice Problems & Worked Solutions
### *Private Bits, Fault-Tolerant Probes, Joint Agreement, Hasse Derivatives, and SVD Conditioning*

These four problems test the boundary between *discrete exact recovery* (Chapters 4–5) and *continuous noise conditioning* (Chapter 6).

#### Problem 2.1 (★ Computation) — Shannon vs. Hartley Supermodularity & Binary Walsh Expansion

**(a)** Consider the 3-row uniform universe $\Omega = \{(0, 0), (1, 0), (0, 1)\}$ with two binary columns $X_1, X_2$. Compute:
1. The Hartley max-fiber private capacities $c_{\mathrm{disc}}(\{1\})$, $c_{\mathrm{disc}}(\{2\})$, and $c_{\mathrm{disc}}(\{1, 2\})$, showing directly that **supermodularity fails** ($c_{\mathrm{disc}}(\{1,2\}) < c_{\mathrm{disc}}(\{1\}) + c_{\mathrm{disc}}(\{2\})$).
2. The Shannon conditional-entropy private bits $c_{\mathrm{Sh}}(\{1\}) = H(X_1, X_2 \mid X_2)$, $c_{\mathrm{Sh}}(\{2\}) = H(X_1, X_2 \mid X_1)$, and $c_{\mathrm{Sh}}(\{1, 2\}) = H(X_1, X_2)$, verifying that **supermodularity holds**!

**(b)** Let $X_1, X_2 \in \{-1, +1\}$ be independent uniform bits and let $f(X_1, X_2) = \mathbf{1}_{X_1 = +1,\, X_2 = +1}$ (binary AND). Compute all four Walsh coefficients $\hat f(\emptyset), \hat f(\{1\}), \hat f(\{2\}), \hat f(\{1,2\})$, verify Parseval's identity $\sum_S \hat f(S)^2 = \mathbb{E}[f^2]$, and compute the **exact fraction of $\operatorname{Var}(f)$** that *every* purely additive model $a_0 + a_1 X_1 + a_2 X_2$ must miss.

<details>
<summary><strong>Show Worked Solution (Problem 2.1)</strong></summary>

**(a) Hartley vs. Shannon on $\Omega = \{(0,0), (1,0), (0,1)\}$:**  
1. *Hartley max-fiber capacity* ($c_{\mathrm{disc}}(T) = \log_2 \max_w |F_{T^c}^{-1}(w)|$):
   - For $T = \{1\}$ ($T^c = \{2\}$): $X_2 = 0$ has fiber $\{(0,0),(1,0)\}$ of size $2$, and $X_2 = 1$ has fiber $\{(0,1)\}$ of size $1$. Thus $c_{\mathrm{disc}}(\{1\}) = \log_2 2 = \mathbf{1}$.
   - By symmetry, $c_{\mathrm{disc}}(\{2\}) = \log_2 2 = \mathbf{1}$.
   - For $T = \{1, 2\}$ ($T^c = \emptyset$): the single fiber is all of $\Omega$ of size $3$, so $c_{\mathrm{disc}}(\{1,2\}) = \log_2 3 \approx \mathbf{1.5850} < 1 + 1 = 2$ — **supermodularity fails!**
2. *Shannon private bits* ($c_{\mathrm{Sh}}(T) = H(X_1, X_2 \mid X_{T^c})$):
   - Given $X_2 = 0$ (probability $2/3$), $X_1$ is uniform on $\{0, 1\}$ ($1$ bit); given $X_2 = 1$ (probability $1/3$), $X_1 = 0$ deterministically ($0$ bits). Thus
     $$c_{\mathrm{Sh}}(\{1\}) = \frac{2}{3}(1) + \frac{1}{3}(0) = \frac{2}{3} \approx \mathbf{0.6667}, \qquad c_{\mathrm{Sh}}(\{2\}) = \frac{2}{3}.$$
   - Meanwhile $c_{\mathrm{Sh}}(\{1, 2\}) = \log_2 3 \approx \mathbf{1.5850} > \frac{2}{3} + \frac{2}{3} = \mathbf{1.3333}$ — **supermodularity holds strictly!**

**(b) Exact Walsh Expansion of Binary AND:**  
Averaging over the 4 equally likely points $\{(-1,-1), (-1,+1), (+1,-1), (+1,+1)\}$ where $f$ equals $(0, 0, 0, 1)$:
$$\hat f(\emptyset) = \frac{1}{4}, \quad \hat f(\{1\}) = \frac{1}{4}, \quad \hat f(\{2\}) = \frac{1}{4}, \quad \hat f(\{1,2\}) = \frac{1}{4},$$
i.e., $f(X_1, X_2) = \frac{1}{4}(1 + X_1 + X_2 + X_1 X_2)$.  
- *Parseval check:* $\sum_S \hat f(S)^2 = 4 \cdot \left(\frac{1}{4}\right)^2 = \frac{1}{4} = \mathbb{E}[f^2]$.  
- *Missed variance:* $\operatorname{Var}(f) = \mathbb{E}[f^2] - (\mathbb{E}[f])^2 = \frac{1}{4} - \frac{1}{16} = \frac{3}{16}$. Because the Walsh basis is orthonormal, the best additive model captures $\hat f(\{1\})^2 + \hat f(\{2\})^2 = \frac{2}{16}$ and misses $\hat f(\{1,2\})^2 = \frac{1}{16}$ — an irreducible **$\frac{1/16}{3/16} = \frac{1}{3} \approx \mathbf{33.33\%}$** of variance!
</details>


#### Problem 2.2 (★★ Whiteboard Proof) — Syndrome Decoding, `CODE.U1` Boundary & Mod-2 Hasse Derivatives

**(a)** Let $H \in \mathbb{F}_2^{3\times 7}$ be the Hamming `[7,4,3]_2` parity-check matrix whose $j$-th column ($j = 1, \dots, 7$) is the 3-bit binary representation of $j$ with least-significant bit on top:
$$H = \begin{pmatrix} 1 & 0 & 1 & 0 & 1 & 0 & 1 \\ 0 & 1 & 1 & 0 & 0 & 1 & 1 \\ 0 & 0 & 0 & 1 & 1 & 1 & 1 \end{pmatrix}.$$
You receive the corrupted 7-sensor vector $y = (1, 1, 0, 1, 0, 1, 1)^\top$. Compute the syndrome $s = H y \pmod 2$, pinpoint the corrupted sensor index $j_*$, and recover the unique clean codeword $\hat c$.

**(b)** *(Whiteboard proof, $\le 5$ lines)* Using Theorem 5.1 (`CODE.U1`), prove why a probe bank with target-relevant minimum distance $d_T = 4$ can exactly recover under $(t = 1\text{ corruption},\; s = 1\text{ known erasure})$ AND can *detect* up to $3$ corruptions, yet **cannot** uniquely recover under $t = 2$ unknown corruptions.

**(c)** Over $\mathbb{F}_2$, consider the polynomial $f(X) = X^4 + X^3 + X^2 + X$. Compute the ordinary calculus derivatives $f'(X)$ and $f''(X) \pmod 2$, and then compute all four factorial-free **Hasse derivatives** $D^{[1]}f, D^{[2]}f, D^{[3]}f, D^{[4]}f \pmod 2$ using $D^{[j]}f(X) = \sum_{i=j}^4 \binom{i}{j} a_i X^{i-j} \pmod 2$. Which term vanishes under *all three* of $D^{[1]}, D^{[2]}, D^{[3]}$ and is rescued only by $D^{[4]}$?

<details>
<summary><strong>Show Worked Solution (Problem 2.2)</strong></summary>

**(a) `[7,4,3]_2` Syndrome Decoding:**  
Multiply $H y \pmod 2$ by summing the columns where $y_j = 1$ (columns $1, 2, 4, 6, 7$):
- Row 1 (bit 0): $1 + 0 + 0 + 0 + 1 = 2 \equiv \mathbf{0} \pmod 2$
- Row 2 (bit 1): $0 + 1 + 0 + 1 + 1 = 3 \equiv \mathbf{1} \pmod 2$
- Row 3 (bit 2): $0 + 0 + 1 + 1 + 1 = 3 \equiv \mathbf{1} \pmod 2$

Thus $s = (0, 1, 1)^\top$, which equals $0\cdot 1 + 1\cdot 2 + 1\cdot 4 = \mathbf{6}$ (column 6!). Flipping bit 6 recovers the unique clean codeword **$\hat c = (1, 1, 0, 1, 0, 0, 1)^\top$** (verify: $H \hat c \equiv (0,0,0)^\top \pmod 2$).

**(b) Exact `CODE.U1` Boundary at $d_T = 4$:**  
1. *For $(t=1, s=1)$:* $2t + s + 1 = 2(1) + 1 + 1 = 4 \le d_T$, so deleting the $1$ erased coordinate leaves distance $\ge 3$, keeping all radius-1 corruption balls disjoint (exact recovery).
2. *3-error detection:* Changing $1, 2$, or $3$ coordinates of any valid codeword moves strictly less than $d_T = 4$, so it can never land on a target-distinct valid codeword.
3. *Failure at $t = 2$:* $2t + 1 = 5 > 4 = d_T$. Pick target-distinct $x, x'$ with $d_H(F(x), F(x')) = 4$; a hybrid vector matching $F(x)$ on $2$ of the $4$ differing coordinates and $F(x')$ on the other $2$ sits at distance $2$ from both, breaking unique recovery. $\square$

**(c) Ordinary vs. Hasse Derivatives over $\mathbb{F}_2$:**  
- *Ordinary derivatives mod 2:* $f'(X) = 4X^3 + 3X^2 + 2X + 1 \equiv \mathbf{X^2 + 1}$, and $f''(X) = 2X \equiv \mathbf{0}$ (every higher ordinary derivative is identically $0$ — completely blind to both $X^4$ and $X^2$!).
- *Factorial-free Hasse derivatives mod 2* (watch binomial parities carefully — $\binom{4}{2} = 6 \equiv 0 \pmod 2$!):
  - $D^{[1]}f(X) = \binom{4}{1}X^3 + \binom{3}{1}X^2 + \binom{2}{1}X + \binom{1}{1} \equiv \mathbf{X^2 + 1}$,
  - $D^{[2]}f(X) = \binom{4}{2}X^2 + \binom{3}{2}X + \binom{2}{2} \equiv 6X^2 + 3X + 1 \equiv \mathbf{X + 1}$,
  - $D^{[3]}f(X) = \binom{4}{3}X + \binom{3}{3} \equiv 4X + 1 \equiv \mathbf{1}$,
  - $D^{[4]}f(X) = \binom{4}{4} \equiv \mathbf{1}$.

Notice the sharp surprise: **$X^4$ vanishes under $D^{[1]}, D^{[2]}$, AND $D^{[3]}$** (because $\binom{4}{1} = 4, \binom{4}{2} = 6, \binom{4}{3} = 4$ are all even!), and is rescued strictly at $D^{[4]}f = 1$ — which is why characteristic-2 Hasse jets must retain higher orders!
</details>


#### Problem 2.3 (★★★ Debugging Clinic) — Active Mis-Correction & Marginal-vs-Joint Overlap

**(a) When Error Correction Actively Makes Things Worse:** Using the `[7,4,3]_2` code from Problem 2.2 ($d_{\min} = 3, t = 1$), start from the valid all-zero codeword $c = (0,0,0,0,0,0,0)^\top$ and suppose **two** sensors fail simultaneously at positions $1$ and $2$, yielding $y = (1,1,0,0,0,0,0)^\top$. Run the 1-error syndrome decoder on $y$. What codeword $\hat c$ does it output, how many bits are now wrong, and why did it emit **no error flag**?

**(b) Passing Every Individual Audit With 0% Joint Agreement:** Construct four explicit sensor agreement subsets $S_1, S_2, S_3, S_4 \subseteq \{1, 2, 3, 4\}$ such that **every single sensor passes `75%` of records** (`|S_i| = 3`), yet their joint intersection $\bigcap_{i=1}^4 S_i$ is **empty (`0%`)**, attaining `CODE.U2-A`'s union bound with equality. Then compute the minimum individual pass rate $p$ needed across $m = 10$ sensors to *guarantee* at least **`50%` joint agreement** from `CODE.U2-A` alone.

<details>
<summary><strong>Show Worked Solution (Problem 2.3)</strong></summary>

**(a) Silent Mis-Correction Above Radius $t = 1$:**  
Multiply $H y \pmod 2$ for $y = (1,1,0,0,0,0,0)^\top$:
$$s = \text{col}_1 + \text{col}_2 = \begin{pmatrix} 1 \\ 0 \\ 0 \end{pmatrix} + \begin{pmatrix} 0 \\ 1 \\ 0 \end{pmatrix} = \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix} \;\longleftrightarrow\; \text{position } \mathbf{3}!$$
The 1-error decoder dutifully flips coordinate $3$, outputting **$\hat c = (1, 1, 1, 0, 0, 0, 0)^\top$**. Because $H \hat c \equiv 0 \pmod 2$, $\hat c$ is a completely valid codeword — so the decoder raises **zero alarms** while actively turning a 2-bit corruption into a **3-bit wrong answer**! (Lesson: a perfect 1-error code like `[7,4,3]_2` packs the entire space with radius-1 balls, leaving no uncovered syndromes to detect 2-bit faults.)

**(b) Exact Joint-Overlap Construction & 10-Sensor Threshold:**  
Set $S_i := \{1, 2, 3, 4\} \setminus \{i\}$ for $i = 1, 2, 3, 4$:
$$S_1 = \{2,3,4\},\quad S_2 = \{1,3,4\},\quad S_3 = \{1,2,4\},\quad S_4 = \{1,2,3\}.$$
Each sensor passes $3/4 = \mathbf{75\%}$ of records, yet every record fails at least one sensor, so $|\bigcap_{i=1}^4 S_i| = \mathbf{0} = 4 - 4(4 - 3)$ (matching `CODE.U2-A` with equality!).  
For $m = 10$ sensors each passing fraction $p$ of $n$ records, `CODE.U2-A` guarantees:
$$\frac{1}{n}\left|\bigcap_{i=1}^{10} S_i\right| \;\ge\; 1 - 10(1 - p) \;\ge\; 0.50 \quad \Longleftrightarrow \quad 1 - p \le 0.05 \quad \Longleftrightarrow \quad p \;\ge\; \mathbf{95\%}!$$
</details>


#### Problem 2.4 (★★★★ Systems Challenge) — Target-Specific Conditioning `U.2-L`, Orthogonal Helper Miracle & Multi-Cut Budget

**(a) Global Condition Number vs. Target-Specific $\kappa(A, \ell)$:** Consider estimating $x = (x_1, x_2)^\top$ from $y = A x + \eta$ ($\|\eta\|_2 \le \varepsilon$) with $\epsilon = 10^{-3}$ and
$$A = \begin{pmatrix} 1 & 1 \\ 1 & 1 + \epsilon \end{pmatrix}.$$
1. Compute the target-specific noise amplification $\kappa(A, \ell) = \|(A^\top)^\dagger \ell\|_2$ (Theorem 6.1, `U.2-L`) for **two** unit targets: $\ell_1 = e_1 = (1, 0)^\top$ and $\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 1)^\top$. Why is $\kappa(A, \ell_{\mathrm{sum}}) < 1$ even though $\operatorname{cond}(A) \approx 4{,}002$?
2. **The Orthogonal Helper Miracle:** Now append ONE extra row $a_3^\top = (0, 1)$ — a sensor that measures **purely $x_2$** and has **zero inner product** with your target $\ell_1 = e_1$! Form $A_{\mathrm{new}} = \begin{pmatrix} 1 & 1 \\ 1 & 1+\epsilon \\ 0 & 1 \end{pmatrix}$, compute $\kappa(A_{\mathrm{new}}, e_1) = \sqrt{\bigl((A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1}\bigr)_{11}}$, and calculate the exact factor by which worst-case recovery error on $x_1$ drops!

**(b) Multi-Cut Surplus Budget (`U.5`):** A 4-family monitoring system has private dimensions $c(\{j\}) = 3$ for each family $j \in \{1, 2, 3, 4\}$ and must survive $s = 2$ adversarial row erasures. Using Stable Dilworth Truncation $N_s^{(p)} = \max_\pi \sum_{T \in \pi}(c(T) + s + \lfloor p \rfloor)$, compute the minimum total rows across the 4 singleton cuts for: (i) algebraic identifiability ($p = 0$), (ii) finite expected error ($p = 1$), and (iii) finite expected MSE ($p = 2$).

<details>
<summary><strong>Show Worked Solution (Problem 2.4)</strong></summary>

**(a) Target-Specific Conditioning & The Orthogonal Helper Miracle:**  
1. Since $A$ is square invertible with $A^{-1} = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon & -1 \\ -1 & 1 \end{pmatrix}$ and $(A^\top)^\dagger = A^{-\top}$:
   - For $\ell_1 = e_1$: $A^{-\top} e_1 = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon \\ -1 \end{pmatrix} = \begin{pmatrix} 1001 \\ -1000 \end{pmatrix}$, so
     $$\kappa(A, e_1) = \sqrt{1001^2 + 1000^2} \approx \mathbf{1{,}414.92}.$$
   - For $\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 1)^\top$: notice row 1 of $A$ is literally $(1, 1) = \sqrt{2}\,\ell_{\mathrm{sum}}^\top$, so $A^{-\top}\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 0)^\top$ and
     $$\kappa(A, \ell_{\mathrm{sum}}) = \frac{1}{\sqrt{2}} \approx \mathbf{0.7071} \quad (\text{2,000}\times\text{ calmer than }e_1!).$$
     Global $\operatorname{cond}(A) \approx 4{,}002$ describes the worst direction, not your specific target $\ell_{\mathrm{sum}}$!
2. *Appending the orthogonal helper $(0, 1)$:* Compute the normal matrix (letting $\epsilon \to 0$ first, then checking exact $\epsilon = 10^{-3}$):
   $$A_{\mathrm{new}}^\top A_{\mathrm{new}} \approx \begin{pmatrix} 2 & 2 \\ 2 & 3 \end{pmatrix} \;\Longrightarrow\; (A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1} \approx \frac{1}{2}\begin{pmatrix} 3 & -2 \\ -2 & 2 \end{pmatrix} = \begin{pmatrix} 1.5 & -1 \\ -1 & 1 \end{pmatrix}.$$
   Therefore $\kappa(A_{\mathrm{new}}, e_1) \approx \sqrt{1.5} \approx \mathbf{1.2247}$ (exact at $\epsilon = 10^{-3}$: **`1.2252`**) — a **$1{,}155\times$ reduction** in worst-case recovery error for $x_1$! Physically, rows 1–2 already measured $x_1 + x_2$ cleanly; measuring the "irrelevant" orthogonal nuisance $x_2$ pins down $x_2$ so you simply subtract it from $x_1 + x_2$ without dividing by $\epsilon$.

**(b) Multi-Cut Surplus Budgets:**  
Summing over the 4 disjoint singleton private cuts ($\sum_{j=1}^4 (3 + 2 + r) = 4(5 + r)$):
- Algebraic identifiability ($r = 0$): $4 \times 5 = \mathbf{20}$ rows ($\mathbb{E}[\kappa] = \infty$!).
- Finite expected error ($r = 1$): $4 \times 6 = \mathbf{24}$ rows ($\mathbb{E}[\kappa^2] = \infty$!).
- Finite expected MSE ($r = 2$): $4 \times 7 = \mathbf{28}$ rows (first stable operating point; piling all $+8$ rows into Family 1 alone would leave Families 2–4 stuck at $r = 0$!).
</details>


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

## Part III Practice Problems & Worked Solutions
### *Activation Classification (`ACT.1g+`), Gating Pullback, Heavy-Tail Reversals, and RMSNorm Amplification*

These four problems exercise the full General Activation Structure Theorem (`ACT.MASTER`, Chapters 7–11) — from zero-bias exact kernels to statistical reversals and differential geometry.

#### Problem 3.1 (★ Computation) — Rapid Classification via `ACT.1g+`

Using the parity decomposition $\phi^\pm(s) = \frac{1}{2}(\phi(s) \pm \phi(-s))$ and One-Sided Smooth-at-Zero Dilation Rigidity (`ACT.1g+`, Theorem 8.2), classify the **exact zero-bias kernel** of four activations not listed in the headline 4-row summary:

1. $\phi_1(s) = \operatorname{ReLU}(s)^2 = \max(0, s)^2$,
2. $\phi_2(s) = \log(1 + e^s) - \log 2$ (centered Softplus),
3. $\phi_3(s) = \operatorname{ELU}(s) = \begin{cases} s, & s \ge 0 \\ e^s - 1, & s < 0 \end{cases}$,
4. $\phi_4(s) = |s|^{1.5}\exp\!\bigl(\sin(2\pi\log_3 |s|)\bigr)$ (continuous log-periodic).

For each activation, state what survives in the even and odd channels, and for $\phi_1$ and $\phi_4$ write down an **explicit nonzero finite-support collision measure $c$** sitting in $\ker\mathcal{O}_\phi$.

<details>
<summary><strong>Show Worked Solution (Problem 3.1)</strong></summary>

1. **$\phi_1(s) = \operatorname{ReLU}(s)^2$ (Degree-2 Homogeneous):**
   - Even part: $\phi_1^+(s) = \frac{1}{2}s^2$ (pure degree-2 polynomial — sees only the global second moment $\sum c_i v_i v_i^\top = 0$).
   - Odd part: $\phi_1^-(s) = \frac{1}{2} s|s|$ (non-polynomial, positively homogeneous of degree 2 — collapses along each unoriented line $L$ to the single signed quadratic moment $\sum_{v \in L} c_v \operatorname{sign}_L(v)\|v\|^2 = 0$).
   - *Explicit collision:* Take $c(+v) = +4,\; c(+2v) = -1$ (or symmetrized $c(\pm v) = +4,\; c(\pm 2v) = -1$). Because $\phi_1(2s) = 4\phi_1(s)$ for all $s \in \mathbb{R}$, $4\phi_1(w^\top v) - \phi_1(2 w^\top v) \equiv \mathbf{0}$ for every weight vector $w$!

2. **$\phi_2(s) = \log(1 + e^s) - \log 2$ (Centered Softplus — Exact SiLU / GELU Class):**
   - Odd part: $\phi_2^-(s) = \frac{1}{2}\bigl(\log(1+e^s) - \log(1+e^{-s})\bigr) = \frac{1}{2}\log(e^s) = \mathbf{\frac{1}{2}s}$ (purely linear — sees ONLY the global dipole $\sum c_i v_i = 0$!).
   - Even part: $\phi_2^+(s) = \log\cosh(s/2) = \frac{s^2}{8} - \frac{s^4}{192} + \dots$ (smooth at $0^+$ with infinitely many nonzero Taylor terms). By `ACT.1g+`, $\phi_2^+$ has **DIP** — resolving every antipodal sum $P_v = c(v) + c(-v)$ at every radius individually! On 6 points $\{\pm v, \pm 2v, \pm 3v\}$, its probe matrix has exact rank **$4$** (3 radial antipodal sums + 1 global dipole).

3. **$\phi_3(s) = \operatorname{ELU}(s)$ (Both Channels DIP!):**
   - For $s > 0$: $\phi_3^+(s) = \frac{1}{2}(s + e^{-s} - 1) = \frac{s^2}{4} - \frac{s^3}{12} + \frac{s^4}{48} - \dots$ and $\phi_3^-(s) = \frac{1}{2}(s - e^{-s} + 1) = s - \frac{s^2}{4} + \frac{s^3}{12} - \dots$.
   - **Both** $\phi_3^+$ and $\phi_3^-$ are smooth at $0^+$ with infinitely many distinct nonzero powers of $s$! By `ACT.1g+`, **both channels have DIP**, forcing $P_v = 0$ AND $D_v = 0$, hence **$c(v) = 0$ for EVERY nonzero $v \neq 0$** (full rank `6` on $\{\pm v, \pm 2v, \pm 3v\}$!). Because $\phi_3(0) = 0$, zero-bias ELU is blind *only* to the origin mass $c(0)$.

4. **$\phi_4(s) = |s|^{1.5}\exp(\sin(2\pi\log_3 |s|))$ (Log-Periodic DIP Counterexample):**
   - Purely even ($\phi_4^- = 0$), continuous, with infinite-dimensional dilation span — yet NOT smooth at $0^+$, so `ACT.1g+` does not apply.
   - Because $\log_3|3s| = \log_3|s| + 1$ shifts $\sin$ by a full $2\pi$ period, $\phi_4(3s) = 3^{1.5}\phi_4(s) = 3\sqrt{3}\,\phi_4(s)$ identically!
   - *Explicit 2-point collision:* $c(v) = 3\sqrt{3},\; c(3v) = -1$ gives $3\sqrt{3}\,\phi_4(w^\top v) - \phi_4(3 w^\top v) \equiv \mathbf{0}$ for every $w \in \mathbb{R}^d$.
</details>


#### Problem 3.2 (★★ Whiteboard Proof) — SwiGLU Pullback & Deep Bias-Free ReLU Ray Wall

**(a)** *(Whiteboard proof, $\le 5$ lines)* Let $g_u(x) := u^\top x$ be a linear gate and $t : V \to \mathbb{R}$ any signal on a symmetric finite set $V$. Recall $P_v(h) := h(v) + h(-v)$ (antipodal sum) and $D_v(h) := h(v) - h(-v)$ (antipodal difference). Prove the **Gating Pullback Identities** (`ACT.2b`):
$$P_v(g_u \odot t) = (u^\top v)\,D_v(t), \qquad D_v(g_u \odot t) = (u^\top v)\,P_v(t),$$
and explain in one sentence why multiplying SiLU by a linear gate (SwiGLU) lets it detect odd antipodal signals that bare SiLU misses.

**(b)** *(Whiteboard proof, $\le 6$ lines)* Let $F(x) = W_L \operatorname{ReLU}(W_{L-1}\cdots \operatorname{ReLU}(W_1 x)\cdots)$ be an arbitrary **depth-$L$ bias-free ReLU network** of any width. Prove by induction on $L$ that $F(\lambda x) = \lambda F(x)$ for all $\lambda \ge 0$, and deduce that the 2-point measure $c(v) = +2,\; c(2v) = -1$ is permanently invisible to $F$ at every depth $L$ (`ACT.2f`).

<details>
<summary><strong>Show Worked Solution (Problem 3.2)</strong></summary>

**(a) Gating Pullback Proof:**  
Since $g_u(-v) = u^\top(-v) = -(u^\top v) = -g_u(v)$, direct substitution yields:
$$P_v(g_u \odot t) = (u^\top v)t(v) + (-u^\top v)t(-v) = (u^\top v)\bigl(t(v) - t(-v)\bigr) = (u^\top v)\,D_v(t),$$
$$D_v(g_u \odot t) = (u^\top v)t(v) - (-u^\top v)t(-v) = (u^\top v)\bigl(t(v) + t(-v)\bigr) = (u^\top v)\,P_v(t). \quad \square$$
*Consequence:* Bare SiLU's nonlinear DIP channel sees only antipodal sums $P_v$; multiplying by $g_u$ swaps $D_v \leftrightarrow P_v$ whenever $u^\top v \neq 0$, pulling radius-resolved antipodal differences cleanly into SiLU's visible even channel!

**(b) Deep Bias-Free ReLU Ray Wall Proof:**  
- *Base case ($L = 1$):* For any $\lambda \ge 0$, $\operatorname{ReLU}(\lambda s) = \max(0, \lambda s) = \lambda\max(0, s) = \lambda\operatorname{ReLU}(s)$ entrywise, so $F_1(\lambda x) = W_1(\lambda x) = \lambda F_1(x)$ (and $\operatorname{ReLU}(W_1 \lambda x) = \lambda \operatorname{ReLU}(W_1 x)$).
- *Inductive step:* If layer $L - 1$ satisfies $h_{L-1}(\lambda x) = \lambda h_{L-1}(x)$ for $\lambda \ge 0$, then
  $$F_L(\lambda x) = W_L \operatorname{ReLU}\bigl(h_{L-1}(\lambda x)\bigr) = W_L \operatorname{ReLU}\bigl(\lambda h_{L-1}(x)\bigr) = \lambda W_L \operatorname{ReLU}\bigl(h_{L-1}(x)\bigr) = \lambda F_L(x).$$
- *Collision:* Setting $\lambda = 2$ gives $F(2v) = 2 F(v)$, hence
  $$\sum_{x} c(x) F(x) = 2 F(v) - F(2v) = 2 F(v) - 2 F(v) = \mathbf{0}$$
  for *every* choice of weights, widths, and depth $L \ge 1$. $\square$
</details>


#### Problem 3.3 (★★★ Debugging Clinic) — When $\tanh$ Loses to ReLU & Fixed-Offset `sin(s + b)` Collapse

After reading Chapter 10's `199×` outlier dominance result, an engineer decides to replace **every** ReLU in their model with $\tanh$. Show quantitatively why no single activation dominates universally:

**(a) One-Sided Threshold Target on $\{-1, 0, +1\}$:** Let $X$ be uniform on $\{-1, 0, +1\}$ and let the target be $g(X) = \mathbf{1}_{X = +1} - \frac{1}{3}$ (zero mean). Compute the exact squared correlations $\rho^2(\operatorname{ReLU}(X), g(X))$ and $\rho^2(\tanh(X), g(X))$. Which activation wins?

**(b) Heavy-Tail Reversal:** Now let $X$ take values $\pm 1$ with probability $0.495$ each ($99\%$ bulk) and $\pm 100$ with probability $0.005$ each ($1\%$ outliers). Compute $\rho^2(\tanh(X), g(X))$ and $\rho^2(\operatorname{ReLU}(X), g(X))$ for **two** different targets on the *exact same* heavy-tailed input $X$:
1. The sign target $g_{\mathrm{sign}}(X) = \operatorname{sign}(X)$,
2. The magnitude target $g_{\mathrm{mag}}(X) = |X| - \mathbb{E}[|X|]$.

**(c) Fixed-Offset Periodic Rank Collapse (`ACT.3g`):** On the 7-point cube $\{0, \pm e_1, \pm e_2, \pm e_3\} \subset \mathbb{R}^3$, $\sin(w^\top x + 0.3)$ has full probe rank `7`. Explain why shifting the fixed offset to $b = \pi/2$ ($\sin(w^\top x + \pi/2)$) collapses rank from **`7 → 4`**.

<details>
<summary><strong>Show Worked Solution (Problem 3.3)</strong></summary>

**(a) One-Sided Target on $\{-1, 0, +1\}$:**  
The values across $(-1, 0, +1)$ are:
- $g(X) = (-\frac{1}{3}, -\frac{1}{3}, +\frac{2}{3})$,
- $\operatorname{ReLU}(X) = (0, 0, 1) = g(X) + \frac{1}{3}$ (an **exact affine transformation** of $g(X)$!), so **$\rho^2(\operatorname{ReLU}(X), g(X)) = \mathbf{1.000}$**!
- $\tanh(X) = (-t, 0, +t)$ with $t = \tanh(1) > 0$ (mean $0$, variance $\frac{2}{3}t^2$). Its covariance with $g$ is $\frac{1}{3}[(-t)(-\frac{1}{3}) + (+t)(\frac{2}{3})] = \frac{t}{3}$, and $\operatorname{Var}(g) = \frac{2}{9}$, so
  $$\rho^2(\tanh(X), g(X)) = \frac{(t/3)^2}{(2t^2/3)(2/9)} = \frac{1/9}{4/27} = \mathbf{\frac{3}{4} = 0.750}.$$
ReLU captures `100%` of variance while $\tanh$ caps out at `75%`!

**(b) Heavy-Tail Reversal:**  
1. *Sign target $g_{\mathrm{sign}}(X) = \operatorname{sign}(X)$ ($\operatorname{Var} = 1$):*
   - $\tanh(X)$ takes $\pm 0.7616$ (99%) and $\pm 1.0000$ (1%), giving **$\rho^2(\tanh, g_{\mathrm{sign}}) = \mathbf{0.9990}$**.
   - $\operatorname{ReLU}(X)$ has $\mathbb{E}[\operatorname{ReLU}] = 0.995$, $\operatorname{Var}(\operatorname{ReLU}) = 49.5050$, and $\operatorname{Cov}(\operatorname{ReLU}, g_{\mathrm{sign}}) = 0.995$, giving **$\rho^2(\operatorname{ReLU}, g_{\mathrm{sign}}) = \frac{0.995^2}{49.5050} = \mathbf{0.0200}$** — $\tanh$ beats ReLU by **`50.0×`** at $R = 100$ (and $\to \frac{1 - 0.005}{0.005} = \mathbf{199\times}$ as $R \to \infty$!).
2. *Magnitude target $g_{\mathrm{mag}}(X) = |X| - 1.99$ ($\operatorname{Var} = 97.0299$):*
   - Because $\tanh(X)$ is purely **odd** and $|X|$ is purely **even** under the symmetric distribution of $X$, $\mathbb{E}[\tanh(X)\cdot |X|] = 0$, so **$\rho^2(\tanh, g_{\mathrm{mag}}) = \mathbf{0.0000}$** (complete blindness!).
   - Meanwhile $\operatorname{ReLU}(X)$ carries the positive half of $|X|$ ($\operatorname{Cov} = 48.5150$), giving **$\rho^2(\operatorname{ReLU}, g_{\mathrm{mag}}) = \frac{48.5150^2}{49.5050 \times 97.0299} = \mathbf{0.4900}$**!  
   *Takeaway:* Bounded odd activations dominate on heavy-tailed sign targets, but ReLU wins infinitely on magnitude/even heavy-tailed targets. Match activation geometry to target geometry!

**(c) Fixed-Offset Collapse at $b = \pi/2$:**  
By the trig identity $\sin(s + \pi/2) = \cos(s)$, the shifted activation becomes **purely even**, killing its odd channel identically! On $\{0, \pm e_1, \pm e_2, \pm e_3\}$, all three antipodal differences $D_{e_1}, D_{e_2}, D_{e_3}$ fall into the kernel, leaving only the 4 even combinations ($c(0)$ and $P_{e_1}, P_{e_2}, P_{e_3}$) — collapsing rank from **`7 → 4`**.
</details>


#### Problem 3.4 (★★★★ Systems Challenge) — Exact RMSNorm Tangential Amplification & Radon Curvature Transfer

**(a) Exact RMSNorm Jacobian Calculation:** Let $N(k) := k / r(k)$ where $r(k) = \sqrt{\frac{1}{d}\|k\|_2^2 + \epsilon}$ is per-head RMSNorm in dimension $d = 4$ with $\epsilon = 10^{-6}$. Consider a low-norm attention-sink key vector $k = (0.1, 0, 0, 0)^\top$.
1. Compute $r(k)$ and write out the exact $4 \times 4$ Jacobian matrix $DN(k) = \frac{1}{r(k)}\!\left(I_4 - \frac{1}{d\, r(k)^2} k k^\top\right)$.
2. Evaluate the output norm $\|DN(k) h\|_2$ for a unit **tangential** perturbation $h_\perp = (0, 1, 0, 0)^\top$ and a unit **radial** perturbation $h_\parallel = (1, 0, 0, 0)^\top$. Compute the ratio $\|DN(k) h_\perp\|_2 / \|DN(k) h_\parallel\|_2$ and explain how this links Chapter 10 directly to Chapter 17's `0.0004%` attention-sink collapse.

**(b) Radon Curvature Transfer (`ACT.4a`):** Recall $\langle \phi(w^\top \cdot), g\rangle = \int_{-\infty}^\infty H_w(t)\,\phi''(t)\,dt$ for zero-mean, zero-first-moment targets $g$. Compute $\phi''(0)$ for both $\operatorname{SiLU}(t) = t/(1 + e^{-t})$ and $\operatorname{GELU}(t) = t\,\Phi(t)$ (where $\Phi$ is the standard normal CDF), and explain why smooth bell-shaped $\phi''(t)$ filters out high-frequency sharp discontinuities relative to ReLU's point mass $\phi''(t) = \delta_0$.

<details>
<summary><strong>Show Worked Solution (Problem 3.4)</strong></summary>

**(a) RMSNorm Jacobian at $k = (0.1, 0, 0, 0)^\top$:**  
1. First compute the RMS denominator:
   $$r(k) = \sqrt{\frac{0.1^2}{4} + 10^{-6}} = \sqrt{0.0025 + 0.000001} = \sqrt{0.002501} \approx \mathbf{0.050010}.$$
   Notice $\frac{k_1^2}{4 r(k)^2} = \frac{0.0025}{0.002501} \approx 0.999600$, so $1 - \frac{k_1^2}{4 r(k)^2} = \frac{\epsilon}{r(k)^2} = \frac{10^{-6}}{0.002501} \approx 0.00039984$. Thus $DN(k)$ is diagonal:
   $$DN(k) = \operatorname{diag}\!\left(\frac{\epsilon}{r(k)^3},\; \frac{1}{r(k)},\; \frac{1}{r(k)},\; \frac{1}{r(k)}\right) \approx \operatorname{diag}\bigl(\mathbf{0.007995},\; \mathbf{19.996},\; \mathbf{19.996},\; \mathbf{19.996}\bigr).$$
2. Evaluating both unit perturbations:
   - **Tangential $h_\perp = (0,1,0,0)^\top$:** $\|DN(k) h_\perp\|_2 = 1/r(k) \approx \mathbf{19.996\times}$ amplification!
   - **Radial $h_\parallel = (1,0,0,0)^\top$:** $\|DN(k) h_\parallel\|_2 = \epsilon / r(k)^3 \approx \mathbf{0.007995}$ (crushed near zero!).
   - **Ratio:** $19.996 / 0.007995 = 0.002501 / 10^{-6} = \mathbf{2{,}501\times}$!  
   *Bridge to Ch. 17:* Because an attention-sink key $k_0$ has tiny pre-norm RMS $r(k_0)$, it contributes almost nothing (`0.0004%`) to the unweighted input covariance $H_0$, yet **every** small tangential quantization error in $k_0$ gets multiplied by $1/r(k_0) \approx 20\times$ as it passes through per-head `k_norm`!

**(b) Curvature at Zero & Smooth Filtering:**  
- For $\operatorname{SiLU}(t) = t\sigma(t)$: $\operatorname{SiLU}'(t) = \sigma(t) + t\sigma'(t)$ and $\operatorname{SiLU}''(t) = 2\sigma'(t) + t\sigma''(t)$. At $t = 0$, $\sigma'(0) = \frac{1}{4}$, so **$\operatorname{SiLU}''(0) = 2(\frac{1}{4}) = \mathbf{0.5000}$**.
- For $\operatorname{GELU}(t) = t\Phi(t)$: $\operatorname{GELU}'(t) = \Phi(t) + t\varphi(t)$ and $\operatorname{GELU}''(t) = 2\varphi(t) - t^2\varphi(t)$ where $\varphi(0) = \frac{1}{\sqrt{2\pi}}$. Thus **$\operatorname{GELU}''(0) = \frac{2}{\sqrt{2\pi}} = \sqrt{\frac{2}{\pi}} \approx \mathbf{0.7979}$**.
- *Why smooth activations attenuate sharp jumps:* ReLU's curvature $\phi''(t) = \delta_0$ samples $H_w(0)$ pointwise (retaining all spatial frequencies), whereas SiLU and GELU convolve $H_w(t)$ against a smooth, rapidly decaying bell kernel $\phi''(t)$ whose Fourier transform decays exponentially — strongly damping high-frequency oscillations while preserving smooth low-order curvature.
</details>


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
   - **Gate II (Directional Concordance).** For independent Bernoulli comparisons sharing one success probability, require a one-sided Clopper–Pearson lower bound above 50%, adjusted for the frozen candidate count. For overlapping pairs use the independent entities and a justified randomization or clustered analysis. Define the treatment of ties in advance.
   - **Gate III (Cross-Environment Stability):** Confirm consistent direction across distinct environments.
   - **Gate IV (Untouched Shifted Utility):** Verify practical gain on the locked shifted split. Across `666` Clopper–Pearson endpoints in our validation suite, this protocol certified real signals (`51/51` exact, `46/46` empirical, vetoing `dense-Q/rank2` at `LCB = 0.495 < 0.50` while passing `dense-Q/full` at $R^2 = 0.9974$) and passed **`0/18`** pure-null controls!

##### Reporting Hygiene Standards (Applied Throughout Parts V–VI)
- Always log the **exact scored-position denominator** and independent clustering unit (e.g., sequences, not tokens) for bootstrap confidence intervals.
- Always name the **exact paired statistical test** (e.g., exact two-sided binomial sign test vs. Wilcoxon signed-rank test) alongside discordant win/loss counts.
- Once a locked confirmation split has been inspected and used to motivate a new hypothesis or algorithm version, **retire it as a historical certification suite** — never treat post-inspection tuning on the same split as fresh preregistered confirmation.

#### The answer disappeared. Did the distinction?

A student writes a 7. Yesterday the network answered **seven**. Today it answers **odd**. If we ask whether the mark was a 1 or a 7, can the network still tell us?

There are three experiments here. Read the answer the model volunteers. Keep its hidden state and fit a different reader. Finally, change the input while holding everything else fixed and follow the distinction through every route to the answer. The first experiment measures behavior, the second measures access, and the third can locate a loss.

##### Two features and a switch

Let $u,v$ be independent fair signs. The original log-odds are $1.2u+v$. Training now rewards $1.2u$. An encoder that sends $(u,v)$ to a reader with weights $(1.2,0)$ gives the same answer as an encoder that sends $(u,0)$ to a reader with weights $(1.2,1)$. Only the first can answer our old question about $v$.

**Why can training look like pruning?** With a positive target distribution $q$, the excess population loss of supervised fine-tuning (SFT) is $D_{\mathrm{KL}}(q\Vert p)$. In an idealized model of reinforcement learning from human feedback (RLHF), a positive reference policy $p_0$, reward $r$ and penalty $\beta>0$ give

$$
J(p)=\sum_i p_i r_i-\beta D_{\mathrm{KL}}(p\Vert p_0),\qquad
q_i=\frac{p_{0i}e^{r_i/\beta}}{\sum_j p_{0j}e^{r_j/\beta}}.
$$

Substitute $\log q_i$ to obtain $J(q)-J(p)=\beta D_{\mathrm{KL}}(p\Vert q)$. Choosing $r_i=\beta\log(q_i/p_{0i})$ makes the unrestricted optima coincide. A relative penalty of $5\beta$ cuts one answer's odds against another by a factor of about 148. An answer can virtually vanish from ordinary samples. Nothing in the calculation requires deleting a weight, and a reward favoring a rare answer can increase diversity. The comparison holds for distributions over a specified outcome set. Real feedback pipelines add reward estimation, sampling, and optimization effects. See [Rafailov et al., equations 4 and 5](https://arxiv.org/abs/2305.18290).

##### A prediction you can test before training

Make the encoder emit $av$ and the reader multiply by $b$. The new log-odds are $1.2u+abv$. Start two copies at $a=b=1$. In one, train the encoder four times more slowly than the reader. In the other, exchange the rates. **At which update will the predictions first differ?**

For simultaneous gradient descent in exact arithmetic, they never do. Write $g=ab$ and let $L$ be either excess loss above, with $\beta=1$. A step of size $h$ gives

$$
a^+=a-h\eta_a bL'(g),\qquad b^+=b-h\eta_b aL'(g).
$$

Swapping the factors and their rates swaps the next two factors. Induction preserves the product. This compares the two rate schedules within each objective.

The continuous-time limit explains where the signal goes. Differentiate $D=a^2/\eta_a-b^2/\eta_b$ to get $\dot D=0$. Also $\dot g=-(\eta_a b^2+\eta_b a^2)L'(g)$. For the supervised loss, each example contributes $v[\sigma(1.2u+gv)-\sigma(1.2u)]$ to $L'(g)$. For the policy loss it contributes $g\sigma'(1.2u+gv)$. Both have the sign of $g$. Starting from 1, the product decreases to zero since a nonzero limit would keep the speed bounded away from zero.

With $(\eta_a,\eta_b)=(1/4,1)$, $D=3$ and the limiting encoder amplitude is $\sqrt{3}/2$. Reverse the rates and the encoder tends to zero. The prediction histories agree, yet the two hidden signals tolerate very different amounts of noise. At a nonzero amplitude, even a tiny noiseless sign still carries the bit. The invariant describes gradient flow. Finite updates retain the swap symmetry but generally change $D$. This is a scalar application of [layer balance](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html).

##### A handwriting experiment with a failed prediction

We trained a 64-input network with 32 tanh units and ten digit logits. Then we distributed 98% of each training target uniformly over the five digits of the correct parity and the rest over the other five. In the frozen condition we updated only the output layer. To ask what survived, we fitted a fresh linear reader with an intercept to reproduce the old training logits from the adapted hidden states. No test labels entered that fit.

| Method | Parity accuracy | Parity log loss in nats | Raw digit accuracy | Digit accuracy after refit |
|---|---:|---:|---:|---:|
| Original model, group probabilities by parity | 98.91% | 0.030 | 97.82% | — |
| Full SFT | 91.29% | 0.207 | 36.35% | 78.64% |
| SFT with frozen hidden layer | 92.46% | 0.199 | 27.05% | 97.82% |

**What surprised us.** We predicted at least 80% median digit recovery after full tuning. Only two of ten seeds reached it. The old head itself scored 17.76% on the changed hidden states. Refitting recovered a great deal, yet left a gap. The frozen model gave the worst raw digit answers and the best recovery among the adapted models. Ranking hidden damage by the visible answer would have reversed the conclusion.

**Which model would you ship?** If the only new request is parity and you know the mapping, add the original odd probabilities. That costs no training. Even smoothing the grouped probabilities toward the prescribed target gave 98.91% parity accuracy and 0.048 nats. These are parity metrics. A requirement to hide within-parity preferences would call for a separate output rule, such as distributing each group mass uniformly.

These are medians over ten starts on one shared image split, 1,200 training and 597 test examples. No exact image occurred on both sides. Writer independence was not established. The experiment re-splits [scikit-learn's copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) of the [UCI handwritten digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak. It measures supervised adaptation in a small network. The RLHF discussion above is a mathematical comparison. [Run the experiment and inspect its controls](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

##### Two traps for a hidden-state audit

**A failed reader.** On $x\in\{-2,-1,1,2\}$, the state $(1,x^3)$ is invertible in $x$. A linear reader of that state predicting $x$ has minimum total squared error $72/65$. A cube-root reader has zero. An earlier tap carrying $x$ would also solve it. A better tap can therefore reveal a limitation of the reader. To certify erasure of a randomized bit on a finite deterministic domain, check that both values produce identical states for every fixed context at a complete cut, including any skips, cached states and accessible input.

**A false sample size.** Six independent entities give 15 pair comparisons. Suppose the observed ranks are $(2,1,4,3,5,6)$ against a fixed ascending order. There are 13 concordant pairs. Calling those pairs independent gives a one-sided binomial tail of $121/32768\approx0.00369$. Under a null in which all six ranks are exchangeable, exactly 20 of 720 permutations have at most two inversions, giving $0.02778$. At a 1% cutoff the decision changes. The comparisons share entities. Freeze the independent unit, tie rule and allowed permutations before fitting.

#### Change one answer and keep the others

Suppose your handwriting model must now answer a question about the paper. **Did the writer use a lot of ink?** You still want to ask if a mark looks more like a 1 or a 7.

Here is a deliberately awkward interface. Keep the ten digit outputs. Let their total probability on odd digits mean *high ink*. Within the odd group, keep the old odds of 1 against 7, 1 against 9, and every other pair. Do the same within the even group. A product with room for a second output could simply keep the original digit head. The constraint lets us count exactly what we lose when we reuse an output.

##### What one extra number buys

Let $b_i>0$ be the original probability of answer $i$. Split answers into disjoint groups $g$, with old masses $B_g=\sum_{i\in g}b_i$. Give a new reader the job of predicting positive group masses $s_g$ summing to one. Leave the old conditional reader frozen. Return

$$
p_i=s_g\,b_i/B_g,\qquad i\in g.
$$

Dividing two entries cancels the new reader. Conversely, preserving every pair of odds in a group forces the probabilities to be proportional to the original ones, and their sum fixes the factor. This is the unique solution. It is a neural implementation of [Jeffrey conditioning](https://www.cambridge.org/core/books/abs/probability-and-the-art-of-judgment/conditioning-kinematics-and-exchangeability-1988/E06836F98796C52E0F49B0CB20868840). In logits, subtract the old group log-sum-exp and add $\log s_g$. Protect the whole path producing the old conditional scores. Freezing its last matrix while changing its input can still change the odds.

**Can you recover the original digit?** With the new ten probabilities alone, the old odd mass could have been 0.1 or 0.9. Either choice gives the same output if the two old conditional distributions and new gate are held fixed. Saving the old odd mass $B$ resolves that ambiguity. Divide each new group by its sum and multiply by $B$ or $1-B$. You recover the entire original distribution without knowing the true parity. This costs one real scalar per example for two groups, or you can recompute it if the old path remains available. Ten new probabilities plus one saved number take the same eleven slots as keeping the old ten probabilities and a separate ink output. Near zero, preserve log probabilities before rounding. A rounded zero can destroy this inverse.

##### Which part does training reward?

For a gold answer $i$ in group $g$, the log loss splits exactly.

$$
-\log p_i=-\log s_g-\log p(i\mid g).
$$

A system can get much better at putting its probability on the four offered answer letters without getting better at choosing among them. Log both terms. In a feedback ablation, subtract the terms **on the same prompts**. They can move in opposite directions.

If SFT sees only the group label, the first term leaves the conditional split unspecified. Giving every member the same target probability adds a second instruction to flatten the split. A target that copies the old conditionals gives a different instruction. The ideal KL-regularized policy above with reference $b$ and a reward constant within each group preserves those conditionals exactly. Its exponential multiplier cancels in every within-group ratio. But a group can become so rare that sampling almost never shows its answers.

**Which outcomes are grouped?** A reward on complete answers can reverse the first token. Suppose the reference begins with A or B with probabilities 0.6 and 0.4. Success probabilities after those tokens are 0.1 and 0.9. Multiply the reference weight of every successful completion by four and leave failures alone. The unnormalized first-token masses become $0.6(0.9+4\cdot0.1)=0.78$ and $0.4(0.1+4\cdot0.9)=1.48$. B wins. The odds between any two successful *complete answers* are unchanged. A claim about token probabilities needs the conditional expected multiplier after each prefix.

##### The gate missed its target

We reused the ten digit fits and the same 1,200 training and 597 test images. High ink means a sum of raw pixel values above the training median of 313. In the test set 293 images qualify. The direct pixel rule is perfect by definition. The experiment asks what a reader can learn at a particular layer.

The gate has 32 weights and a bias. It predicts high ink from the frozen hidden layer. We trained it for 150 updates with a target of 0.98 for high ink and 0.02 otherwise. The ten-output controls used the same total target mass per group. A uniform target divides it by five. The teacher target uses the old conditional probabilities.

| Median across starts | Ink accuracy | Old winners kept | Digit given parity | Digit overall |
|---|---:|---:|---:|---:|
| Original model | 44.39% | 100% | 98.83% | 97.82% |
| Full SFT, uniform target | 62.73% | 42.00% | 46.15% | 32.91% |
| Train only the head, uniform target | 54.52% | 28.35% | 36.60% | 18.09% |
| Train only the head, teacher target | 55.53% | 89.20% | 97.32% | 66.92% |
| Learned gate, frozen conditionals | 61.81% | 100% | 98.83% | 51.01% |
| Same gate, uniform conditionals | 61.81% | 0% | 0% | 0% |

Each image contributes **two** old winner comparisons, one in each group. Digit given parity supplies the true parity to the evaluator. Overall accuracy supplies no hint. Ties fail the strict winner tests, explaining the last row. The last two models have identical ink probabilities and ink log loss of 0.652 nats. The 51.01% overall score shows why retaining both conditional winners is only part of the job.

We predicted at least 75% ink accuracy and a gap of at most three percentage points behind full tuning. We met only the second condition, so the joint prediction failed. Simply adding a learned shift to the original odd logits also protected every conditional winner, but scored only 46.57% on ink. That reader had to work against the old parity odds.

**Follow-up after the miss.** We kept the gate training schedule and changed which features it could read. Centering uses training means only.

| Gate input | Ink accuracy |
|---|---:|
| Centered hidden units, 32 inputs | 63.74% |
| Same units duplicated, 64 inputs | 63.82% |
| Fixed random projection of centered pixels, 32 inputs | 88.44% |
| Scaled pixels without centering, 64 inputs | 70.18% |
| Centered pixels, 64 inputs | 98.49% |

**The largest warning is in the last two rows.** With a bias, subtracting a fixed mean changes neither the available affine functions nor the information in the pixels. The jump from 70.18% to 98.49% shows how much fitting can depend on coordinates under a fixed training budget. A poor result from a reader alone cannot certify erasure.

The original hidden gate reached 63.65% after ten times as many steps. Its 150-step score of 61.81% exceeded the median 52.44% expected if we shuffled ink labels within each true digit on the test set. A gate given just the standardized pixel sum reached 100%. On the follow-up fits, saving one old group mass restored every original digit decision. The largest absolute probability error was below $10^{-14}$.

**Design lesson.** Give the new question access to the layer where its evidence is easy to read. Keep the old conditional path fixed if those odds must survive. Compare against a direct rule and an ordinary separate head before spending more on training. Here we deliberately chose a pixel-based label. These follow-ups reuse one split. They do not establish erasure in the hidden layer or predict gains on language tasks. [Reproduce the experiment](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/conditional_digits.py).

#### How much loss buys a change of rank?

Take $q=(0.54,0.06,0.36,0.04)$ and divide it into consecutive pairs. Each winner has odds of nine to one. **Which winner is cheaper to dislodge?** The second. The same conditional gap is easier to overturn in a group with less mass. We can calculate exactly how much easier.

Here $q$ is any positive comparison distribution on a finite answer set, and $p$ is the new distribution. Write $D$ for KL divergence in nats. To translate the calculation into excess training loss, use the supervised target for $q$ in $D(q\Vert p)$, or the optimal tilted policy for $q$ in $\beta D(p\Vert q)$. Using the old model for $q$ instead measures change from that model.

> **Theorem 14.1 · The cost of losing a rank.** Select disjoint groups of answers. In each selected group, let $a$ be its unique winner under $q$. Specify how many other entries $k$ must reach or exceed $p_a$, with $1\le k<|g|$. The value of $k$ can differ by group. Minimize over positive distributions satisfying all these demands.
>
> Sort each group's rivals from largest to smallest under $q$. Pool the winner with rival $k$. Visit rivals $k-1,k-2,\ldots,1$ in that order. Add a rival if its original probability lies below the current pool mean, recompute the mean and continue. Otherwise stop. Compute the pools separately for the two directions.
>
> For $D(q\Vert p)$ use the arithmetic mean $A_C$ in each pool $C$. For $D(p\Vert q)$ use the geometric mean $H_C$. The exact minima are
>
> $$
> \begin{aligned}
> \min_p D(q\Vert p)&=\sum_C\sum_{i\in C}q_i\log(q_i/A_C),\\
> \min_p D(p\Vert q)&=-\log Z,\\
> Z&=1-\sum_C\left(\sum_{i\in C}q_i-|C|H_C\right).
> \end{aligned}
> $$
>
> Replace each pooled entry by its mean and leave every other entry alone. In the geometric case divide **all** entries by the same $Z$. These distributions attain the bounds.

**First place.** With $k=1$ only the winner $a$ and runner-up $b$ enter the pool. Their contribution to $1-Z$ is $(\sqrt{q_a}-\sqrt{q_b})^2$. In the opening example these contributions are 0.24 and 0.16. For both winners to lose their strict lead costs at least $-\log(0.60)\approx0.511$ nats in the reverse direction. Adding two separately normalized costs would give the wrong answer. [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#4-two-essential-failure-laws-every-practitioner-must-know) uses the forward case to explain how a model with better average fidelity can lose multiple-choice accuracy.

**A budget for lost winners.** To lose a strict lead in at least $m$ groups, choose the $m$ cheapest arithmetic costs in the forward direction. In the reverse direction choose the $m$ smallest deficits, add them, subtract from one and take the negative logarithm. This works because every group contributes a nonnegative amount and the final function increases with the total deficit. The two directions need not select the same groups.

**Try a deeper rank.** For $q=(9,4,1)/14$, require both rivals to catch the winner. The arithmetic mean of 9 and 1 is 5, so 4 joins the pool. The optimum is uniform. The geometric mean is 3, so 4 stays outside. Normalizing gives $(3,4,3)/10$. The first answer ties for last. If both rivals must strictly beat it, move an arbitrarily small mass from the first to the last. The same cost is then an infimum.

<!-- PROOF_START: Why the recipe is optimal -->

**Proof of Theorem 14.1.**

**Choose the rivals.** If $q_i\ge q_j$ for two rivals but $p_i<p_j$, exchange their new probabilities. The forward loss falls by $(q_i-q_j)\log(p_j/p_i)$ and the reverse loss by $(p_j-p_i)\log(q_i/q_j)$. Both are nonnegative. This rearrangement leaves the number catching the winner unchanged. Thus it suffices to impose $p_i\ge p_a$ on the first $k$ rivals.

**Check feasibility.** Work with $q_i$ for the arithmetic calculation and $\log q_i$ for the geometric one. Each newly admitted rival lies below the old mean but at least as high as the previously admitted rivals. The new mean stays above them all. On stopping, the remaining required rivals are already at or above the mean. Rescaling everything by the same positive number preserves all comparisons.

**Check optimality.** Call the constructed distribution $p^*$. Both objectives are convex in $p$ since their second derivatives along coordinate $i$ are $q_i/p_i^2$ and $1/p_i$. It is enough to show that the gradient at $p^*$ has nonnegative dot product with $p-p^*$ for every feasible $p$ with the chosen rivals. We may subtract any constant from all gradient entries since both distributions sum to one.

Subtract $-1$ for the forward direction and $1-\log Z$ for the reverse. Outside the pools the remaining weights vanish. Inside each pool they are $w_i=1-q_i/A_C$ or $w_i=\log(H_C/q_i)$. They sum to zero and are nonnegative on the pooled rivals. Since $p^*$ ties everyone in that pool,

$$
\sum_{i\in C}w_i(p_i-p_i^*)=\sum_{i\in C\setminus\{a\}}w_i(p_i-p_a)\ge0.
$$

This proves optimality. Substitution gives the forward sum directly. For the reverse loss the log ratios in each pool have a common $-\log Z$ term and a remainder with zero sum weighted by equal fitted probabilities. Only $-\log Z$ survives. $\square$

**What if we already measured the group masses?** Include unselected groups in the partition and keep their entries unchanged before normalization. Let $Q$ be the group masses under $q$, and let $W$ be the group masses of the normalized geometric solution. If the measured positive group masses $s$ are required, add $D(Q\Vert s)$ to the forward minimum or $D(s\Vert W)$ to the reverse minimum. Rescale the corresponding optimizer group by group to have masses $s$. Within each group the same inequalities hold and the gradient only needs to be checked against changes summing to zero there. Equivalently, split KL into its group term and its conditional terms as in the log-loss calculation above.

<!-- PROOF_END -->

These are sharp bounds for one unrestricted distribution. A network sharing parameters across prompts can pay more. An average loss over prompts cannot certify every prompt separately. Ties count here even when a program would return the old answer by its tie rule.

The pooling argument is related to [order-restricted estimation](https://doi.org/10.1080/01621459.1972.10481216). For one group covering all labels and $k=1$, compare the order-one limit of the Rényi bound in [Li et al., Lemma 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/335cd1b90bfa4ee70b39d08a4ae0cf2d-Paper.pdf). [Try both directions on your own distribution](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/rank_cost.py).

#### Does the model prefer the answer or its seat?

Ask for $2+3$. The options are 4, 5 and 6. The first set of scores is $(6,-4,-2)$, so **4 wins**. Move the first option to the end. Now the scores for 5, 6 and 4 are $(8,-8,0)$, so **5 wins**. The first position won both times.

Put the second scores back in the original **answer** order before comparing anything. We get $x=(6,-4,-2)$ and $y=(0,8,-8)$. Their average $(3,2,-5)$ still selects 4. We have a second measurement. What exactly did it reveal?

> **Theorem 14.2 · Two orders and the price of noise.** Index $k\ge 2$ choices around a circle. Suppose the score is a content value $f_i$ plus a position effect $b_j$ plus a constant shared by that presentation. Score once in the original order and once with choice $i$ moved to position $i-1$ modulo $k$. Two such passes determine every difference $f_i-f_j$.
>
> If each of the $2k$ reported scores has an arbitrary error of magnitude at most $\varepsilon$, the reconstruction below has sharp worst-case error
>
> $$
> \left|\widehat{f_i-f_j}-(f_i-f_j)\right|
> \le \frac{4h(k-h)}{k}\,\varepsilon,
> \qquad h=(i-j)\bmod k.
> $$
>
> This is a bound for a specified pair. The errors attaining it may differ from pair to pair.

**Do it by hand.** Subtract the two score rows in answer order. Remove the mean of that difference. What remains is $d_i=b_i-b_{i-1}$. Choose an arbitrary starting value for $b_0$, add $d_1,d_2,\ldots$ in sequence and subtract the reconstructed effects from $x$. Center the result to remove the arbitrary constant.

Here $d=(6,-12,6)$. Starting at zero gives $(0,-12,-6)$ for the position effects. Subtracting those from $x$ gives $(6,8,4)$. Centering gives **$(0,2,-2)$**, so **5 wins**. No answer key was used to compute that ranking.

<!-- PROOF_START: Why a single cycle works and how large the error can be -->

**Proof of Theorem 14.2.** In original answer order, $x_i=f_i+b_i+c$ and $y_i=f_i+b_{i-1}+c'$. The cyclic differences of $b$ sum to zero. Hence the mean of $x-y$ is $c-c'$, and the centered differences recover $b$ up to one constant. A permutation with several cycles leaves one free constant per cycle. In that case cross-cycle comparisons require further information.

Walk from $j$ to $i$ in the positive direction. Let $I$ contain the $h$ indices visited after leaving $j$, including $i$. The estimate is

$$
x_i-x_j-\sum_{r\in I}(x_r-y_r)+\frac{h}{k}\sum_r(x_r-y_r).
$$

In the $x$ row, the coefficient is $-1+h/k$ on the $h$ indices obtained by replacing $i$ with $j$ in $I$, and $h/k$ elsewhere. In the $y$ row it is $1-h/k$ on $I$ and $-h/k$ elsewhere. Each row has absolute coefficient sum $2h(k-h)/k$. Multiply their sum by $\varepsilon$. Giving every error the sign of its coefficient and magnitude $\varepsilon$ attains equality.

<!-- PROOF_END -->

**How to use the bound.** With four options, the score difference between opposite seats can move by $4\varepsilon$. If a recovered winner leads each rival by more than its respective bound, that winner survives every allowed perturbation. If you lack a defensible error bound, collect another order. Any two observed rows admit an exact fit with this single cycle. Fitting them perfectly supplies no evidence for additivity. For $k\ge3$, predict the centered scores for an unused permutation and measure the discrepancy. With only two options every order is already used. A separate test is then essential. Related work on selection bias includes [Zheng and colleagues' PriDe](https://arxiv.org/abs/2309.03882).

##### When reward encourages a position effect

For two options, write the logit advantage of the correct answer in the two orders as $s+b$ and $s-b$. A strict win in both requires $s>|b|$. An order-averaged win requires only $s>0$. A change from $(s,b)=(1,2)$ to $(1,0)$ repairs the first measure while leaving the second unchanged.

Let $p$ and $q$ be the two probabilities of choosing correctly, obtained by applying the logistic function to these margins. For two independent choices use the reward

$$
R_w=(1-w)(p+q)/2+wpq,\qquad 0\le w\le 1
$$

in expectation. Here $w$ is the share of reward placed on the pair. The first term pays for each success. The second pays for getting both right. With $t=e^s$ and $D=1+2t\cosh b+t^2$, substitution gives $R_w=((1-w)t\cosh b+t^2)/D$. Differentiating at fixed $s$ gives

$$
\frac{\partial R_w}{\partial b}
=\frac{t\sinh b}{D^2}\left[(1-w)-(1+w)t^2\right].
$$

If the content margin is negative, the ordinary mean reward can rise as the model leans harder on a position. It rescues one of two likely mistakes. Giving half the weight to joint success moves the threshold from $0$ to $-\log(3)/2$. Below that new threshold the incentive still exists. Pure joint reward favors smaller $|b|$ for every finite margin and nonzero $b$.

**Check the scope.** This derivative isolates one reward term with the content margin held fixed. A KL penalty and shared network weights can change the training direction. Even a large increase in strict wins cannot establish that the network learned mathematics or pruned neurons. Record both margins, then test on new problems in a different format. [Run the arithmetic](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/cyclic_readout.py).

#### When This Works — and Where It Breaks
- **Strengths.** Explicit splits, a frozen candidate list and numerical controls make leakage and false discoveries easier to detect. A failed gate can reflect low power or an inadequate reader.
- **Limitations & Failure Boundaries:** (1) Strict sample splitting reduces training data available to Discovery; on tiny datasets ($N < 200$), cross-fitting helps estimation but cannot manufacture independent confirmation environments. (2) A passed statistical gate ($p < 0.05$) proves stability on the *tested* distribution, never universal generalization beyond it.

#### Practitioner Checklist & Next Bridge
- For a grouped answer, report group mass, conditional choices and the information needed to reconstruct the old answer.
- **Split at the entity/document level; log exact scored denominators; name every paired test.**
- **Add a zero-perturbation precision control (`Gate 3`) whenever measuring small mechanistic effects in `BF16`/`FP16`.**
- *Next:* Armed with Part IV's experimental hygiene, we pivot in **Part V** from *finding* hidden information to **reshaping and compressing trained neural networks** — uncovering hidden coordinate symmetries, the `0.0004%` attention-sink quantization trap, and what happens when a Transformer loops over its own weights.


---

## Part IV Practice Problems & Worked Solutions
### *Riccati Mode Starvation, SwiGLU Saddles, Experimental Hygiene Clinics, and Dense-Signal Walls*

These four exercises test both the exact differential equations of neural feature learning (Chapters 12–13) and the statistical/numerical forensics needed to prevent false discoveries (Chapter 14).

#### Problem 4.1 (★ Computation) — Riccati Mode Starvation & Coverage Regularization Floor

Two orthogonal quadratic modes with teacher eigenvalues $\alpha_1 = 1.0$ and $\alpha_2 = 0.25$ start from identical tiny initialization $c_1(0) = c_2(0) = c_0 = 10^{-4}$ under the Chapter 13 matrix Riccati gradient flow $\dot c_j = 2\alpha_j c_j - 2 c_j^2$, whose exact solution is
$$c_j(t) = \frac{\alpha_j c_0}{c_0 + (\alpha_j - c_0)e^{-2\alpha_j t}}.$$

**(a)** Compute the exact time $T_1$ at which dominant mode 1 reaches half-saturation ($c_1(T_1) = \alpha_1 / 2 = 0.50$), and compute **both** the exact value $c_2(T_1)$ (plus the fraction $c_2(T_1)/\alpha_2$ of mode 2 learned so far) AND the asymptotic formula $c_0^{1 - \alpha_2/\alpha_1}$.  
**(b)** Now compare two regularizers applied to the same system:
1. Ordinary weight decay $\lambda = 0.30$ (shifting growth rates to $\alpha_j - \lambda$): what happens to modes 1 and 2 as $t \to \infty$?
2. Coverage regularization $\frac{\gamma}{4}\|C - \tau I\|_F^2$ with $\gamma = 0.20, \tau = 1.0$ (steady state $C_\infty = \frac{D + \gamma\tau I}{1 + \gamma}$): compute the exact steady-state values $c_{1,\infty}, c_{2,\infty}$ and the universal coverage floor $\frac{\gamma\tau}{1 + \gamma}$.

<details>
<summary><strong>Show Worked Solution (Problem 4.1)</strong></summary>

**(a) Exact Half-Saturation Time & Mode Starvation:**  
Setting $c_1(T_1) = \alpha_1 / 2 = 0.5$ yields $e^{-2\alpha_1 T_1} = \frac{c_0}{\alpha_1 - c_0}$, so
$$T_1 = \frac{1}{2(1.0)}\ln\!\left(\frac{1.0 - 10^{-4}}{10^{-4}}\right) = \frac{1}{2}\ln(9999) \approx \mathbf{4.60512}.$$
At $t = T_1$, $e^{-2\alpha_2 T_1} = \left(\frac{c_0}{\alpha_1 - c_0}\right)^{\alpha_2/\alpha_1} = (1/9999)^{0.25} \approx 0.1000025$. Substituting into $c_2(T_1)$:
$$c_2(T_1) = \frac{0.25 \times 10^{-4}}{10^{-4} + (0.25 - 10^{-4})(0.1000025)} = \frac{2.5\times 10^{-5}}{0.025091} \approx \mathbf{0.000996},$$
which is only **$0.40\%$** of $\alpha_2 = 0.25$! The one-line scaling law $c_0^{1 - \alpha_2/\alpha_1} = (10^{-4})^{0.75} = \mathbf{0.001000}$ matches to within `0.4%`.

**(b) Weight Decay vs. Coverage Regularization:**  
1. *Weight decay $\lambda = 0.30$:* Effective growth rates become $\alpha_1 - \lambda = +0.70 > 0$ (mode 1 survives at steady state $0.70$), whereas $\alpha_2 - \lambda = 0.25 - 0.30 = \mathbf{-0.05 < 0}$ — **permanently killing mode 2 ($c_2(t) \to 0$)!**
2. *Coverage regularization ($\gamma = 0.20, \tau = 1.0$):*
   $$c_{1,\infty} = \frac{1.0 + 0.20}{1.20} = \mathbf{1.000}, \qquad c_{2,\infty} = \frac{0.25 + 0.20}{1.20} = \mathbf{0.375}, \qquad \text{floor} = \frac{0.20}{1.20} = \frac{1}{6} \approx \mathbf{0.1667}.$$
   Mode 2 stays strictly above the universal measurement floor $1/6$ instead of being erased!
</details>


#### Problem 4.2 (★★ Whiteboard Proof) — SwiGLU Quadratic Escape, Fidelity Debt & Unit-Normalized Agreement

**(a)** *(Whiteboard proof, $\le 5$ lines)* Recall Chapter 12's exact Gaussian correlation for a SwiGLU neuron learning $H_3(w_*^\top X)$:
$$\mathcal{C}(u, v) = 3 c_2 \alpha z^2 + D_\sigma h z^3, \qquad \mathcal{J}(v) = -\mathcal{C}(u, v),$$
where $z = v^\top w_*$, $h = u^\top v$, $\alpha = u^\top w_*$, and $c_2 \approx 0.350845$ for SiLU. Parameterize the geodesic starting orthogonal to $w_*$ ($v_0 \perp w_*$) by $v(t) = v_0 \cos t + w_* \sin t$. Compute $\mathcal{J}'(0)$ and prove $\mathcal{J}''(0) = -6 c_2 \alpha$ (evaluating it numerically at $\alpha = 0.7$).

**(b)** **Fidelity Debt:** Suppose a hierarchical task requires chaining `6` imperfect parent transitions, each aligned at $\alpha_j = 0.7$. Compute the effective signal $\alpha_{\mathrm{eff}} = \prod_{j=1}^6 \alpha_j$ and the resulting sample-complexity penalty $\alpha_{\mathrm{eff}}^{-2}$.

**(c)** **Unit-Normalized Environment Agreement:** Verify that defining $P_i := S_i / \widehat{\mathbb{E}}_{e(i)}[S^2]$ forces $\frac{1}{n_e}\sum_{i\in e} P_i S_i = 1$ in every environment $e$. Then evaluate the invariant acquisition rate $C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e)$ for two equal-weight same-sign environments $\rho_1 = +0.99$, $\rho_2 = +0.80$ at $\lambda = 0$ vs. $\lambda = 100$.

<details>
<summary><strong>Show Worked Solution (Problem 4.2)</strong></summary>

**(a) Geodesic Curvature Proof:**  
Along $v(t) = v_0\cos t + w_*\sin t$ (with $v_0^\top w_* = 0$), we have $z(t) = \sin t = t + O(t^3)$ and $h(t) = (u^\top v_0)\cos t + \alpha\sin t = h_0 + O(t)$. Substituting into $\mathcal{J}(v(t)) = -3 c_2 \alpha \sin^2 t - D_\sigma h(t)\sin^3 t$:
$$\mathcal{J}(v(t)) = -3 c_2 \alpha t^2 + O(t^3).$$
Differentiating at $t = 0$ immediately gives:
$$\mathcal{J}'(0) = 0, \qquad \mathcal{J}''(0) = \mathbf{-6 c_2 \alpha} < 0 \quad (\text{whenever }\alpha > 0). \quad \square$$
At $\alpha = 0.7$ with $c_2 = 0.350845$: $\mathcal{J}''(0) = -6(0.350845)(0.7) = \mathbf{-1.47355}$ (matching Chapter 12's measured `-1.473551`!).

**(b) 6-Step Fidelity Debt:**  
$$\alpha_{\mathrm{eff}} = 0.7^6 = \mathbf{0.117649} \quad \Longrightarrow \quad \alpha_{\mathrm{eff}}^{-2} = 0.7^{-12} \approx \mathbf{72.25\times}$$
increase in sample complexity (and if each rung drops to $0.5$, 6 rungs cost $4^6 = 4{,}096\times$!).

**(c) Unit Normalization & Same-Sign Boost:**  
Because $\widehat{\mathbb{E}}_e[S^2] = \frac{1}{n_e}\sum_{i\in e} S_i^2$ is constant within environment $e$:
$$\frac{1}{n_e}\sum_{i \in e} P_i S_i = \frac{1}{\widehat{\mathbb{E}}_e[S^2]}\left(\frac{1}{n_e}\sum_{i\in e} S_i^2\right) = \mathbf{1}.$$
For $\rho_1 = 0.99, \rho_2 = 0.80$ with $\omega = (0.5, 0.5)$: $\bar\rho = 0.895$ and $\operatorname{Var}_\omega(\rho_e) = \frac{1}{4}(0.99 - 0.80)^2 = \frac{0.0361}{4} = \mathbf{0.009025}$.
- At $\lambda = 0$ (ERM): $C_{\mathrm{env}}(0) = 1 - 0.895^2 = \mathbf{0.198975}$.
- At $\lambda = 100$: $C_{\mathrm{env}}(100) = 0.198975 + 100(0.009025) = \mathbf{1.101475}$ — a **`5.54×` speedup** without discarding a single training example!
</details>


#### Problem 4.3 (★★★ Debugging Clinic) — Forensic Hygiene Clinic: Three Silent Mirages

A lab notebook claims three discoveries. Diagnose the **exact quantitative failure** behind each one:

**(a) The Denominator Mirage:** A quantized LLM evaluation runs `8` context windows of `512` tokens (`4,096` input tokens total) using a perplexity harness that scores only the second half of each window (`255` next-token predictions per window). The report claims `"P99 KL over 4,096 tokens"` with standard errors computed as if all `4,096` tokens were independent. What is the **actual scored denominator**, how many individual tokens control `P99`, and what is the true independent clustering unit for bootstrap confidence intervals?

**(b) The `BF16` Sub-ULP Mirage:** `BF16` stores `1` sign bit, `8` exponent bits, and **`7` explicit mantissa bits**, so the unit in the last place for $x \in [2^k, 2^{k+1})$ is $\operatorname{ULP}_{\mathrm{BF16}}(x) = 2^{k - 7}$. Compute exact $\operatorname{ULP}_{\mathrm{BF16}}$ at $x = 1.0$ and $x = 4.0$, and compare both to a mechanistic suffix perturbation of magnitude `0.004`. Why does measuring that perturbation in raw `BF16` produce fake non-additive interaction terms?

**(c) The Unidentifiable Shortcut:** An engineer runs unit-normalized environment agreement (`C_env`) across three hospitals where a spurious scanner artifact correlates identically with disease ($\rho_1 = \rho_2 = \rho_3 = +0.95$), then deploys at Hospital 4 where $\rho_4 = -0.95$. Why does **even `C_env` fail** here?

<details>
<summary><strong>Show Worked Solution (Problem 4.3)</strong></summary>

**(a) Exact Denominator & Clustering Audit:**  
- Actual scored positions: $8 \times 255 = \mathbf{2{,}040}$ (literally half the claimed `4,096`!).
- Extreme `P99` tail count: $0.01 \times 2{,}040 = \mathbf{20.4}$ tokens (just ~20 positions!).
- True clustering unit: tokens inside the same 512-token window are strongly autocorrelated, so the independent clustering unit is the **`8` context windows** (block/sequence bootstrap, NEVER i.i.d. token bootstrap!).

**(b) Exact `BF16` ULP Calculation:**  
- At $x = 1.0 = 2^0$: $\operatorname{ULP}_{\mathrm{BF16}}(1.0) = 2^{-7} = \frac{1}{128} = \mathbf{0.0078125}$.
- At $x = 4.0 = 2^2$: $\operatorname{ULP}_{\mathrm{BF16}}(4.0) = 2^{2 - 7} = 2^{-5} = \frac{1}{32} = \mathbf{0.03125}$.

A `0.004` perturbation is only **`51.2%` of a single BF16 ULP at $1.0$** (and just `12.8%` of 1 ULP at $4.0$)! Below 1 ULP, tiny GEMM tiling/accumulation differences overwhelm the physical signal and break linearity — fabricating huge fake factorial interaction terms (`Gate 3 = 1.34` in Ch. 14!). Running the measured core in **FP32** ($\operatorname{ULP}_{\mathrm{FP32}}(1.0) = 2^{-23} \approx 1.19\times 10^{-7}$) resolves the `0.004` signal with $> 30{,}000\times$ headroom.

**(c) Observational Identifiability Ceiling:**  
Because $\rho_1 = \rho_2 = \rho_3 = 0.95$, the inter-environment variance is **$\operatorname{Var}_\omega(\rho_e) = 0$**! Hence $C_{\mathrm{env}} = 1 - 0.95^2 + \lambda(0) = 0.0975$ gets **zero lift** from the penalty. When a shortcut has identical correlation across every training environment and shifts only at deployment, **no purely observational algorithm** can distinguish it from a causal feature; you need an explicit intervention, domain metadata, or a shifted validation environment.
</details>


#### Problem 4.4 (★★★★ Systems Challenge) — Dense-Signal Distillation Wall & Entity-Split 4-Gate Protocol

**(a) The Dense-Signal Distillation Wall:** Suppose true data follow an isotropic quadratic signal $Y = \frac{\|Z\|^2 - d}{\sqrt{2d}}$ with $Z \sim \mathcal{N}(0, I_d)$ in dimension $d = 30$ (so $\operatorname{Var}(Y) = 1$, symmetric coefficient matrix $A = \frac{1}{\sqrt{2d}} I_{30}$). A team insists on distilling every discovered neural signal into a rank-$r = 3$ quadratic formula $\widehat Y = \frac{Z^\top B Z - \operatorname{tr}(B)}{\sqrt{2}}$ ($\operatorname{rank}(B) \le 3$) before certifying it. Using the Eckart–Young theorem ($\|A - B\|_F^2 \ge \sum_{j > r}\sigma_j(A)^2$), prove the **exact minimum variance lost** ($1 - r/d$) and the **maximum possible $R^2$** any rank-3 formula can achieve.

**(b) Zero-Post-Selection Audit Protocol:** You are auditing a fraud-risk feature discovery pipeline on a dataset of `10,000` customers (`250,000` transactions) across `4` regional banks. After exploring freely on Discovery, you freeze $Q = 5$ candidate models (including both distilled probes and an undistilled dense MLP) and require Family-Wise Error Rate $\alpha = 0.05$ across Gate II. Specify: (1) the exact entity-split partition rule, (2) the Bonferroni per-candidate significance level $\alpha / Q$, and (3) how keeping the undistilled dense candidate eligible prevents the trap from part (a).

<details>
<summary><strong>Show Worked Solution (Problem 4.4)</strong></summary>

**(a) Exact Eckart–Young Variance Floor:**  
For $Z \sim \mathcal{N}(0, I_d)$ and any symmetric matrix $M$, $\operatorname{Var}(Z^\top M Z) = 2\|M\|_F^2$. Writing the true signal as $Y = Z^\top A Z - \operatorname{tr}(A)$ with $A = \frac{1}{\sqrt{2d}} I_d$, its singular values are all equal: $\sigma_1 = \dots = \sigma_d = \frac{1}{\sqrt{2d}}$, so $\operatorname{Var}(Y) = 2\|A\|_F^2 = 2\cdot d\cdot \frac{1}{2d} = 1$.  
For any symmetric rank-$r$ approximation $B$, Eckart–Young gives:
$$\operatorname{MSE}(Y, \widehat Y) = 2\|A - B\|_F^2 \;\ge\; 2\sum_{j = r+1}^d \sigma_j(A)^2 = 2(d - r)\frac{1}{2d} = \mathbf{1 - \frac{r}{d}}.$$
At $d = 30, r = 3$: **at least $1 - 3/30 = \mathbf{90.0\%}$ of variance is irreversibly lost**, capping *every* rank-3 distilled formula at **$R^2 \le \mathbf{0.100}$**!

**(b) Four-gate protocol**  
1. **Entity-level quarantine BEFORE looking:** Split strictly by **`customer_id`** (never transaction rows!) AND hold out at least one regional bank as the untouched shifted deployment split (e.g., 60% of customers across Banks 1–3 for Discovery; 40% across Banks 1–3 for multi-environment Confirmation; Bank 4 untouched for Gate IV).
2. **Bonferroni threshold:** With $Q = 5$ frozen candidates at $\mathrm{FWER} = 0.05$, require Clopper–Pearson lower confidence bound $> 0.50$ at per-candidate level $\alpha/Q = 0.05/5 = \mathbf{0.01}$ (99% confidence per candidate).
3. **Dense-signal protection.** Including the undistilled candidate gives a dense signal a chance to survive the audit. It still counts toward the five tests. Sampling variation can lead to a false rejection. The binomial calculation requires independent trials, so use separate customers for each pair or justify another test.
</details>


---

# PART V — HOW TO CHANGE A NEURAL NETWORK WITHOUT LOSING WHAT MATTERS

In Parts I–IV, we studied how data models and neural networks preserve, learn, and certify hidden information. Now we look *inside* a trained neural network and ask the dual engineering question: **how much of what a network stores in its weights and intermediate states is genuine computation, and how much can we reshape, quantize, or reuse across repeated passes without breaking the answers that matter?**

Part V bridges continuous linear algebra (gauges and Schur complements) to discrete real-world deployment — culminating in two discoveries from live LLM experiments: the **$0.0004\%$ attention-sink quantization collapse** (Chapter 17) and **equal-storage paired codebooks & finite loop horizons** (Chapter 18).

---

## Chapter 15 — Different Parameters, the Same Computation
### *Operator-Quotient Gauges, $\mathrm{GL}_d$ Hankel Balancing, and Exact Latent Truncation*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]`

> **TL;DR — Diagnostic Card**
> - **Symptom.** Two real-valued networks compute the same function. Adding the same absolute perturbation to their weights gives very different output errors.
> - **Hidden Cause:** Invertible internal coordinate changes $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ leave exact real arithmetic untouched while radically distorting activation scales relative to downstream loss sensitivity.
> - **Core Law (`Q.3 / Q.3b` Hankel Balancing):** Across all invertible gauges $M \in \mathrm{GL}_d$, per-channel and per-row continuous risk obeys the exact lower bound $\frac{1}{d}(\sum_j \sigma_j)^2$, attained for positive definite metrics with an available flat orthogonal mixer by $M^* = H_d M_{\mathrm{bal}}$ where $\sigma_j = \sqrt{\lambda_j(PQ)}$ are the gauge-invariant Hankel singular values; dropping modes $j > r$ in the balanced basis incurs exact MSE $\sum_{j>r}\sigma_j^2$.
> - **5-Minute Check:** Verify that a candidate gauge strictly commutes with every nonlinearity, normalization, RoPE rotation, and tied weight before claiming exact functional equivalence.

#### Opening Failure & Intuition

Compare two tiny 1D two-layer networks computing $y = w_2 (w_1 x)$:
- **Network A:** $w_1 = 1000$, $w_2 = 0.001$.
- **Network B:** $w_1 = 1$, $w_2 = 1$.

In exact real arithmetic, both compute $y=x$. Add $0.05$ to each weight and evaluate at $x=1$.
- **Network B** gives $1.05\times1.05=1.1025$, a relative error of $10.25\%$.
- **Network A** gives $1000.05\times0.051=51.00255$, a relative error of $5000.255\%$.

Both models lived in the same exact function-equivalence fiber, yet Network A picked a catastrophic internal coordinate system.

#### Exact Mathematics Built From Basics

For any bilinear bridge $Y = W_2\,\mathcal{A}(W_1 X)$, whenever an invertible matrix $M \in \mathrm{GL}_d(\mathbb{R})$ commutes with $\mathcal{A}$, replacing $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ leaves $Y$ mathematically identical with **zero extra FLOPs and zero extra parameters** at inference time. This is an exact **gauge symmetry**.

Where do exact gauges survive inside modern Transformers?
1. **Attention `V–O` Bridge (Full $\mathrm{GL}_{d_v}$):** Because attention computes a weighted sum $O_h \sum_i p_i(W_{V,h} x_i) = (O_h M^{-1})\sum_i p_i(M W_{V,h} x_i)$, **every** invertible $d_v \times d_v$ matrix $M$ is exact — unobstructed by RoPE, QK-Norm, GQA, or FlashAttention!
2. **RMSNorm Fan-Out Positive Diagonal:** Positive diagonal scalings pushed out of RMSNorm into adjacent projections.
3. **SwiGLU neuron permutations and scaling.** Apply the same hidden permutation to gate and up outputs and undo it on the down projection. An invertible diagonal scaling on the linear up branch can be canceled by the down projection. Arbitrary rescaling inside the nonlinear gate is a different operation.
4. **RoPE Pair Centralizer:** Inside Rotary Position Embeddings, each 2D frequency pair commutes only with $\mathbb{R}_{>0}\cdot\mathrm{SO}(2)$ (not general $\mathrm{GL}_d$!).

To choose the optimal continuous coordinate system on a $\mathrm{GL}_d$ bridge, measure activation covariance $P := \mathbb{E}[v v^\top]$ and downstream output sensitivity $Q := W_2^\top \Gamma W_2$. Under $M$, they transform oppositely ($\widetilde P = M P M^\top$, $\widetilde Q = M^{-\top} Q M^{-1}$), so $\widetilde P \widetilde Q = M(PQ)M^{-1}$ preserves the **Hankel singular values** $\sigma_j := \sqrt{\lambda_j(PQ)}$.

> **Theorem 15.1 (Optimal $\mathrm{GL}_d$ Balanced-Hadamard Gauge & Exact Latent Truncation — `Q.3 / Q.3b`).**
> 1. *Global Continuous Lower Bound:* For positive definite $P,Q$ and every $M \in \mathrm{GL}_d(\mathbb{R})$, both per-channel risk $J_{\mathrm{chan}}(M) = \sum_j \widetilde P_{jj}\widetilde Q_{jj}$ and per-row risk $J_{\mathrm{row}}(M) = \frac{1}{d}\operatorname{Tr}(\widetilde P)\operatorname{Tr}(\widetilde Q)$ satisfy
>    $$J_{\mathrm{chan}}(M),\; J_{\mathrm{row}}(M) \;\ge\; \frac{1}{d}\left(\sum_{j=1}^d \sigma_j\right)^2,$$
>    attained by diagonalizing $P^{1/2} Q P^{1/2} = U \Sigma^2 U^\top$, setting $M_{\mathrm{bal}} := \Sigma^{1/2} U^\top P^{-1/2}$ (so $\widetilde P = \widetilde Q = \Sigma$), and then, when one exists, rotating by a normalized flat Hadamard matrix $H_d$: $M^* = H_d M_{\mathrm{bal}}$.
> 2. *Scope of the construction.* The displayed inverse needs nonsingular covariance and the balancing transform needs positive singular values. Truncate in the balanced singular directions before any mixing. With singular data, reduce to a justified active subspace or analyze the limiting problem separately. A real flat Hadamard matrix need not exist at every width.
> 3. *Why a rotation alone can lose.* An orthogonal change preserves both traces, so the per-row risk stays at $\operatorname{Tr}(P)\operatorname{Tr}(Q)/d$. This exceeds the optimum whenever $\operatorname{Tr}(P)\operatorname{Tr}(Q)>(\sum_j\sigma_j)^2$.
> 4. *Exact Latent Truncation (`Q.3b`):* Dropping channels $j > r$ in the balanced basis $M_{\mathrm{bal}}$ reduces stored value width $d_v \to r$ with exact downstream MSE $\mathcal{E}_{\mathrm{trunc}}(r) = \sum_{j=r+1}^d \sigma_j^2$.

#### Two readers, one protected bank

Return to the handwriting exercise. An old reader needs to distinguish **1 from 7**. Another needs **1 from 9**. Both distinctions can disappear behind the single word *odd*. If we want to preserve them, should we store two independent scores, a common representation, or nothing extra?

A **bank** is a short vector of features saved at a chosen boundary. A **reader** is a map from that vector to the desired scores. We will count two things. Width counts coordinates. Energy is the sum of squared feature values in a specified metric. Under additive perturbations of fixed size, rescaling the bank down forces a reader to amplify more noise. This gives energy an operational meaning. It is neither a byte count nor a measurement of electrical power.

##### First decide which layer can supply each distinction

Put examples in columns and scores in rows. For example, let $T$ be target logits minus original logits, with each column centered across classes. Adding a constant to a whole column cannot change a softmax. Each row of $T$ is a pattern across examples.

Let $B_0$ be the row space available to an unrestricted final reader. Let $B_1$ add one earlier layer's features, $B_2$ add a second tap, and so on. The spaces are nested because we concatenate features. The layers of a network need not themselves be nested. Write $P_j$ for the orthogonal projector onto $B_j$. At level $j>0$ we may add $r_j$ scalar channels, each a linear combination of available features with its own vector of output weights.

> **Theorem 15.2 · Placement.** Exact fitting on this table is possible precisely when $T=TP_L$ and
>
> $$
> d_j=\operatorname{rank}\big(T(I-P_{j-1})\big)\le\sum_{i=j}^L r_i
> \quad (1\le j\le L).
> $$

**Proof.** Project away $B_{j-1}$. Only later banks in this list can contribute, each channel adding rank at most one. Conversely, let $W$ be the row space of $T$. Extend a basis of $W\cap B_0$ through the nested intersections $W\cap B_j$. Exactly $d_j$ basis vectors first become available at or after level $j$. Start with the most restricted vectors and give each one any unused channel at an eligible level. The displayed inequalities guarantee enough places. Expanding $T$ in this basis gives the output weights. The columns of weights are centered when $T$ is centered, by independence of the basis rows. $\square$

**Try it.** If $d_1=2$ and $d_2=1$ with all target rows in $B_2$, where should two channels go? One at each tap works. Both at the most inclusive tap work too. Both at the first tap fail. The latter choice cannot carry the second distinction, whatever optimizer we use.

**Hard anchors.** Suppose the edit must vanish on certain examples. Let $Z$ be the sample vectors that vanish there. Intersect every $B_j$, including the free space, with $Z$ **before** dropping anchor columns. For every attainable anchored output its row space $W$ is inside $Z$. Thus $W\cap B_j$ is unchanged by the intersection. The theorem now supplies a representation in which each term separately vanishes on anchors, even when the original terms canceled. This preserves feasibility. It gives no promise about unseen neighbors or the cost of storing a signal before subtraction.

##### A width calculation misses the cost of noise

For the next result, let $T_1,T_2$ be real matrices with the same number of columns. They may describe responses on the same examples or maps of the same whitened input. A common bank $F$ must admit two readers $W_i$ satisfying

$$
W_i F=T_i,\qquad \|W_i\|_{\mathrm{op}}\le \ell_i,\qquad \ell_i>0.
$$

The operator norm is the largest gain on a unit input. A disturbance of length $\epsilon$ in the bank changes reader $i$ by at most $\ell_i\epsilon$. Assume arbitrary linear combinations in the accessible target span. Put $A=T_1^\top T_1/\ell_1^2$ and $B=T_2^\top T_2/\ell_2^2$. For a symmetric matrix $D$, write $D_+$ for the matrix obtained by replacing negative eigenvalues by zero.

> **Theorem 15.3 · Two protected readers.** The minimum width is the rank of the vertically stacked targets. At that same width the minimum energy and the unique optimal bank Gram matrix are
>
> $$
> E_*=\operatorname{tr}B+\operatorname{tr}(A-B)_+,\qquad
> F^\top F=B+(A-B)_+.
> $$

No shared eigenbasis is required. The bank itself can rotate. The formula selects a minimum-trace upper bound. It need not be smaller than every other upper bound in the positive semidefinite order.

**Proof.** Put $G=F^\top F$. We need $G\succeq A,B$, where $G\succeq A$ means $v^\top Gv\ge v^\top Av$ for every $v$. This follows from the gain limits. Conversely, the inequalities make $Fv\mapsto T_i v$ well defined and bounded by $\ell_i$ on the image of $F$. Extend each map by zero on its orthogonal complement. This is the finite-dimensional [Douglas factorization argument](https://doi.org/10.1090/S0002-9939-1966-0203464-1).

Write $Y=G-B$ and project with $P$ onto the positive eigenspace of $A-B$. Since $Y\succeq0$ and $Y\succeq A-B$,

$$
\operatorname{tr}Y\ge\operatorname{tr}(PY)\ge\operatorname{tr}(P(A-B))=\operatorname{tr}(A-B)_+.
$$

Taking $Y=(A-B)_+$ attains both bounds. Equality in the first forces the positive semidefinite $Y$ to vanish off the range of $P$. Equality in the second fixes its compression there to $(A-B)_+$. The optimal $G$ kills exactly the vectors killed by both targets. Its positive eigenvalues and eigenvectors give a square-root factor with one row per necessary direction. $\square$

**A two-line design calculation.** Two unit score rows meet at an angle $\theta$ between $0$ and $\pi/2$. With both gains capped at one, $A-B$ has nonzero eigenvalues $\pm\sin\theta$ for a positive angle. Separate storage costs 2. Sharing costs $1+\sin\theta$. At $30^\circ$ the cost is 1.5, yet two coordinates are still necessary. At zero angle one suffices. Width can jump while the energy changes continuously.

**Where is the signal stored?** Suppose the final reader can use the first coordinate for free and the only raw feature is $(1,1)$. Both readers want $(0,1)$ with unit gain. Storing the residual would cost 1. Storing the actual available feature costs 2, then the free reader cancels its first coordinate.

There is an exact repair. Let $R$ project off the common free space, $U$ be the allowed raw row space, and $L$ take each vector in $R(U)$ back to its shortest preimage in $U$. If the target residuals have rows in $R(U)$, apply Theorem 15.3 to **the lifted rows** $T_iL^\top$. Project any stored row off $U\cap\ker R$. Its residual stays fixed, its norm cannot increase, and the new row is the unique shortest lift. Linearity makes the same statement true of every reader combination. Conversely, projecting a lifted solution recovers the required residuals. This assumes both tasks have the same free space and can use it without restriction. If each task gets a different free coordinate, the single row $(1,1)$ can supply either coordinate by subtraction.

##### Test the cheaper rival

On the frozen handwriting model in Chapter 14, divide each old score difference by its training root mean square. Storing those two numbers directly costs 2 in mean squared norm. The shared construction cost a median of 1.807 at unit gain. At matched energy 2, its median worst reader gain was 0.9505 instead of 1. We measured the two score errors on fresh images. Neither exceeded $10^{-8}$ in any run.

Did the extra machinery help a decision? For an additive disturbance of length at most 0.25, certify a binary answer only if its signed margin exceeds 0.25 times that reader's gain. Both designs certified a median 242 out of 242 eligible pair decisions. Some images enter both questions. For this use, save the two direct scores. A tighter bound had no median decision benefit.

[The bank lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/protected_bank.py) constructs the factors. [The constrained-storage lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/raw_bank.py) checks the lift. Theorems 15.2 and 15.3 have written proofs here. The chapter's formalization badge refers to earlier algebraic results only.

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
> - **Core Law (`Q.2` & `Q.DISC-A`):** Exact 2D causal error propagation satisfies $\operatorname{Tr}(\Gamma(W-Q)H(W-Q)^\top) = \sum_{i,j}\tilde S_i S_j \delta_{ij}^2$ (Schur pivots $S_j$ measure residual variance after optimal linear prediction of centered inputs); gauge utility is strictly conditional on the discrete codebook and encoder.
> - **5-Minute Check:** Optimize the *encoder* inside the native target codebook space first; never transplant a PyTorch rotation blindly into a fixed GGUF superblock quantizer.

#### Opening Failure & Intuition

Take centered unit-variance inputs with correlation $0.99$. Rounding $w_1$ to $q_1$ leaves $\delta_1=w_1-q_1$. Replace the second weight by $w_2+\Delta_2$. The residual is $\delta_1 x_1-\Delta_2 x_2$. Minimizing its mean square gives $\Delta_2^*=+H_{12}\delta_1/H_{22}=+0.99\delta_1$. The error drops from $\delta_1^2$ to $0.0199\delta_1^2$. Using the opposite sign would give $3.9403\delta_1^2$. That minus sign belongs to the residual weight $w_2-(w_2+\Delta_2)$.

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
Let $\mathcal{C} \subset \mathbb{R}^n$ be a finite nonempty codebook, $M \succ 0$ a curvature metric, and $P_{\mathcal{C}, M}(w) := \arg\min_{c \in \mathcal{C}}(w - c)^\top M(w - c)$ the set of minimizing codewords. A single-valued implementation must also transport the tie rule. For invertible $G$, transport the metric as $M' = G^{-\top} M G^{-1}$.

> **Theorem 16.1 (Gauge-Equivariant Discrete Projection — `Q.DISC-A`).**
> *Discrete projection commutes with the gauge — $P_{\mathcal{C}', M'}(Gw) = G P_{\mathcal{C}, M}(w)$ for every $w \in \mathbb{R}^n$ — **if and only if** the codebook itself transforms as*
> $$\mathcal{C}' = G\,\mathcal{C}.$$

*Whiteboard proof (4 lines) + 1-line Counterexample:* If $\mathcal{C}' = G\mathcal{C}$, distances match identically: $(Gw - Gc)^\top M'(Gw - Gc) = (w - c)^\top M(w - c)$. Conversely, evaluating at every $w \in \mathcal{C}$ forces unique zero-distance minimizer $Gw \in \mathcal{C}'$, and for each $c'\in\mathcal C'$ the input $G^{-1}c'$ forces the reverse inclusion. Hence $\mathcal C'=G\mathcal C$. $\square$
**One-dimensional counterexample:** On $\mathcal{C} = \{-1, 0, 1\}$, $Q(0.4) = 0$, yet scaling by $G = 2$ gives $Q(2 \cdot 0.4)/2 = Q(0.8)/2 = \mathbf{0.5 \neq 0}$!

In stock `llama.cpp`, `IQ2_XS` uses fixed 256-weight superblocks, shared FP16 scales, and discrete vector lattice grids — **$\mathcal{C}$ stays fixed while $G$ rotates $W$!** Meanwhile diagonal `imatrix` statistics are blind to rotated correlations. The lesson is sharp: **gauge utility is conditional on the discrete codebook and encoder.**

##### 2. 2D Kronecker-GPTQ & Compensation-Shadow Inversion (`Q.2`, `Q.2b`, `Q.8`)
Take positive definite $H$ and $\Gamma$. With inverse Cholesky factors $U^\top U = H^{-1}$ (input columns) and $V^\top V = \Gamma^{-1}$ (output rows), conditional Schur variances $S_j = U_{jj}^{-2}$ and $\tilde S_i = V_{ii}^{-2}$ yield:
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

**Why can lower KL accompany lower accuracy?** In row 4 (`IQ3_XXS` against stock `L`), mean KL fell 25.10% across five domains and the `WT103` perplexity fell 3.71%. Yet `MMLU-Pro` lost 3.6 percentage points. There were 30 gains and 48 losses with a two-sided sign test giving $p=0.0535$. This failed the study's preregistered guardrail.

> **Theorem 17.2 (Exact KL Threshold to Flip an Argmax — `Q.KL-FLIP`).** Let $p$ be a positive distribution with unique leader $p_1$ and runner-up $p_2$. The smallest forward KL that allows any competitor to tie or beat the leader is
>
> $$
> \min_{q:\,\exists j>1,\,q_j\ge q_1}D_{\mathrm{KL}}(p\Vert q)
> =p_1\log\frac{2p_1}{p_1+p_2}+p_2\log\frac{2p_2}{p_1+p_2}.
> $$

**Proof.** Apply the arithmetic case of [Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/ch14.html#how-much-loss-buys-a-change-of-rank) with one group containing every answer and one required rival. Here $p$ denotes the original distribution. Only the two largest masses are averaged. $\square$

For $p=(0.52,0.45,0.03)$ the distribution $(0.485,0.485,0.03)$ reaches the tie at just 0.00253 nats. The option-margin perturbation also obeys $|\Delta m|\le\max_j\delta_j-\min_j\delta_j\le2\|\delta\|_\infty$ (`Q.MARGIN`). A lower average token KL cannot certify every discrete decision.

**What if the optimizer is solving the wrong problem?** We ran the `Gnomon-RD` rate–distortion allocator on `Gnomon v2.1` at exactly matched `L_IQ2_XS` bytes. Held-out `T` KL rose by 9.16%, from 0.45781 to 0.49972. The 27B three-tier reallocations also increased KL by 12.9% to 16.9%.

> **Theorem 17.3 (Uniform Surrogate Regret — `Q.RD`).** Let $a^*$ minimize the true loss $L$ and let $\widehat a$ minimize the surrogate $\widehat L$ over the same nonempty feasible set $\mathcal A_B$. If $\sup_{a\in\mathcal A_B}|L(a)-\widehat L(a)|\le\epsilon$, then $L(\widehat a)\le L(a^*)+2\epsilon$.

**Proof.** Pay for prediction error once at the selected allocation and once at the true optimum.

$$
L(\widehat a)\le\widehat L(\widehat a)+\epsilon
\le\widehat L(a^*)+\epsilon\le L(a^*)+2\epsilon.
$$

A separable surrogate can omit cross-tensor interactions $2\sum_{i<j}\langle J_i e_i,J_j e_j\rangle$ (`Q.JOINT`). If no uniform error bound is available, the theorem gives no numerical guarantee. A regression by itself does not identify which term caused it.

The speed comparison needs its own measurement too. On the 35B MoE suite, `Gnomon-KL-IQ1M-10.82 GB` ran 20.98% faster at prefill and 5.85% faster at decode than the smaller 10.34 GB `IQ1_M`. In that test, ordering by size would have picked the slower model.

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

#### When can two passes share a smaller reader?

You have a cheap reader from the first pass and a second reader fitted after re-entry. Both consume the same input vector. Can the two readers share a smaller set of coordinates without sacrificing most of either map? The exact width from Chapter 15 can be discouraging. The approximate answer can be much better.

Let $T_1,T_2$ be two nonzero linear maps on a common Euclidean domain. We choose a shared $k$-dimensional input subspace with orthogonal projector $P$. Once that space is fixed, least squares gives $T_iP$ for each map. Attach equal importance to each reader by defining

$$
A_i=\frac{T_i^\top T_i}{\|T_i\|_F^2},\qquad
e_i(P)=\frac{\|T_i(I-P)\|_F^2}{\|T_i\|_F^2}=1-\operatorname{tr}(PA_i).
$$

##### A width test for two readers

> **Theorem 18.3 · Two-reader width.** Write $s_k(M)$ for the sum of the $k$ largest eigenvalues of a symmetric matrix. The best worst-reader loss is
>
> $$
> \min_{\operatorname{rank}P=k}\max_i e_i(P)
> =1-\min_{0\le t\le1}s_k\big(tA_1+(1-t)A_2\big),
> $$
>
> where the left side ranges over orthogonal projectors.

This is a two-criterion [fair PCA](https://papers.nips.cc/paper_files/paper/2019/hash/2201611d7a08ffda97e3e8c6b667a1bc-Abstract.html) calculation applied to readers. See also [Shen, Davis, Lu and Bai on eigenvalue optimization](https://arxiv.org/abs/2503.00299).

**Proof.** The smaller of two captured fractions is at most any weighted average of them. For a fixed weight $t$, the best average is the sum of the top $k$ eigenvalues. To see this, diagonalize the mixture. The projector's diagonal entries lie in $[0,1]$ and sum to $k$. Putting all the weight on the largest eigenvalues attains the bound.

Why can we go back from that average to the worse reader? Each projector gives a line in $t$ whose slope is the difference in its captured fractions. Their upper envelope is convex. At a minimizing interior weight, the active slopes bracket zero. Indeed the left derivative is the least active slope and the right derivative the greatest, by compactness of the projectors and the linear dependence on $t$. If the last chosen eigenvalue is tied, we can rotate the chosen directions continuously within that eigenspace between the two extreme choices. The slope passes through zero. At the left endpoint choose a nonnegative active slope, and at the right choose a nonpositive one. In all cases the worse reader attains the minimizing envelope value. $\square$

**Try the tie.** Let each reader want one of two perpendicular unit coordinates. At $k=1$ the half-and-half mixture gives equal eigenvalues. A library routine might return the first axis, wiping out the second reader. The diagonal line retains 50% of each. Always check both achieved errors against the bound.

**Now add a third reader.** Take three unit lines in the plane at $0^\circ,60^\circ,120^\circ$. Every line is within $30^\circ$ of a perpendicular to one of them. It therefore retains at most $1/4$ for its worst reader. An original axis attains that value. The uniform covariance mixture gives $I/2$, and no trace-one mixture can have largest eigenvalue below $1/2$. The two-reader equality has genuinely failed.

##### A measured example from loop conversion

Write $h=A(x)$, $v=h-x$, $w=A(h)-h$ and $s=\max(\|h\|_2,10^{-12})$. Two replacement branches used a correction of the form

$$
h+jv+cw+s\big(T_i(h/s)+b_i\big).
$$

Here $c$ controls the contribution of the repeated computation. It is zero for the one-pass branch. We analyzed only the two saved rank-32 maps $T_i$ acting on the common normalized input. The intercepts, branch coefficients and contextual computation lie outside this comparison.

| Archived pair | Joint numerical rank | Worst relative squared error at width 32 | Equal-weight PCA at 32 | First width at or below 1% |
|---|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | 64 | 1.55024% | 1.59648% | 33 |
| Qwen3.8 27B | 64 | 0.00314% | 0.00314% | 32 |

These are calculations on one archived fit per model, with relative singular threshold $10^{-8}$ for the stacked rank. Both reached at most 10% error at width 25. Simple equal-weight PCA was a close rival. Exact rank alone would have missed that opportunity.

**What would make this matter?** The calculation weights input directions isotropically. Real activations occupy some directions far more often than others. If $C$ is the second moment of the input, the expected squared error of an edit $E$ is $\operatorname{tr}(ECE^\top)$. To reflect that geometry, fit on $T_i C^{1/2}$ in whitened coordinates using calibration inputs only. Map the chosen reader back on the supported subspace. Check both errors on new documents. A direction outside calibration support has no such guarantee.

Chapter 15 can price a chosen projection under a reader gain cap. Use the unnormalized projected maps for that step. If their cost exceeds a hard budget, the width formula alone cannot solve the constrained problem. Even a scalar target of 1 with unit reader gain and squared bank budget $1/4$ permits a fit of $1/2$ where exact fitting fails.

**Decision for an intact transformer.** Compare the extra pass against a one-pass reader with the same causal prefix information, an ordinary trained adapter and a replay with comparable compute. Measure held-out token loss and task answers. Group uncertainty by document. The figures above concern only the archived linear components. They establish no change in perplexity, inference time or reasoning accuracy. [Reproduce the geometry on your own pair of factors](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

##### Can a single channel do both jobs?

A team wants to store a single scalar for two old questions. Each question has its own error tolerance. We cap the reader gains to control noise amplification and limit the energy of the stored scalar. Checking those limits one at a time can approve an impossible design.

> **Theorem 18.4 · One channel under joint limits.** Let $t_1,t_2$ be nonzero real score rows. Seek a stored row $f$ of squared norm at most $P>0$ and two scalar weights with $|w_i|\le\ell_i$, where $\ell_i>0$. The relative squared errors must satisfy $\|t_i-w_i f\|^2/\|t_i\|^2\le\delta_i$ with $0\le\delta_i<1$.
>
> Define the reach $R_i=\ell_i\sqrt P/\|t_i\|$ and the required absolute cosine
>
> $$
> q_i=\begin{cases}
> \sqrt{1-\delta_i}, & R_i\ge\sqrt{1-\delta_i},\\
> (1+R_i^2-\delta_i)/(2R_i), & R_i<\sqrt{1-\delta_i}.
> \end{cases}
> $$
>
> If either $q_i>1$, the design fails. Otherwise it works exactly when the smaller angle between the two target lines, $\theta=\arccos(|t_1t_2^\top|/(\|t_1\|\|t_2\|))$, satisfies
>
> $$\theta\le \arccos q_1+\arccos q_2.$$

**Proof.** Use the full length $\sqrt P$ and shrink the weights to compensate for any increase in length. For a unit storage direction $u$, let $c_i=|u t_i^\top|/\|t_i\|$. Choosing the sign of each reader leaves a one-variable fit with optimal relative error

$$
\min_{0\le a\le R_i}(1+a^2-2ac_i)=1-c_i^2+\max(0,c_i-R_i)^2.
$$

Solving the inequality gives $c_i\ge q_i$. Each reader therefore allows an angular error of $\arccos q_i$. The triangle inequality gives necessity. For sufficiency, choose signs so the target directions make the smaller angle and travel along their shortest arc until the second reader's tolerance is met. The first reader still meets its tolerance. Coincident lines use the common direction. $\square$

**Try it before looking at the answer.** Take unit targets $(1,0)$ and $(3/5,4/5)$, both gains at most 1 and both error limits $1/4$. Is energy $9/25$ enough?

Each reader alone can reach error $4/25$. With unrestricted energy the shared bisector reaches $1/5$. Yet with both constraints the required cosine is $37/40$, larger than the best common cosine $2/\sqrt5$. The minimum shared energy is $9/20$. To see it, substitute the bisector cosine into the one-variable fit. The smaller permissible length is $3/(2\sqrt5)$. Storing $(3/5,3/10)$ and using two unit weights hits both limits exactly.

**Return to the digit scores.** On the same ten frozen-trunk fits, we asked a follow-up question about the two training score rows, each normalized to root mean square one. Could a single channel with mean squared energy 1 and unit reader gains keep both relative squared errors below 10%? The optimal worst error ranged from 18.16% to 23.91% across fits, with median 20.48%. At energy $1/4$ the median rose to 35.83%. These are training-table approximation errors. A wrong score can still give the right digit choice. [Run the angle test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/one_channel.py) to inspect the boundary.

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

#### Problem 5.1 (★ Computation) — Schur Complements & Compensation-Shadow Inversion

**(a) Exact 2×2 Schur Complement Reduction:** Two correlated inputs $(x_1, x_2)$ have covariance $H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$. Suppose weight $w_1$ is rounded with error $\delta_1$. Compute:
1. The uncompensated Round-To-Nearest (RTN) squared output error $H_{11}\delta_1^2$;
2. With $\delta_1=w_1-q_1$, find the optimal increment in $w_2+\Delta_2$, the surviving linear residual variance $S_1 = H_{11} - H_{12}^2 / H_{22}$, and the exact factor by which error drops!

**(b) Compensation-Shadow Inversion (`Q.2b`):** Now compare Layer A ($H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$) against an isotropic Layer B ($H_B = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$).
1. Compute $\operatorname{Tr}(H_A)$ and $\operatorname{Tr}(H_B)$: how does a naive RTN / `imatrix` bit allocator divide bits between them?
2. Compute the Schur pivots $(S_1, S_2)$ and their geometric mean $\sqrt{\det(H)} = \sqrt{S_1 S_2}$ for both layers. Under optimal 2-column GPTQ error ($2\sqrt{\det(H)}\sqrt{v_1 v_2}$), how many times larger is Layer B's error than Layer A's at equal bits, and how many **extra bits per weight** ($\frac{1}{2}\log_2(\mathrm{GM}_B / \mathrm{GM}_A)$) should Layer B receive over Layer A?

<details>
<summary><strong>Show Worked Solution (Problem 5.1)</strong></summary>

**(a) Exact Schur Reduction at $\rho = 0.98$:**  
1. Uncompensated RTN suffers $H_{11}\delta_1^2 = \mathbf{1.00\,\delta_1^2}$.
2. Updating $w_2$ by $\Delta_2^\star = \mathbf{+0.98\,\delta_1}$ leaves surviving Schur variance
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
</details>


#### Problem 5.2 (★★ Whiteboard Proof) — `Q.DISC-A` Counterexample, `Q.2-SINK-B` Optimal Weights & `Q.RD` Regret

**(a) 1D Discrete Gauge Counterexample (`Q.DISC-A`):** Let $\mathcal{C} = \{-1, 0, +1\}$ with nearest-point encoder $Q(w) = \arg\min_{c\in\mathcal{C}}|w - c|$, weight $w = 0.35$, and scalar gauge $G = 3$. Compute $Q(w)$ vs. $G^{-1} Q(Gw)$ to verify directly why fixed-codebook discrete projection violates gauge equivariance.

**(b) Optimal Stratum Weights (`Q.2-SINK-B`):** *(Whiteboard proof, $\le 5$ lines)* Given two strata with sensitivity constants $L_1 = 1, L_2 = 3$ and normalized weights $\omega_1 + \omega_2 = 1$ ($\omega_g > 0$), use Cauchy–Schwarz on $\left(\sum_g \omega_g\right)\left(\sum_g \frac{L_g^2}{\omega_g}\right)$ to prove that the downstream bound prefactor $\frac{L_1^2}{\omega_1} + \frac{L_2^2}{\omega_2}$ is uniquely minimized at $\omega_g^\star = \frac{L_g}{L_1 + L_2}$. Evaluate the prefactor at $\omega^\star$ vs. uniform $\omega = (0.5, 0.5)$.

**(c) Uniform Surrogate Regret (`Q.RD`):** *(Whiteboard proof, $\le 4$ lines)* Suppose an allocator chooses $\widehat a \in \arg\min_{a \in \mathcal{A}_B} \widehat L(a)$ using a noisy surrogate satisfying $|L(a) - \widehat L(a)| \le \epsilon$ for all $a \in \mathcal{A}_B$. Prove $L(\widehat a) \le \min_{a \in \mathcal{A}_B} L(a) + 2\epsilon$.

<details>
<summary><strong>Show Worked Solution (Problem 5.2)</strong></summary>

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
</details>


#### Problem 5.3 (★★★ Debugging Clinic) — When Lower KL Loses Accuracy (`Q.KL-FLIP`) & When Paired Codebooks Give Zero Gain

**(a) Exact Argmax-Flip KL Threshold (`Q.KL-FLIP` & `Q.MARGIN`):** A teacher model outputs 3-way answer probabilities $p = (0.55, 0.43, 0.02)$.
1. Using Theorem 17.2 (`Q.KL-FLIP`), compute the **exact smallest forward KL divergence** $D_{\mathrm{KL}}(p \| q)$ that allows competitor 2 to tie or beat leader 1, and write down the exact achieving distribution $q^\star$.
2. Compute the teacher's log-probability margin $m = \ln(p_1 / p_2)$ and use `Q.MARGIN` ($|\Delta m| \le 2\|\delta\|_\infty$) to find the smallest $\ell_\infty$ logit perturbation capable of closing that margin.

**(b) When Equal-Storage Paired Codebooks Do Nothing (`U.L3-A`):** A developer implements paired codebooks $c^A_q = \mu_q + v_q,\; c^B_q = \mu_q - v_q$ on a 2-pass loop, expecting a guaranteed win over tied quantization (`TIED_FIT16`).
1. Construct a concrete scenario where **every** weight has identical sensitivity across odd and even passes ($a_i = \frac{1}{2}$ for all $i$), and show via Theorem 18.1 (`U.L3-A`, $D_\perp^\top r = 0$) that paired codebooks yield **literally zero gain** over tied quantization!
2. Suppose instead an experiment measures $L(+v) = 1.40$ and table-swapped $L(-v) = 1.00$ (with tied $L(0) = 1.15$). Using the exact swap identity $L(1) - L(-1) = 4\langle r_0, Dv\rangle$, what sign error occurred in $v$, and what happens if you simply negate $v \mapsto -v$?

<details>
<summary><strong>Show Worked Solution (Problem 5.3)</strong></summary>

**(a) `Q.KL-FLIP` & `Q.MARGIN`:**  
1. The tie distribution averages the top two masses while leaving $p_3$ untouched: $q^\star = \left(\frac{0.55+0.43}{2}, \frac{0.55+0.43}{2}, 0.02\right) = \mathbf{(0.49, 0.49, 0.02)}$. By Theorem 17.2:
   $$D_{\mathrm{KL}}(p \| q^\star) = 0.55\ln\!\left(\frac{0.55}{0.49}\right) + 0.43\ln\!\left(\frac{0.43}{0.49}\right) \approx 0.06354 - 0.05618 = \mathbf{0.007365\text{ nats}}!$$
   Less than `0.0074` nats of KL suffices to flip the model's discrete answer!
2. The teacher margin is $m = \ln(0.55 / 0.43) \approx \mathbf{0.2461\text{ nats}}$. Since $|\Delta m| \le 2\|\delta\|_\infty$, a logit perturbation of just **$\|\delta\|_\infty = m / 2 \approx \mathbf{0.1231}$** (`-0.1231` on choice 1, `+0.1231` on choice 2) closes the margin completely!

**(b) Paired Codebook Null Regime & Swap Diagnostic:**  
1. When every weight has $a_i = \frac{1}{2}$ (identical pass-1 and pass-2 Jacobians), the effective weight is $\widehat w_i = \frac{1}{2}(\mu_{q_i} + v_{q_i}) + \frac{1}{2}(\mu_{q_i} - v_{q_i}) = \mu_{q_i}$ — the differential vector $v$ cancels out of the objective identically ($D_q = 0 \implies D_\perp^\top r = 0$)! By `U.L3-A`, $L_{\mathrm{tied}}^\star - L_{\mathrm{paired}}^\star = \|P_{D_\perp} r\|^2 = \mathbf{0}$. (Paired cancellation strictly requires non-collinear pass Jacobians!)
2. From $L(+v) - L(-v) = 1.40 - 1.00 = +0.40 = 4\langle r_0, Dv\rangle > 0$, the differential table $v$ was applied with the **wrong sign** (resonating constructively with the tied residual $r_0$ instead of cancelling it!). Simply swapping tables ($v \mapsto -v$) drops loss immediately from `1.40` (worse than tied `1.15`!) down to **`1.00`** (strictly beating tied `1.15`!).
</details>


#### Problem 5.4 (★★★★ Systems Challenge) — Coherent Resonance $\mathcal{R}_4$, 3-Weight Paired Cancellation & Finite Optimal Depth $T^\star(\sigma)$

**(a) Coherent Resonance Ratio $\mathcal{R}_4$:** Compute $\mathcal{R}_4 = \|\sum_{s=1}^4 v_s\|^2 / \sum_{s=1}^4 \|v_s\|^2$ for three 4-pass scalar perturbation trajectories:
1. Tied constructive resonance: $(+1, +1, +1, +1)$;
2. Alternating destructive cancellation: $(+1, -1, +1, -1)$;
3. Mixed resonance: $(+1, +1, -1, +1)$.

**(b) Mini 3-Weight, 2-Level Paired Witness (`U.L3-B`):** You must quantize three target weights $w = (0, 1, 5)$ using only **two** 1-bit indices $q_i \in \{0, 1\}$, with odd-pass weights $a = (0.75, 0.25, 0.50)$ and effective weight $\widehat w_i = a_i c^A_{q_i} + (1 - a_i) c^B_{q_i}$. Assigning $q = (0, 0, 1)$:
1. Compute the minimum squared error $L_{\mathrm{tied}}^\star = \sum_i (\widehat w_i - w_i)^2$ for ANY tied 2-level table ($c^A = c^B = \mu$).
2. Construct the exact paired table $(c^A, c^B)$ achieving **$L_{\mathrm{paired}}^\star = 0$** using the exact same 1-bit index stream $q = (0, 0, 1)$!

**(c) Exact Finite Optimal Depth $T^\star(\sigma)$ (`U.L4-B`):** In Theorem 18.2 with growth factor $\rho = 2.0$ and compulsory drift $\sigma = 0.05$ ($\sigma^2 = 0.0025$), recall $S_T = \frac{\rho^{2T} - 1}{\rho^2 - 1}$ and $R_T(\sigma) = \frac{1}{T} + \frac{1}{S_T} + \sigma^2 S_T$. Evaluate $S_T$ and $R_T(0.05)$ for $T = 1, 2, 3, 4, 5$, find the exact optimal depth **$T^\star(0.05)$**, and verify it against the closed-form threshold inequality $\sigma^2 \ge \frac{1}{S_T S_{T+1}} + \frac{1}{T(T+1)\rho^{2T}}$.

<details>
<summary><strong>Show Worked Solution (Problem 5.4)</strong></summary>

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
</details>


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

#### Problem 6.1 (★ Computation) — Logit Span $R_g$, Sharp TV Stability & Cubic Log-Mass Bound

Compare two attention heads under query perturbation $\delta$:
- **Head A (Smooth Averaging):** shift-invariant logit span $R_g = 0.8$ and cross-covariance rank $\operatorname{rank}(C_g) = 5$ over `512` prefix tokens.
- **Head B (Tropical Induction Needle):** shift-invariant logit span $R_g = 24.0$.

**(a)** Compute the sharp multiplicative TV stability bound $\tanh(R_g / 4)$ (`KV.U1a+`) for both heads.  
**(b)** Assuming matched second-moment key covariance ($\widehat R_g = R_g$), compute the exact cubic log-mass error certificate $\frac{R_g^3 + \widehat R_g^3}{36\sqrt{3}}$ (`MOM.3` / `KV.U1b+`) for both heads.  
**(c)** How many virtual simplex slots $b = 1 + \operatorname{rank}(C_g)$ (`MMA.2`) does Head A require to reproduce its `512`-token group to first order, and why does your calculation in (b) immediately explain why Head B must be routed to sparse needle retention (`Axis II`) instead?

<details>
<summary><strong>Show Worked Solution (Problem 6.1)</strong></summary>

**(a) Sharp TV Stability Bounds ($\tanh(R_g/4)$):**  
- **Head A ($R_g = 0.8$):** $\tanh(0.8 / 4) = \tanh(0.2) \approx \mathbf{0.1974}$ (tightly controlled!).
- **Head B ($R_g = 24.0$):** $\tanh(24.0 / 4) = \tanh(6.0) \approx \mathbf{0.999988}$ (vacuous — attention mass can swing 100% onto a single needle!).

**(b) Sharp Cubic Log-Mass Certificates ($\frac{2 R_g^3}{36\sqrt{3}} = \frac{R_g^3}{18\sqrt{3}}$):**  
- **Head A ($R_g = 0.8$):** $\frac{0.8^3}{18\sqrt{3}} = \frac{0.512}{31.1769} \approx \mathbf{0.01642}$ (tiny!).
- **Head B ($R_g = 24.0$):** $\frac{24^3}{18\sqrt{3}} = \frac{13{,}824}{31.1769} \approx \mathbf{443.41}$ (a **$27{,}000\times$ explosion** in log-mass uncertainty!).

**(c) Routing Verdict:**  
Head A needs just **$b = 1 + 5 = \mathbf{6}$ virtual slots** (an **`85.3×` slot reduction** from `512 → 6`!) with tiny third-order error (`0.0164`). Head B's huge span ($R_g = 24 > 8$) places it squarely in the tropical extreme-point regime where Taylor moment matching blows up — confirming Chapter 19's `R_g > 8` routing law (`Axis II` verbatim needle retention).
</details>


#### Problem 6.2 (★★ Whiteboard Proof) — Why Zero-Centered Ridge Erases Unseen Queries & Exact `KV.U1-E` Merging

**(a) Zero-Centered Ridge vs. `PA-AM` (`KV.U1e`):** Suppose we retain 2 value slots $V_{\mathrm{sel}} = \begin{pmatrix} 2.0 \\ 5.0 \end{pmatrix}$ and calibrate on a single query whose attention weights touch only slot 1: $X = \begin{pmatrix} 1 & 0 \end{pmatrix}$, target output $Y = (2.4)$, ridge penalty $\lambda = 0.1$.
1. *(Whiteboard proof, $\le 4$ lines)* For general calibration matrix $X$, prove that zero-centered dual ridge $\Theta_0 = X^\top(X X^\top + \lambda I)^{-1} Y$ satisfies $P_{\ker X}\Theta_0 = 0$, whereas Prior-Anchored dual ridge $\widehat\Theta_{\mathrm{PA}} = \Theta_{\mathrm{prior}} + X^\top(X X^\top + \lambda I)^{-1}(Y - X\Theta_{\mathrm{prior}})$ satisfies $P_{\ker X}\widehat\Theta_{\mathrm{PA}} = P_{\ker X}\Theta_{\mathrm{prior}}$.
2. Evaluate $\Theta_0$ and $\widehat\Theta_{\mathrm{PA}}$ explicitly on $(X, V_{\mathrm{sel}}, Y, \lambda)$ above. What happens when an unseen user query attends 100% to slot 2 (`q_new` weight `(0, 1)`) under each method?

**(b) Exact `KV.U1-E` Ratio Cancellation Check:** Two cache slots $(a_1, k, v_1) = (2, k, 10)$ and $(a_2, k, v_2) = (3, k, 20)$ share identical projected key $P_S(k_1) = P_S(k_2) = k$. Merge them into a single slot $(\widehat a, k, \widehat v)$ and verify directly that Theorem 19.1's exact cancellation identity $\sum_{i} a_i \widehat a (v_i - \widehat v) = 0$ holds identically.

<details>
<summary><strong>Show Worked Solution (Problem 6.2)</strong></summary>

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
</details>


#### Problem 6.3 (★★★ Debugging Clinic) — The Unbreakable Orthogonal-Needle Floor (`KV.U2-R`) & Architectural Seams

**(a) Exact Passkey Rank & Bit Floors (`KV.U2b` & `KV.U2-R`):** A prompt hides $K = 64$ independent random passkeys, each drawn from an alphabet of $A = 1{,}024$ symbols, encoded in orthogonal keys $k_i = e_i$ and queried at logit sharpness $s = 12$. A vendor claims their universal $b = 16$-slot KV compressor reproduces all 64 passkey queries with RMS error `< 0.10`.
1. Using `KV.U2-R` (Theorem 21.1), compute $\lambda = \frac{e^s - 1}{e^s + K - 1}$ and the **exact unbreakable RMS error floor** $\lambda\sqrt{\frac{K - b}{K}}$ for compressing $K = 64 \to b = 16$ slots. Can *any* 16-slot attention cache meet `< 0.10`?
2. Using `KV.U2b`, compute the absolute minimum number of bits $K \log_2 A$ required by *any* architecture (attention, recurrent, or nonlinear) to store the 64 passkeys without confusion.

**(b) Architectural Seams Audit (`KV.U1-E`):** Identify specifically how **each** of three modern Transformer design choices constrains exact key-value merging from Theorem 19.1: *(1) RoPE*, *(2) GQA*, and *(3) QK-Norm*.

<details>
<summary><strong>Show Worked Solution (Problem 6.3)</strong></summary>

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
</details>


#### Problem 6.4 (★★★★ Systems Challenge) — Full Four-Axis Packed VRAM Audit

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

<details>
<summary><strong>Show Worked Solution (Problem 6.4)</strong></summary>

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
</details>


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
| **Schur complement** $S_j$ | Residual variance after optimal linear prediction for centered inputs. For jointly Gaussian inputs this equals the conditional variance. In general the conditional mean may be nonlinear. | Ch. 16 |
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
