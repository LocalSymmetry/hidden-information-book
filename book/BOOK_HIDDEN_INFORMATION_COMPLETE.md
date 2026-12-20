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

Each chapter closes with sources and an account of what we contribute. The [chapter guide](https://localsymmetry.github.io/hidden-information-book/sources.html) separates established results, our examples and experiments, and mathematical questions of priority. Appendix E names the formal steps.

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
  - **Chapter 13:** When Learning One Pattern Prevents Learning Another *(Riccati Dynamics and Unequal Learning Times, Coverage vs. Weight Decay, Environment Agreement, and the `ShiftDepth` Shortcut Catch)*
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

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-1)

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

> **Figure 1.1 · Which purchase went to the high-risk merchant?** Both banks report one high-risk purchase out of two and \$1,010 in all. Sum high-risk spending during the rollup and the records separate again. Bank A gives \$1,000 and Bank B gives \$10.

#### Exact Mathematics Built From Basics

Write $\mathcal{A}$ for the set of **admissible underlying states** (all valid raw databases or histories), $M : \mathcal{A} \to \mathcal{Y}$ for the **measurement map** (SQL rollup, feature pipeline, or sensor), and $T : \mathcal{A} \to \mathcal{Z}$ for the **target** you want to predict.

For any observed report $y \in \mathcal{Y}$, its **fiber** is the bucket of all underlying states that look identical under $M$:
$$M^{-1}(y) := \{x \in \mathcal{A} : M(x) = y\}.$$
Write $(x, x') \in E_M$ when $M(x) = M(x')$, and $(x, x') \in E_T$ when $T(x) = T(x')$. Replacing each raw state by its bucket produces the **quotient** of $\mathcal{A}$ by $M$; every downstream model operates strictly on the quotient, never on $\mathcal{A}$.

> **Theorem 1.1 (Exact Recoverability & Robust Fiber Obstruction — `U.1-R`, `U.2-R`).**
> 1. *(Exact Recovery):* For nonempty $\mathcal{Z}$, there exists a decoder $D : \mathcal{Y} \to \mathcal{Z}$ with $D(M(x)) = T(x)$ for all $x \in \mathcal{A}$ **if and only if** every fiber is target-pure:
>    $$M(x) = M(x') \implies T(x) = T(x') \qquad (E_M \subseteq E_T).$$
>    For linear maps $M(x)=Ax$ and $T(x)=Bx$ restricted to admissible states $\mathcal A$, the condition is $(\mathcal A-\mathcal A)\cap\ker A\subseteq\ker B$. On the full vector space this becomes $\ker A\subseteq\ker B$.
> 2. *(Robust Fiber Obstruction):* If observations are imperfect — state $x$ may produce any reading inside an uncertainty set $\mathcal{B}(x) \subseteq \mathcal{Y}$ — and two states have overlapping uncertainty sets $\mathcal{B}(x) \cap \mathcal{B}(x') \neq \varnothing$, then **every** decoder $D$ suffers worst-case error at least
>    $$\sup_{u \in \mathcal{A},\, z \in \mathcal{B}(u)} d_{\mathcal{Z}}\bigl(D(z), T(u)\bigr) \;\ge\; \frac{1}{2}\,d_{\mathcal{Z}}\bigl(T(x), T(x')\bigr).$$

*Whiteboard proof (4 lines):* For (1), if $D \circ M = T$ then $M(x) = M(x') \Rightarrow T(x) = D(M(x)) = D(M(x')) = T(x')$; conversely, if $T$ is constant on each fiber, define $D(y)$ to be that unique common value (arbitrary outside $M(\mathcal{A})$). For (2), pick $z \in \mathcal{B}(x) \cap \mathcal{B}(x')$; by the triangle inequality, $d_{\mathcal{Z}}(T(x), T(x')) \le d_{\mathcal{Z}}(T(x), D(z)) + d_{\mathcal{Z}}(D(z), T(x'))$, so at least one term is at least half the left-hand side. $\square$

Real pipelines chain multiple steps: $\mathcal{A}_0 \xrightarrow{M_1} \mathcal{A}_1 \xrightarrow{M_2} \cdots \xrightarrow{M_L} \mathcal{A}_L$. Each step can only merge buckets, never split them back apart, so $E_{\mathrm{id}} \subseteq E_{M_1} \subseteq \cdots \subseteq E_M$.

> **Theorem 1.2 (First-Loss Breakpoint).** *If $T$ is recoverable from raw data $\mathcal{A}_0$ but not from final features $M(\mathcal{A}_0)$, there exists a **unique earliest stage** $i_* \in \{1, \dots, L\}$ where recoverability breaks, witnessed by two reachable intermediate states $U, U' \in \mathcal{A}_{i_*-1}$ satisfying $M_{i_*}(U) = M_{i_*}(U')$ while $T_{i_*-1}(U) \neq T_{i_*-1}(U')$.*

*Proof.* Equal outputs of a prefix remain equal after any further deterministic stage. The first failing prefix therefore has two raw witnesses whose previous outputs are still distinct and determine distinct targets. Define $T_{i_*-1}$ on those reachable outputs by their raw targets. This proves the claim.

A repair must distinguish the witnesses. Change the rollup while individual rows are available, for example by adding `SUM(CASE WHEN merchant_tier = 'high_risk' THEN amount ELSE 0 END)`, or supply an independent measurement downstream.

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
- **Limitations & Failure Boundaries:** (1) On continuous floating-point features, exact collisions $M(x) = M(x')$ rarely occur in finite samples; near-collisions with widely separated targets can force error for decoders with a fixed Lipschitz bound (addressed by `U.2-L` in Chapter 6). (2) Half the diameter in `U.2-R` is a universal lower bound, not always the exact minimax error in multidimensional target spaces. (3) Label noise in real datasets can mimic fiber collisions; verify collisions against upstream ground truth or deterministic business rules.

#### Practitioner Checklist & Next Bridge
- **Audit the feature vector for exact or near-exact collision witnesses before tuning models.**
- **Trace a conflicting pair to its first merger.** This gives an upper bound on the pipeline’s first loss. Check earlier prefixes for other conflicting pairs before declaring the global breakpoint.
- *Next:* Even when every single number in a report is mathematically valid, relational `JOIN`s and marginal rollups quietly create invisible collision cycles — the subject of Chapter 2.

#### Sources and contributions for Chapter 1

**What we contribute.** The chapter turns view determinacy into a debugging procedure. It traces conflicting customer summaries back to a specific rollup and demonstrates a one-column repair on the two histories.

##### Earlier and related work

- [Cornell Math 4330 (2013), Universal Mapping Properties](https://pi.math.cornell.edu/~kassabov/math4330.fall19/cornell-only/Universal.pdf#page=2). Theorem 1 gives the quotient property behind Theorem 1.1(1). Identify the quotient by equal measurements with the image of the measurement map. A decoder is unique there, with arbitrary extension elsewhere.
- [Stéphane Grumbach and Leonardo Tininini (2003), On the Content of Materialized Aggregate Views](https://www.sciencedirect.com/science/article/pii/S0022000002000338). Their notion of subsumption asks whether materialized views contain enough information to answer a query. The bank rollup is a counterexample to subsumption.
- [Alan Nash, Luc Segoufin and Victor Vianu (2010), Views and Queries: Determinacy and Rewriting](https://doi.org/10.1145/1806907.1806913). Section 1 states the same equal-views-imply-equal-answers criterion as U.1-R for databases. Expressibility of a rewriting in a particular language is a further question.
- [David N. C. Tse, Munther A. Dahleh and John N. Tsitsiklis (1993), Optimal Asymptotic Identification Under Bounded Disturbances](https://www.mit.edu/~jnt/Papers/J043-93-tse-ident.pdf#page=4). Section III uses the classical radius-of-information bound by half the diameter under bounded disturbances. Theorem 1.1(2) applies its two-point triangle-inequality argument to overlapping observation sets. Problem 1.1 attains the bound on the real line.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L47-L56). Section 1.1 already names the First-Loss Breakpoint and gives its reachable-state witness. This is a source within the project.

---

## Chapter 2 — When Tables Lie Without Containing a Single Wrong Number
### *Join Fanout, Typed `NULL`s, Transportation Cycles, and Local vs. Joint Consistency*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-2)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Revenue totals multiply inexplicably after a SQL `JOIN`, or a warehouse rollup preserves every marginal total yet cannot answer a cross-entity attribution query.
> - **Hidden Cause:** Many-to-many join fanout duplicates rows; marginalization hides alternating $+1/-1$ *transportation cycles*; `COALESCE(x, 0)` merges absent, unknown, and zero into one fiber.
> - **Core Law (Double-Centering Rank):** On unrestricted real tables, row and column sums determine $\langle C,X\rangle$ exactly when $C$ is additive. The minimum number of extra fixed bilinear sums is $\operatorname{rank}(P_I C P_J)$.
> - **5-Minute Check:** Verify row-count invariants across every `JOIN`, check `matrix_rank(P @ C @ P, tol=1e-10)` on marginal rollups, and emit two provenance bits `(b_match, b_null)` from every `LEFT JOIN`.

#### Opening Failure & Intuition

An analyst joins two spotless SQL tables — `orders` (one row per purchase) and `support_tickets` (one row per ticket) — both keyed by `customer_id`:

```sql
SELECT o.customer_id, SUM(o.revenue) AS rev, COUNT(t.ticket_id) AS tickets
FROM orders o
LEFT JOIN support_tickets t ON o.customer_id = t.customer_id
GROUP BY o.customer_id;
```

Customer `#107` placed **3 orders** of \$100 each (true revenue: **\$300**) and filed **4 support tickets**. Because SQL computes the Cartesian product within each `customer_id`, the query reports customer `#107`'s revenue as **\$1,200** — four times reality, without a single corrupted cell in either source table! With non-null ticket IDs the query also reports **12** tickets. It distinguishes no match from a ticket with a missing status because the latter still has an ID. If you kept only `t.ticket_status`, both situations would show `NULL`.

#### Exact Mathematics Built From Basics

Represent the links between entities $i \in I$ (with attributes $a_i$) and $j \in J$ (with attributes $b_j$) by a nonnegative integer association matrix $X = (x_{ij})$. Suppose your warehouse stores only the **marginals**: row sums $X\mathbf{1}$ and column sums $X^\top\mathbf{1}$.

Compare two $2 \times 2$ association tables:
$$X_1 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}, \qquad X_2 = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad Z := X_1 - X_2 = \begin{pmatrix} +1 & -1 \\ -1 & +1 \end{pmatrix}.$$
Both tables have identical row sums $(1,1)^\top$ and identical column sums $(1,1)^\top$ ($Z\mathbf{1} = 0$, $Z^\top\mathbf{1} = 0$). Adding or subtracting a **transportation cycle** $Z$ leaves every marginal untouched, yet shifts the interaction query $a^\top X b$ by $a^\top Z b = (a_1 - a_2)(b_1 - b_2)$. With $a = b = (100, 1)^\top$, $a^\top X_1 b = 10{,}001$ while $a^\top X_2 b = 200$ — a **$50\times$ swing** invisible to every marginal summary.

> **[Figure 2.1 · Which query survives the rollup?](https://localsymmetry.github.io/hidden-information-book/ch02.html#fig-cycles)** Start with ten copies of X₂. Move one count from each off-diagonal cell to the diagonal cell in its row. Every row and column still sums to 10. The additive query stays at 2,020, while the product rises from 2,000 to 11,801. Repeat the move nine more times and the product reaches 100,010.

> **Theorem 2.1 (Transportation-Cycle Attribution & Minimal Binding Rank).** *For integer tables subject only to cellwise interval bounds, given row and column sums $M(X) = (X\mathbf{1}, X^\top\mathbf{1})$, a linear query $\langle C, X\rangle = \sum_{i,j} C_{ij} x_{ij}$ survives marginalization iff $\langle C, Z\rangle = 0$ for every feasible alternating cycle $Z$. When all $2\times 2$ switches are feasible, $\langle C, X\rangle$ survives **iff** $C_{ij} = \alpha_i + \beta_j$ is purely additive. On the separate domain of unrestricted real tables, recovering the query with fixed probes $a^\top X b$ in addition to the margins requires exactly*
> $$r_{\min} = \operatorname{rank}(P_I C P_J)$$
> *pre-aggregation bilinear bindings, where $P_I = I - \frac{1}{|I|}\mathbf{1}\mathbf{1}^\top$ centers rows and $P_J$ centers columns.*

*Why the cycle test works.* Orient positive entries of the difference of two feasible tables from rows to columns, negative entries in reverse, with multiplicity equal to the absolute difference. Every vertex is balanced. Remove directed cycles one at a time. Each move takes cells toward the second table, so every intermediate table stays in bounds. A query constant on these moves is constant across the fiber. Conversely, any feasible move changing the query witnesses failure. Vanishing rectangle contrasts give $C_{ij}=C_{i1}+C_{1j}-C_{11}$.

*Why the rank is minimal.* On the real zero-margin subspace, Theorem 1.1 forces the query to vanish on the common kernel of the probes. Hence its restriction lies in their linear span. Double centering projects onto that subspace and sends each $ab^\top$ to a matrix of rank at most one. Thus $k$ probes give centered rank at most $k$. Conversely, factor $P_I C P_J$ into a sum of rank-one terms and measure each term. The remaining additive part follows from the margins.

*(Foreshadowing: This exact double-centering operator $P_I D P_J$ reappears in Part VI when testing whether static key biases can represent cross-loop Transformer attention!)*

Two schema controls also reshape fibers dramatically:
1. **Functional Dependencies (FDs) shrink fibers:** If the schema guarantees $X \to Y$ (constant $Y$ within each $X$ group), for nonnegative integer $y$, knowing $(n_x = 2, \sum y = 2)$ forces every row to equal $1$, collapsing the fiber $\{(0,2),(1,1),(2,0)\}$ to a unique point.
2. **Typed Missingness separates three states.** [`COALESCE(x, 0)`](https://www.postgresql.org/docs/18/functions-conditional.html) merges $\{0,\bot\}$. If unmatched, matched with a missing value and matched with a literal zero all receive the same cleaned value, distinguishing the three requires at least two fixed binary flags. Use a match flag and a matched-but-null flag, or one three-valued category.

> **Sidebar — Local Consistency vs. Joint Consistency.** Specify three fair binary variables in pairs. The first pair always satisfies $A=B$, the second $B=C$, the third $C\ne A$. Every pair gives the same marginal on each shared variable. No joint law can satisfy all three constraints. This is the extension problem studied by Vorob’ev. In the transportation example two joint tables exist, and the question is whether they agree on the query.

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

#### Sources and contributions for Chapter 2

**What we contribute.** The chapter connects a target query’s interaction matrix to a warehouse design choice. With unrestricted real variation and fixed rank-one measurements, the centered rank counts how many extra sums must survive the rollup. The cycle witness and NumPy example make that count testable.

##### Earlier and related work

- [Persi Diaconis and Bernd Sturmfels (1998), Algebraic Algorithms for Sampling from Conditional Distributions](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Diaconis/Diaconis8.pdf#page=16). Remark 3.4 describes rectangular moves, alternating bipartite cycles and forced zeros in two-way tables. Theorem 2.1 tests the query on these moves.
- [Fabio Rapallo and Ruriko Yoshida (2010), Markov Bases and Subbases for Bounded Contingency Tables](https://www.ism.ac.jp/editsec/aism/62/0785.pdf). For two-way tables with positive cell bounds, basic moves connect the fixed-margin tables. Structural zeros can require larger moves.
- [Harry F. Gollob (1968), A Statistical Model Which Combines Features of Factor Analytic and Analysis of Variance Techniques](https://hdl.handle.net/2027.42/45727). Additive row and column effects plus a factorized interaction provide the statistical precedent. Theorem 2.1 interprets the rank of the centered interaction as a minimum measurement count.
- [William W. Armstrong (1974), Dependency Structures of Data Base Relationships](https://apollo.inf.upol.cz/~urbanec/teaching/2021/data2/files/armstrong.pdf). Functional dependence fixes the dependent attributes within a group. The two-row example uses the observed sum to solve for that common value.
- [PostgreSQL Global Development Group, PostgreSQL 18, Table Expressions](https://www.postgresql.org/docs/18/queries-table-expressions.html). Section 7.2.1.1 explains join multiplicity and null padding of unmatched rows. Section 9.18.2 describes the first-non-null rule used in Problem 1.4.
- [N. N. Vorob’ev (1962), Consistent Families of Measures and Their Extensions](https://www.mathnet.ru/php/archive.phtml?jrnid=tvp&option_lang=eng&paperid=4710&wshow=paper). The sidebar illustrates the extension problem for consistent marginals. Existence of a joint distribution is a separate question from uniqueness or constancy of a query across feasible tables.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L58-L71). Sections 1.2–1.3 state the project’s rank interpretation, its domain restriction and the database examples.

---

## Chapter 3 — Why Timing Is Information
### *Temporal Binding, Post-Pooling Impossibility, and the Two-Fiber Shift Paradox*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-3)

> **TL;DR — Diagnostic Card**
> - **Symptom:** (a) Deep models trained on user averages miss obvious sequence patterns like deposit-before-withdrawal; OR (b) adding richer positional features improves clean validation yet collapses under tiny real-world shifts.
> - **Hidden Cause:** Raw means erase permutations. For i.i.d. Gaussian events at fixed length the mean is also independent of the centered data. Conversely, a predictor may rely on irrelevant changes to its inputs.
> - **Core Law (Two-Fiber Sandwich):** A representation $M$ must simultaneously merge nuisances and separate targets: $E_N \subseteq E_M \subseteq E_T$.
> - **5-Minute Check:** Compute pre-pooling antisymmetric bindings $R_{\mathrm{ord}}$ for order-sensitive events, AND run a synthetic nuisance-perturbation test (e.g., prefix insertion, 1-pixel shift, row shuffle) before shipping.

#### Opening Failure & Intuition

Compare two bank accounts over one week:
- **Account 1:** Deposits **\$5,000** on Monday, withdraws **\$4,500** on Tuesday (routine cash flow).
- **Account 2:** Withdraws **\$4,500** on Monday (overdraft!), deposits **\$5,000** on Tuesday to cover it.

Any feature store that averages or sums transactions into a "bag of events" maps both accounts to the **exact same vector**.

We tested position features on three established datasets. The datasets come from [Li and Roth (2002), TREC question classification](https://aclanthology.org/C02-1150/), [Casanueva et al. (2020), Banking77](https://aclanthology.org/2020.nlp4convai-1.5/) and [LeCun et al. (1998), MNIST](https://doi.org/10.1109/5.726791). The comparisons below come from our IWSP field runs. Both text fits used 2,048 training examples. Reported $p$-values are two-sided exact paired tests on discordant clean predictions.
- On **TREC** question classification (`N = 500`), the position model scored three more correct answers than bag-of-words on clean test data (`424` vs. `421`, $p = 0.76$). Then we prepended the single polite word **`"please"`** to every test question. Bag-of-words barely moved (`421 → 419`). The richer position-preserving model **collapsed from `424 → 222`**!
- On **Banking77** (`N = 3,080`), the primary training prefix covered only 17 of 77 intents. In the balanced secondary run the position model scored `2,150` correct versus `2,296` for bag-of-words, a deficit of 4.74 percentage points ($p = 1.85 \times 10^{-14}$).
- On the same **1,000 MNIST digits**, the base and full models scored `927` and `934` correct before a one-pixel shift, then `926` and `925` after it.

A richer representation can always be ignored. A fitted predictor that relies on its extra coordinates can lose accuracy when those coordinates change.

> **Figure 3.1 · What changed when we added “please”?** On the same 500 TREC questions, the position model lost 202 correct answers on balance. Bag of words lost two. Even that small change rules out exact invariance.

#### Exact Mathematics Built From Basics

First, how do we capture sequence order cheaply without storing raw timestamps or leaking disk row order? For timestamp-sorted events $(a_1, b_1), \dots, (a_n, b_n)$ (say deposits and withdrawals), define the **antisymmetric temporal binding**:
$$R_{\mathrm{ord}} := \sum_{1 \le i < j \le n} (a_i b_j - b_i a_j) = \sum_{j=1}^n \left[\left(\sum_{i < j} a_i\right) b_j - \left(\sum_{i < j} b_i\right) a_j\right].$$
Sum both channels within each tied timestamp before using the prefix formula. With timestamps already sorted, one pass takes $O(n)$ time and constant working space. Physical row order is immaterial and reversing time flips the sign. With deposits and withdrawals as positive channel magnitudes, the two accounts give $+22{,}500{,}000$ and $-22{,}500{,}000$ in dollars squared.

Can a neural network trained *after* mean-pooling $\bar z = \frac{1}{L}\sum_{i=1}^L z_i$ ever recover within-entity lags or covariances?

> **Theorem 3.1 (Relational Post-Pooling Impossibility).** *Conditional on length $L\ge 1$, let $Z$ have independent $\mathcal N(0,I_d)$ rows. Let $H_L=I_L-\mathbf1\mathbf1^\top/L$ and $Y=g(H_LZ)+\varepsilon$ be square-integrable with $\mathbb E[\varepsilon\mid Z,L]=0$. The mean and centered rows are orthogonal Gaussian projections, hence independent conditional on $L$. Thus $\mathbb E[Y\mid L,\bar z]=\mathbb E[Y\mid L]$. The minimum MSE from $(L,\bar z)$ is $\mathbb E[\operatorname{Var}(Y\mid L)]$. For fixed length or a conditional mean constant across lengths, every such predictor satisfies*
> $$\mathbb{E}\bigl[(Y - f(L, \bar z))^2\bigr] \;\ge\; \operatorname{Var}(Y).$$

In `REL-NEURAL-05`, the shifted-length test reports **2.04254 MSE against the noisy response** for the post-pooling model, near its theoretical floor of **2.01**. The pre-pooling model reports **0.000192 MSE against the clean signal**. These scores use different targets. A direct comparison requires scoring both models against the same target.

For a chosen target let $E_T$ mean equal answers. Let $E_N$ be the equivalence relation generated by the input changes we want to ignore. Verify that these changes preserve the target. If $E_N$ contains a pair outside $E_T$, simultaneous invariance and exact recovery are impossible. Compare $M$ against both relations.
- **Blindness:** $\mathcal{B}(M, T) := E_M \setminus E_T$ (signal you lost).
- **Nuisance leakage:** $\mathcal{L}(M, \mathcal{N}) := E_N \setminus E_M$ (irrelevant detail you kept).

> **Theorem 3.2 (The Two-Fiber Inclusion Sandwich).** *An ideal representation — zero blindness and zero nuisance leakage — sits inside*
> $$E_N \;\subseteq\; E_M \;\subseteq\; E_T.$$
> *Under a distribution shift $Q$, augmenting predictor $h_0$ with extra feature term $g$ strictly **worsens** deployed squared risk whenever $2\mathbb{E}_Q[r_0 g] < \mathbb{E}_Q[g^2]$ (where $r_0 = Y - h_0$).*

Expanding $(r_0-g)^2-r_0^2$ gives the stated criterion exactly for finite squared risks. TREC uses classification accuracy, so the experiment illustrates sensitivity to a shift. Prepending `"please"` changes the word multiset as well as the positions. Even bag-of-words changed from `421` to `419` correct, ruling out exact invariance of the frozen pipeline. The position model changed from `424` to `222`.

#### When This Works — and Where It Breaks
- **Strengths:** Turns vague advice about "overfitting" or "domain shift" into an auditable two-sided specification ($E_N \subseteq E_M \subseteq E_T$).
- **Limitations & Failure Boundaries.** For two binary observations the mean determines their absolute difference exactly, yet leaves the order of unequal values ambiguous. For non-invertible transformations one can still require equality along every allowed transformation, which extends to its equivalence closure. Approximate invariance is a separate modeling choice.

#### Practitioner Checklist & Next Bridge
- **Write down your nuisance list $\mathcal{N}$ before engineering features** and test invariance explicitly (`"please"` test, shift test, permutation test).
- **Bind temporal order and within-entity interactions *before* pooling** (`R_ord`, lag covariances, or pre-pooling attention — which Transformer attention in Part VI will revisit at scale!).
- *Next:* Part I treated information as yes-or-no (present or erased). Part II asks the hard operational question: when information *does* survive, can you actually recover it reliably in the presence of hidden interactions, corrupted sensors, and measurement noise?

#### Sources and contributions for Chapter 3

**What we contribute.** The chapter pairs a one-pass order statistic with a test for information erased by pooling. It reports the project’s particular length-shift and classification experiments and gives a worked example in which a positively correlated feature raises deployed squared error.

##### Earlier and related work

- [Joscha Diehl, Kurusch Ebrahimi-Fard and Nikolas Tapia (2019), Time-Warping Invariants of Multidimensional Time Series](https://www.wias-berlin.de/preprint/2603/wias_preprints_2603.pdf#page=12). Definition 3.1 gives the iterated-sums signature. Treat the events as increments of a cumulative two-channel path. Subtracting the level-two coordinate for channel order 21 from coordinate 12 gives exactly the chapter’s temporal statistic, including the prefix-sum computation in Problem 1.4.
- [MIT 18.443 (2006), Statistics for Applications, Lecture 5](https://ocw.mit.edu/courses/18-443-statistics-for-applications-fall-2006/feeae6a2dbc7f6b055f4ff2216f7f96c_lecture5.pdf#page=3). Equations (5.0.1)–(5.0.2) split a Gaussian sample into independent mean and orthogonal coordinates. Apply that argument in every event channel and use optimality of the conditional mean under squared loss to obtain Theorem 3.1.
- [Yann Dubois, Benjamin Bloem-Reddy, Karen Ullrich and Chris J. Maddison (2021), Lossy Compression for Lossless Prediction](https://arxiv.org/abs/2106.10800). An antecedent for preserving predictive information under invariances. Their objective covers a family of invariant tasks. Theorem 3.2 fixes one deterministic target and checks two inclusions.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L89-L111). Sections 2.1–2.2 give the project’s nuisance and target conditions and the squared-risk comparison. The latter follows by expanding the square for two fixed predictors.
- [LocalSymmetry / Gnomon (2026), Neural discovery lab results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2520-L2545). REL-NEURAL-05, shifted lengths. The post-pooling error uses the noisy response. The pre-pooling error uses the clean signal. The run records iteration limits for the optimizers.
- [LocalSymmetry / Gnomon (2026), IWSP field results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/results.json). The rows mnist_64, trec and banking77_balanced report the counts for this project’s classifiers and perturbations. The paired tests on text compare clean predictions.
- [LocalSymmetry / Gnomon (2026), Coverage Fix and Finite-Count Test](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/ADDENDUM.md). The primary Banking77 training prefix covered 17 of 77 labels. The authors specified a balanced secondary sample before fitting or scoring Banking77.

---

## Part I Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html#sources-and-contributions-for-chapter-1), [Chapter 2](https://localsymmetry.github.io/hidden-information-book/ch02.html#sources-and-contributions-for-chapter-2), [Chapter 3](https://localsymmetry.github.io/hidden-information-book/ch03.html#sources-and-contributions-for-chapter-3). The numerical examples and worked solutions are Gnomon teaching materials.
### *Fibers, Transportation Cycles, Distribution-Shift Paradoxes, and Temporal Binding*

Work through these four graded problems before advancing to Part II. Every calculation requires only elementary algebra, matrix multiplication, and basic probability — and every numerical answer is self-contained.

#### Problem 1.1 (★ Computation) — First-Loss Breakpoint & Exact Midpoint Floor

A fraud pipeline processes raw customer transaction logs through three stages:

- **Raw state $\mathcal{A}$:** Each customer has two transactions `(amount, risk_tier)`.
  - Customer $x_A$ (true risk score $T(x_A) = 80$): `($1,200, high_risk)` and `($200, low_risk)`.
  - Customer $x_B$ (true risk score $T(x_B) = 20$): `($200, high_risk)` and `($1,200, low_risk)`.
- **Stage $M_1$ (SQL rollup):** `GROUP BY customer_id` outputting `(n_txns, sum_amount, n_high_risk)`.
- **Stage $M_2$ (Feature scaling):** Applies a fixed standardization fitted on a larger sample with positive variance in each column.
- **Stage $M_3$ (Model):** A 200-tree gradient booster trained on $M_2$ to minimize worst-case absolute error $|D(y) - T(x)|$.

**(a)** Compute $M_1(x_A)$ and $M_1(x_B)$ and identify the exact **First-Loss Breakpoint** $i_*$.  
**(b)** Apply Theorem 1.1 (`U.2-R`) to compute the **exact worst-case absolute error lower bound** on $\{x_A, x_B\}$ for *any* downstream decoder $D$, and find the unique constant prediction $\hat z^\star$ that attains this minimax floor.  
**(c)** Write a minimal one-line SQL aggregation expression added inside the rollup at stage $i_*$ that makes the fiber target-pure and collapses worst-case error to `0`.

<details>
<summary><strong>Show Worked Solution (Problem 1.1)</strong></summary>

**(a) First-Loss Breakpoint:**  
At stage $M_1$, both customers collapse to the identical tuple:
$$M_1(x_A) = (2,\; 1400,\; 1) = M_1(x_B).$$
Because $T(x_A) = 80 \neq 20 = T(x_B)$, the pair $(x_A, x_B)$ is a collision witness of $M_1$ ($E_{M_1} \not\subseteq E_T$), whereas raw transactions separate them cleanly. Thus the First-Loss Breakpoint is **$i_* = 1$ (stage $M_1$)** (no downstream scaler $M_2$ or model $M_3$ can undo it).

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
For a nonnegative witness take $W$ to be the negative part of $\Delta$, so $W+\Delta$ is its positive part. Their margins agree and their query values differ by $3$. Scaling both tables scales the gap and the margins together.
</details>


#### Problem 1.3 (★★★ Debugging Clinic) — The Shift Paradox & Non-Gaussian Mean-Pooling Subtlety

A colleague claims two things: *(i) "Adding a feature that cuts clean MSE in half cannot hurt under shift as long as the feature stays positively correlated with the residual,"* and *(ii) "By Theorem 3.1, mean pooling always renders within-group differences statistically independent of the mean."* Refute **both** claims concretely:

**(a) Shifted Risk Degradation:** Suppose $Y = 2Z + \eta$ where $Z$ and $\eta$ are independent mean-zero variables with $\mathbb{E}[Z^2] = \mathbb{E}[\eta^2] = 1$. On clean training distribution $P$, we observe invariant feature $Z$ plus an extra feature $S = \eta + \xi$ ($\xi$ centered and independent of $(Z,\eta)$, $\mathbb{E}[\xi^2] = 1$).
1. Compute the clean MSE of the invariant predictor $f_0(Z) = 2Z$ and the full OLS predictor $f_1(Z, S) = 2Z + g(S)$.
2. Now evaluate **both** frozen predictors under a shifted test distribution $Q$ preserving the joint law of $(Z,\eta)$, with $\xi_Q$ centered and independent of that pair, where $S = 0.2\,\eta + \xi_Q$ with $\mathbb{E}_Q[\xi_Q^2] = 1.96$ (note that $S$ is still *positively* correlated with $\eta$!). Using Theorem 3.2's exact criterion $\operatorname{MSE}_Q(f_1) - \operatorname{MSE}_Q(f_0) = \mathbb{E}_Q[g^2] - 2\mathbb{E}_Q[r_0 g]$, compute $\operatorname{MSE}_Q(f_1)$ and explain why $f_1$ loses to $f_0$.

**(b) Non-Gaussian Mean-Pooling Trap:** Let $X_1, X_2 \in \{0, 1\}$ be independent fair binary readings pooled to their mean $\bar X = (X_1 + X_2)/2$. Show that **Gaussian independence fails** ($\bar X$ deterministically reveals the magnitude $|X_1 - X_2|$!), yet prove that the signed order $T(X_1, X_2) = X_1 - X_2$ still suffers an exact fiber collision at $\bar X = \frac{1}{2}$.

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
**(c)** Suppose Sequence A's risk table is attached via a `LEFT JOIN` on `merchant_id`, where downstream analytics previously ran `COALESCE(risk_score, 0)`. Keeping a zero-filled numeric score and separate binary flags, design a minimal **3-column typed projection** `(b_match, b_null_val, score_clean)` that makes all three distinct database states (`unmatched merchant`, `matched merchant with NULL score`, `matched merchant with score = 0`) mutually separable.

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

[Sources and contributions](#sources-and-contributions-for-chapter-4)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Every single column — and every linear regression — shows zero correlation ($R^2 = 0.000$, AUC `0.500`) with your target, even though the columns jointly determine the answer with 100% certainty.
> - **Hidden Cause:** The signal lives purely in higher-order parity interactions (like XOR $Y = X_1 X_2$), which are strictly orthogonal to all linear coordinates; meanwhile naive worst-case ambiguity counts fail to add cleanly across overlapping data sources.
> - **Core Law:** Shannon private information $c_H(T) = H_{\mathrm{Sh}}(X \mid B, M_{-T})$ is supermodular for finite states and deterministic sensors (the max-fiber measure can fail). Under the uniform law, every function on $\{-1, +1\}^d$ decomposes orthogonally into **even** vs. **odd** Walsh products $\chi_S(X) = \prod_{i \in S} X_i$.
> - **5-Minute Check:** Never drop features solely on univariate correlation; check pairwise products and conditional entropy $H_{\mathrm{Sh}}(Y \mid X_1, X_2)$ before declaring a table signal-free.

#### Opening Failure & Intuition

A researcher hands you two independent binary markers $X_1, X_2 \in \{-1, +1\}$ (50/50 each) and a clinical outcome $Y = X_1 X_2$ (parity, with bit $b$ encoded as $(-1)^b$). Your standard EDA script prints:
- `corr(X_1, Y) = 0.000`, `corr(X_2, Y) = 0.000`
- Univariate logistic regression on $X_1$: AUC `0.500`; on $X_2$: AUC `0.500`
- Multiple linear regression on $(X_1, X_2)$: $R^2 = 0.000$!

Every individual column and every nonconstant linear combination has **exact zero correlation** with $Y$, yet $(X_1, X_2)$ determine $Y$ with zero error. How do we measure the "private" information held by overlapping sensor groups — and how do we list every invisible interaction systematically?

#### Exact Mathematics Built From Basics

##### 1. Counting Ambiguity vs. Expected Surprise: Why Shannon Beats Hartley
Suppose $X$ takes finitely many values and $M_1,\dots,M_k$ are deterministic functions of $X$. Write $M_{-T}$ for the sensors retained after losing $T$. The following measures describe the **remaining uncertainty** about $X$. If the full bank leaves uncertainty, subtract the value at $T=\emptyset$ to measure the increase caused by the loss.
1. **Worst-case max-fiber (Hartley):** $c_{\mathrm{disc}}(T) := \log_2 \max_y |\{x : M_{-T}(x) = y\}|$.
2. **Expected surprise (Shannon conditional entropy):** $c_H(T) := H_{\mathrm{Sh}}(X \mid M_{-T}) = -\sum_{x, y} P(x, y)\log_2 P(x \mid y)$.

You might assume both satisfy **supermodularity** ($c(A \cup B) + c(A \cap B) \ge c(A) + c(B)$ — losing two sensor groups together costs at least the sum of losing each alone minus their overlap). **Counterexample on 3 rows:** Take $\mathcal{A} = \{(0,0), (1,0), (0,1)\}$ with $M_1 = x_1$, $M_2 = x_2$:
- Lose $M_1$ alone: knowing $x_2 = 0$ leaves $\{(0,0), (1,0)\}$ $\implies c_{\mathrm{disc}}(\{1\}) = \log_2 2 = 1$.
- Lose $M_2$ alone: knowing $x_1 = 0$ leaves $\{(0,0), (0,1)\}$ $\implies c_{\mathrm{disc}}(\{2\}) = \log_2 2 = 1$.
- Lose BOTH $\{1, 2\}$: the whole universe has 3 states $\implies c_{\mathrm{disc}}(\{1, 2\}) = \log_2 3 \approx 1.585 < 1 + 1 = 2$!

With common side information $B$, the chain rule gives $c_H(T)=H(X\mid B)-H(M_{-T}\mid B)$ because the sensors are deterministic. Joint conditional entropy is submodular in the retained set. Taking complements swaps unions and intersections, and the minus sign reverses the inequality. This proves supermodularity. In our `SCHEMA-CYCLE-01` sample of 200 random supports on four bits, all 200 violated the max-fiber inequality and none violated the Shannon inequality beyond $10^{-10}$ rounding tolerance.

##### 2. Pure Interactions: The Walsh Feature Table
Write out all $4$ rows of $(X_1, X_2) \in \{-1, +1\}^2$ alongside the constant column $1$ and product column $X_1 X_2$:

| Row | $1$ (deg 0) | $X_1$ (deg 1) | $X_2$ (deg 1) | $X_1 X_2$ (deg 2) |
|---:|---:|---:|---:|---:|
| 1 | $+1$ | $-1$ | $-1$ | $+1$ |
| 2 | $+1$ | $-1$ | $+1$ | $-1$ |
| 3 | $+1$ | $+1$ | $-1$ | $-1$ |
| 4 | $+1$ | $+1$ | $+1$ | $+1$ |

Every distinct pair of columns has **exact dot product zero**! In $d$ dimensions, the $2^d$ subset products $\chi_S(X) := \prod_{i \in S} X_i$ form an orthonormal basis under the uniform average for all real-valued functions on $\{-1, +1\}^d$, expanding any target uniquely as $g(X) = \sum_S \hat g(S)\chi_S(X)$ with $\hat g(S) = \mathbb{E}[g(X)\chi_S(X)]$.

Notice one geometric property that unlocks Part III: under global sign flip $X \mapsto -X$,
$$\chi_S(-X) = (-1)^{|S|} \chi_S(X).$$
- **Even-degree interactions** ($|S| = 0, 2, 4, \dots$, like $X_1 X_2$) stay **unchanged** (**even** functions).
- **Odd-degree interactions** ($|S| = 1, 3, 5, \dots$, like $X_1 X_2 X_3$) **flip sign** (**odd** functions).

Part III shows that on the uniform sign cube, every zero-bias feature $\sigma(w^\top X)$ with $\sigma(t)=at+g(t)$ and even $g$ has zero covariance with $X_1X_2X_3$. This includes ReLU, SiLU and GELU. The same holds for linear combinations of these features in one hidden layer.

#### When This Works — and Where It Breaks
- **Strengths:** Gives an exact orthogonal coordinate system for binary interactions and a supermodular bit-accounting law ($H_{\mathrm{Sh}}$) for overlapping data sources.
- **Limitations & Failure Boundaries:** (1) Under any nonuniform law on the sign cube, including independent biased bits, the raw Walsh products $\chi_S(X)$ are no longer mutually orthogonal without orthogonalization. (2) Exhaustive Walsh enumeration scales as $2^d$, so in high dimension we rely on structured probe banks and neural feature learning (Parts III–IV).

#### Practitioner Checklist & Next Bridge
- **Use Shannon conditional entropy $c_H(T)$ to budget overlapping data sources**; reserve max-fiber strictly for zero-error worst-case bounds.
- **Never eliminate features solely on univariate correlation or linear $R^2$.**
- *Next:* Suppose your features *do* contain the answer — what happens if one or two sensors lie, or if individual sensors agree on different rows? Chapter 5 builds fault-tolerant measurement systems from scratch.

#### Sources and contributions for Chapter 4

**What we contribute.** The chapter tests two ways of measuring what a missing sensor costs on the same three states. Its four-source audit and the worked parity table give readers separate checks for lost information and interactions missed by linear screening.

##### Earlier and related work

- [Ralph V. L. Hartley (1928), Transmission of Information](https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1928.tb01236.x). The logarithm of a count of possibilities. Maximizing over surviving sensor readings is an additional conditional convention.
- [Girish N. Nair (2013), A Nonstochastic Information Theory for Communication and State Estimation](https://arxiv.org/abs/1112.3471). Equation (10) gives the worst-case conditional order-zero entropy, crediting Shingin and Ohta [8]. On a finite support it is the log of the largest fiber.
- [Claude E. Shannon (1948), A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). Part I defines entropy and conditional entropy and derives the chain rule. Problem 2.1(a) averages over the retained reading.
- [Satoru Fujishige (1978), Polymatroidal dependence structure of a set of random variables](https://www.sciencedirect.com/science/article/pii/S001999587891063X). Joint entropy is submodular as a function of the set of variables. Conditioning on common side information preserves that inequality. Subtracting the entropy of the retained sensors gives the lost-set inequality here.
- [Joseph L. Walsh (1923), A Closed Set of Normal Orthogonal Functions](https://www.maths.ed.ac.uk/~v1ranick/papers/walsh.pdf). Historical source for the Walsh system on the interval. The finite sign-cube formulation uses products of coordinate signs.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Chapter 1 gives the parity basis, Fourier inversion and Parseval’s identity under the uniform measure. These are the tools used in Problem 2.1(b).

##### Project records

- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). SCHEMA-CYCLE-01 records the three-state example and the 200 sampled supports. The companion signal_data_lab.py specifies the generator and tolerance.

---

## Chapter 5 — Can You Trust Your Measurements?
### *Shadows, Fault-Tolerant Probe Banks, Joint Agreement, and Factorial-Free Derivatives*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-5)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A measurement bank with just enough sensors to identify every state silently outputs the wrong answer when a single sensor glitches — OR two models each look "90% consistent" individually yet disagree jointly.
> - **Hidden Cause:** If a bank recovers a nonconstant target and deleting any one row breaks recovery, then $d_T=1$, and individual agreement does not guarantee *common-coordinate* agreement.
> - **Core Law (`CODE.U1` & `CODE.U2-A`):** Exact recovery under $s$ known erasures and $t$ arbitrary corruptions is possible **if and only if** target-distinct codewords satisfy $d_T \ge 2t + s + 1$; individual agreements $S_1, \dots, S_m$ guarantee only $|\bigcap_i S_i| \ge n - \sum_i (n - |S_i|)$.
> - **5-Minute Check:** Compute the minimum distance between target-distinct measurement signatures (need $\ge 3$ for 1 error, $\ge 5$ for 2 errors), and always measure **joint** agreement rather than marginal pass rates.

#### Opening Failure & Intuition

Walk through **four simple pictures** — no advanced algebra required:

1. **Picture 1 — A measurement is a shadow:** Two different states $x = (1, 0)$ and $y = (0, 1)$ produce the exact same sum $(1, 1)^\top x = (1, 1)^\top y = 1$. A single scalar projection collapses them into one fiber (Chapter 1 again, now seen as *measurement design*).
2. **Picture 2 — A second independent measurement separates them:** Add $(1, -1)^\top x$. The matrix $\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ has full rank over $\mathbb{R}$, so noiseless recovery is exact.
3. **Picture 3 — Exact recovery is NOT fault tolerance:** With exactly two measurements for two unknowns, a *single corrupted reading* makes the linear inverse silently return a completely wrong state! To detect or correct faults, you must add **deliberately structured redundancy** so that valid measurement vectors sit far apart in Hamming distance.
4. **Picture 4 — Individual agreement is NOT joint agreement:** Suppose Sensor A matches your reference model on positions $\{1, \dots, 9\}$ (90% agreement) and Sensor B matches on positions $\{2, \dots, 10\}$ (90% agreement). Do they agree *together* on 90% of records? **No** — their joint agreement is only $\{2, \dots, 9\}$ (80%)! With 10 sensors each failing on a different 10% slice, every individual sensor passes a 90% audit while **0% of records are jointly valid!**

> **Figure 5.1 · Can you tell which bit was sent?** With two copies, 01 and 10 can each come from either 00 or 11. With three copies, a single error still leaves two votes for the original bit.

#### Exact Mathematics Built From Basics

##### 1. Exact Fault-Tolerant Probe Classification (`CODE.U1`)
Let $F : \mathcal{A} \to \Sigma^n$ be a bank of $n$ measurements over a finite alphabet $\Sigma$, and let $T : \mathcal{A} \to \mathcal{Z}$ be the target you need to recover. Define the **target-relevant minimum Hamming distance**:
$$d_T := \min_{T(x) \neq T(x')} d_H\bigl(F(x), F(x')\bigr),$$
the fewest coordinates on which two target-distinct states can differ. For a constant target use $d_T=+\infty$.

> **Theorem 5.1 (Exact Fault-Tolerant Probe Classification — `CODE.U1`).**
> *Exact recovery of $T(x)$ under arbitrary corruption of at most $t$ unknown measurements is possible **if and only if** $d_T \ge 2t + 1$. More generally, exact recovery for every pattern of up to $s$ reported erasures and up to $t$ corruptions among the remaining readings is possible **if and only if***
> $$d_T \;\ge\; 2t + s + 1.$$

*Proof.* Erasing at most $s$ positions reduces each distance by at most $s$. If $d_T\ge 2t+s+1$, the surviving words for different targets have disjoint radius-$t$ balls by the triangle inequality. Conversely, take two signatures for different targets at distance $d_T\le 2t+s$. Erase $\min(s,d_T)$ differing positions. Split the remaining differences into two groups of at most $t$ each and copy one signature on each group. Both targets can now explain the same reading. $\square$

The binary lab uses a shortened Hamming code and its repetition. The project’s `Signs.lean` treats a signed-query implementation of the first construction. `Recovery.lean` proves a general deletion argument for full-state recovery.
- **1-error recovery ($t = 1$):** Requires $d_T \ge 3$. Adding just **5 coded parity checks** to 13 sign measurements produces an $[18, 13, 3]_2$ probe bank (using 18 distinct nonzero 5-bit column signatures) that corrects **every** single-probe corruption uniquely!
- **2-error recovery ($t = 2$):** An $[18, 13, 3]_2$ code CANNOT survive 2 arbitrary errors; you strictly need $d_T \ge 5$ (for example, duplicating and consistency-checking the bank gives $n = 36, d_{\min} = 6$, verifying all $1 + 36 + \binom{36}{2} = 667$ zero-, one-, and two-error patterns with zero failures!).

##### 2. Joint Agreement and What a "Proximity Gap" Actually Means (`CODE.U2-A`)
For $m$ measurement subsets $S_1, \dots, S_m \subseteq \{1, \dots, n\}$, taking complements and applying the union bound gives the following lower bound. Take its maximum with zero for the sharp floor.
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

Hasse derivatives encode multiplicity by reading coefficients of a shifted polynomial. The calculation above establishes that identity in characteristic two. A claim about a randomized test would also need a specified code, sampling law, acceptance rule and proof of the error bound.

**Honest Seam:** Do **not** conflate continuous neural approximation, fault-tolerant coding, and randomized proximity gaps!
- Chapter 6 uses Euclidean norms and singular values ($\|BA^\dagger\|_2$);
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
- **Limitations & Failure Boundaries:** (1) Hamming distance counts changed coordinates over any alphabet, including real readings. The proof allows nonlinear banks. Chapter 6 studies noise bounded or measured in Euclidean norm. (2) The doubled `[36, 13, 6]_2` bank above is intentionally simple for clarity rather than storage-optimal. (3) If more than $t$ sensors fail simultaneously ($> \lfloor (d_T - 1)/2 \rfloor$), nearest-codeword decoding can actively *mis-correct* to the wrong state!

#### Practitioner Checklist & Next Bridge
- **Distinguish recovery ($d_T \ge 1$) from fault tolerance ($d_T \ge 2t + s + 1$).** Budget parity/check measurements explicitly whenever upstream feeds can corrupt.
- **Audit joint intersection $|\bigcap_i S_i|$, never just per-sensor pass rates.**
- *Next:* Now move from discrete bit corruptions to **continuous real-valued noise**: why can an invertible matrix with zero collisions still blow up error by a factor of $15{,}000\times$?

#### Sources and contributions for Chapter 5

**What we contribute.** The chapter translates function correction into a test for a sensor bank and pairs it with a check of how many records all sensors accept together. The project contributes the signed-query implementation and the worked tests for the short and doubled banks.

##### Earlier and related work

- [Richard W. Hamming (1950), Error Detecting and Error Correcting Codes](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf). Minimum distance, parity checks and single-error correction. The lab selects 18 columns of a binary Hamming check matrix and repeats each codeword for its 36-symbol example.
- [Andreas Lenz, Rawad Bitar, Antonia Wachter-Zeh and Eitan Yaakobi (2021 preprint, 2023 journal), Function-Correcting Codes](https://arxiv.org/abs/2102.03094). Definition 1 already requires distance at least 2t + 1 only between inputs with different function values in a systematic binary code. Theorem 5.1 allows a general measurement map and adds the usual erasure argument.
- [Maurice Fréchet (1935), Généralisation du théorème des probabilités totales](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/25/0/93246/generalisation-du-theoreme-des-probabilites-totales). Classical bounds on joint events given their marginals. CODE.U2-A follows immediately from Boole’s union bound on the complements and the trivial lower bound zero.
- [Irving S. Reed and Gustave Solomon (1960), Polynomial Codes Over Certain Finite Fields](https://epubs.siam.org/doi/abs/10.1137/0108018). Source of the polynomial evaluation code in the example. A randomized test needs its own probability bound.
- [Swastik Kopparty, Shubhangi Saraf and Sergey Yekhanin (2011), High-Rate Codes with Sublinear-Time Decoding](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf). Section 3, Definition 5 gives the Hasse derivative by coefficient extraction in a formal shift. Problem 2.2(c) uses the univariate version in characteristic two.

##### Project records

- [LocalSymmetry / Gnomon (2026), Signs.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean). Theorems systematic, decode, unique and query_columns treat the project’s 13-bit single-mode message and 18 signed queries. They do not cover the doubled bank.
- [LocalSymmetry / Gnomon (2026), Recovery.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean). IWSP.deletion_iff_unique and four_iff_two connect deletion injectivity to full-state uniqueness. The proof in the chapter applies the argument to target-distinct pairs and also allows known erasures.

---

## Chapter 6 — Why Some Recoverable Answers Are Practically Unrecoverable
### *Linear Minimax Recovery $\|BA^\dagger\|_2$, SVD Ellipses, Saturated-Core Stable Dilworth, and the $30 \to 35 \to 40$ Cliff*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-6)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Your design matrix passes `np.linalg.matrix_rank` with full rank, yet parameter estimates and test predictions swing wildly across minor data perturbations.
> - **Hidden Cause:** Full rank permits large noise amplification. For an independent standard Gaussian design with $r$ more rows than columns and a fixed unit target, squared amplification has law $1/\chi^2_{r+1}$. Its mean diverges at $r=0$ and $r=1$.
> - **Core Law (`U.2-L` & Gaussian Surplus Law):** Under bounded noise $\|\eta\|_2 \le \varepsilon$, optimal worst-case target recovery error is **exactly** $\varepsilon\|BA^\dagger\|_2$ (when $\ker A \subseteq \ker B$). In the Gaussian family model below, finite second moment of the worst-deletion amplification across all unit targets requires at least two surplus rows on every positive private cut.
> - **5-Minute Check:** First test $\ell\in\operatorname{row}(A)$. If it holds, compute $\kappa(A,\ell)=\|(A^\top)^\dagger\ell\|_2$. Otherwise the worst-case target error is unbounded.

#### Opening Failure & Intuition

Suppose you estimate two unknowns $x = (x_1, x_2)^\top$ from two noisy measurements $y = A_\epsilon x + \eta$ using
$$A_\epsilon = \begin{pmatrix} 1 & 1 \\ 1 & 1 + \epsilon \end{pmatrix}, \qquad \epsilon = 0.001.$$
Is $A_\epsilon$ invertible? **Yes!** Its determinant is $0.001 \neq 0$, its rank is $2$, and Chapter 1's Fiber-Kernel Criterion says $x$ is 100% recoverable. Now actually invert it:
$$A_\epsilon^{-1} = \begin{pmatrix} 1001 & -1000 \\ -1000 & 1000 \end{pmatrix}.$$
For independent centered noise of standard deviation $\sigma=0.01$ in each reading, the error on $x_2$ has standard deviation $0.01\sqrt{1000^2+1000^2}\approx 14.14$. Its MSE is $2{,}000{,}000$ times the variance of one reading.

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

> **[Figure 6.1 · Which way should you push the two readings?](https://localsymmetry.github.io/hidden-information-book/ch06.html#fig-noise)** Give the noise vector length 0.01. At a sensor gap of 0.001, equal errors cancel in the estimate of x₂. Opposite errors of size 0.01/√2 change it by 14.14. The sum x₁ + x₂ is the first reading and its error never exceeds 0.01. At zero gap, averaging the duplicate readings tightens that bound to 0.01/√2, while the worst possible error on x₂ becomes infinite.

##### 2. The $\chi^2$ Surplus Law & the `30 → 35 → 40` Phase Transition
We now use $n$ for the number of rows and $m$ for the number of columns. For a fixed unit target $\ell\in\mathbb R^m$, let $\kappa(A,\ell)=\min_{A^\top u=\ell}\|u\|_2$, with value $+\infty$ if infeasible. With independent centered unit-variance reading errors independent of the design, $\kappa^2$ is the conditional MSE of the minimum-norm unbiased linear decoder. If $A$ has independent $N(0,1)$ entries and surplus $r=n-m\ge0$, then
$$\kappa(A, \ell)^2 \;\overset{d}{=}\; \frac{1}{\chi^2_{r + 1}}.$$
- **At $r = 0$ (exact square matrix):** $\mathbb{E}[\kappa] = \infty$ (Cauchy-like blowup!).
- **At $r = 1$:** finite mean $\mathbb{E}[\kappa]$, still **infinite expected MSE** $\mathbb{E}[\kappa^2] = \infty$!
- **At $r = 2$:** **first finite expected MSE** $\mathbb{E}[\kappa^2] = 1/(r - 1) = 1$!

Let $W(S)=\sum_{j\in S}W_j$ and $b(S)=\sum_{j\in S}b_j$. The $k$ families jointly span $\mathbb R^m$. Draw all rows independently, with $b_j$ nondegenerate Gaussian draws within $W_j$. Set $c(T)=m-\dim W(T^c)$ and $r_{\min}=\min_{c(T)>0}\{b(T)-s-c(T)\}$. After up to $s$ row erasures, define $K_s(A)=\max_{|D|\le s}1/\sigma_{\min}(A_{-D})$, infinite if any surviving design lacks full column rank. For $p>0$, the Gnomon result in §3.2 of the data modeling treatise gives $\mathbb E[K_s^p]<\infty$ exactly when $b(T)\ge c(T)+s+\lfloor p\rfloor$ on **every cut with $c(T)>0$**. In an essential catalog, meaning $c(\{j\})>0$ for every family, upper Dilworth truncation gives the minimum total number of rows below. We use $p=0$ as shorthand for almost-sure identifiability after erasures.
$$N_s^{(p)} = \max_{\text{partitions }\pi} \sum_{T \in \pi}\bigl(c(T) + s + \lfloor p \rfloor\bigr).$$

**Why exclude zero cuts?** Take two families that both span one scalar. With one erasure and a finite first moment required, three independent standard Gaussian rows suffice. Each surviving pair has inverse length with finite mean, so the maximum over the three pairs also has finite mean. Two rows leave one Gaussian after an erasure, with infinite mean inverse magnitude. Charging both singleton cuts would incorrectly demand four rows. Neither singleton has a private dimension.

For the five families of `even30.json` with $m=26$, $s=4$ and $c(\{j\})=2$, the balanced allocations give three different moment regimes for $K_s$. Separately, `STABLE-CUT-04` part C measured the worst-deletion multiplier for the single target $m_{123}$. The numbers below are medians across its five paired seeds.
- **30 rows, six per family.** At $r_{\min}=0$ the bank is identifiable almost surely, but $\mathbb E[K_s]=\infty$. The median target multiplier was 922,531.
- **35 rows, seven per family.** At $r_{\min}=1$ the mean of $K_s$ is finite and its second moment is infinite. The median target multiplier was 61.95.
- **40 rows, eight per family.** At $r_{\min}=2$ the second moment of $K_s$ is finite. The median target multiplier was 10.62.

<details>
<summary><strong>Saturated-Core Target-Specific Stable Dilworth (Theorem U.5) & Multi-Cut Double Descent</strong></summary>

For a fixed nonzero target $\ell\in\mathbb R^m$, take independent nondegenerate Gaussian rows in the given families, with no deletions and $p>0$. Following Gnomon A.2–A.3, define the supermodular surplus potential $F_b(S) := b(S) - \dim W(S)$ and let $S_* := \bigcup \{S : F_b(S) = \max_R F_b(R)\}$ be the unique maximal **Saturated Core** ($H_* = W(S_*)$). Then for $\ell \in H_*$, the exact critical moment exponent is:
$$q_*(b; \ell) := 1 + F_b(S_*) - \max_{R \subseteq S_* : \ell \notin W(R)} F_b(R), \qquad \mathbb{E}[\kappa(A, \ell)^p] < \infty \iff p < q_*(b; \ell).$$
**A local interpolation peak.** In ridgeless regression with two independent orthogonal Gaussian blocks, isotropic test inputs and positive independent noise variance, the expected prediction variances add. Take 100 samples and 100,000 features in one block, four samples and four features in the other. The square block alone makes expected prediction variance infinite. For a separate example of help from an orthogonal sensor, see Problem 2.4(a).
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
*Seeded check.* In this run of 4,000 draws per surplus, the largest $\kappa^2$ was about $2.27\times10^8$ at $r=0$ and $104.4$ at $r=2$. These are sample maxima. At $r=2$, $\kappa^2$ has finite mean and infinite variance.

#### When This Works — and Where It Breaks
- **Strengths:** Replaces binary "full rank" checks with the exact minimax sensitivity $\|BA^\dagger\|_2$ and tells you *where* to spend extra measurements ($+2$ per private cut).
- **Limitations & Failure Boundaries:** (1) The exact $1/\chi^2_{r+1}$ law requires independent standard Gaussian rows for this derivation. Other row laws require separate analysis. (2) Ridge regularization trades bias for variance when $\|BA^\dagger\|_2$ is huge — it controls noise amplification but cannot create zero-bias signal in $\ker(A)$.

#### Practitioner Checklist & Next Bridge
- **Check target recoverability first.** Use $\kappa(A,\ell)=\|(A^\top)^\dagger\ell\|_2$ only when $\ell\in\operatorname{row}(A)$.
- **For finite $\mathbb E[K_s^2]$ in the independent Gaussian family model**, budget at least $c(T)+s+2$ rows within each $T$ with $c(T)>0$.
- *Next:* Measurement design determines what can be recovered. In Part III, we discover that **neural network activation functions are themselves geometric measurement designs** — and classify them with a single structure theorem.

#### Sources and contributions for Chapter 6

**What we contribute.** The chapter connects a target-specific recovery bound to sensor allocation after erasures. The Gnomon treatises supply the proposed Gaussian thresholds for overlapping families and individual targets. The paired bank experiment and the orthogonal helper calculation illustrate how an extra row can stabilize a particular answer.

##### Earlier and related work

- [Roger Penrose (1955), A generalized inverse for matrices](https://doi.org/10.1017/S0305004100030401). The generalized inverse and its projection identities underlie the decoder in Theorem 6.1. E. H. Moore’s earlier work is also recognized in the name Moore–Penrose inverse.
- [Simon Foucart and Chunyang Liao (2021 preprint), Optimal Recovery from Inaccurate Data in Hilbert Spaces: Regularize, but what of the Parameter?](https://arxiv.org/abs/2111.02601). Section 1.1 places bounded observation errors and worst-case reconstruction in the optimal recovery literature. Theorem 6.1 here takes unrestricted finite-dimensional states and proves the simple case directly.
- [John I. Marden (2015), Multivariate Statistics: Old School](https://sites.stat.washington.edu/people/mdperlma/542%20Multivariate%20Analysis%20Material/Marden%20Multivariate%20book.pdf). Proposition 8.1 gives the Schur complement of a partitioned Wishart matrix. Rotate a fixed unit target to the first axis. Removing the other m − 1 columns leaves a chi-square variable with n − m + 1 degrees of freedom whose reciprocal is squared amplification.
- [Mikhail Belkin, Daniel Hsu and Ji Xu (2019 preprint), Two models of double descent for weak features](https://arxiv.org/abs/1903.07571). Theorem 1 gives the Gaussian regression risk singularity near interpolation. The example of independent orthogonal blocks adds the separate variance contributions.
- [Tamás Király (2003), Edge-connectivity of undirected and directed hypergraphs](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf). Equation (2.10) defines upper Dilworth truncation by a maximum over partitions. Proposition 2.14 credits Lovász for its supermodularity properties. This accounts for the combinatorial operation once the cut demands are known.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery: Extending Gnomon Signal Theory to Data Modeling & Unknown Pattern Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md). Section 3.2, results 14–16, states the independent Gaussian family model, the worst-deletion moment threshold on positive private cuts and the essential-catalog budget. These are project results, with the partition step inherited from truncation theory.
- [LocalSymmetry / Gnomon (2026), Neural Signal Discovery Theory: Why Neural Networks Work and How to Generalize Them to All Data Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md). Section 2.3, A.2–A.3, gives the saturated set and the target-specific surplus exponent for independent Gaussian rows. A.4 treats deletions separately. Use this definition of the exponent when reading the chapter.
- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). STABLE-CUT-04, part C, stores five paired seed runs on the even30 families. The reported target multipliers use the field kappa_m123. A finite sample cannot establish an infinite moment.

---

## Part II Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 4](https://localsymmetry.github.io/hidden-information-book/ch04.html#sources-and-contributions-for-chapter-4), [Chapter 5](https://localsymmetry.github.io/hidden-information-book/ch05.html#sources-and-contributions-for-chapter-5), [Chapter 6](https://localsymmetry.github.io/hidden-information-book/ch06.html#sources-and-contributions-for-chapter-6). The numerical examples and worked solutions are Gnomon teaching materials.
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
Assume at most one error. You receive the 7-sensor vector $y = (1, 1, 0, 1, 0, 1, 1)^\top$. Compute the syndrome $s = H y \pmod 2$, pinpoint the corrupted sensor index $j_*$, and recover the unique clean codeword $\hat c$.

**(b)** *(Whiteboard proof, $\le 5$ lines)* Using Theorem 5.1 (`CODE.U1`), prove why a probe bank with target-relevant minimum distance $d_T = 4$ can exactly recover under $(t = 1\text{ corruption},\; s = 1\text{ known erasure})$ and why at most $3$ corruptions without erasures cannot silently change the target to another valid target, yet **cannot** uniquely recover under $t = 2$ unknown corruptions.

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
1. *For $(t=1, s=1)$:* $2t + s + 1 = 2(1) + 1 + 1 = 4 \le d_T$, so deleting the $1$ erased coordinate leaves distance $\ge 3$, keeping radius-1 corruption balls for different targets disjoint (exact recovery).
2. *Protection against a silent target change:* Changing $1, 2$, or $3$ coordinates of any valid codeword moves strictly less than $d_T = 4$, so it can never land on a target-distinct valid codeword.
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

**(b) Multi-Cut Surplus Budget (`U.5`):** Under the independent Gaussian family model, a 4-family monitoring system has private dimensions $c(\{j\}) = 3$ for each family $j \in \{1, 2, 3, 4\}$ and must survive $s = 2$ adversarial row erasures. Using Stable Dilworth Truncation $N_s^{(p)} = \max_\pi \sum_{T \in \pi}(c(T) + s + \lfloor p \rfloor)$, compute the lower bounds on total rows imposed by the four singleton cuts for: (i) algebraic identifiability ($p = 0$), (ii) finite expected error ($p = 1$), and (iii) finite expected MSE ($p = 2$).

<details>
<summary><strong>Show Worked Solution (Problem 2.4)</strong></summary>

**(a) Target-Specific Conditioning & The Orthogonal Helper Miracle:**  
1. Since $A$ is square invertible with $A^{-1} = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon & -1 \\ -1 & 1 \end{pmatrix}$ and $(A^\top)^\dagger = A^{-\top}$:
   - For $\ell_1 = e_1$: $A^{-\top} e_1 = \frac{1}{\epsilon}\begin{pmatrix} 1+\epsilon \\ -1 \end{pmatrix} = \begin{pmatrix} 1001 \\ -1000 \end{pmatrix}$, so
     $$\kappa(A, e_1) = \sqrt{1001^2 + 1000^2} \approx \mathbf{1{,}414.92}.$$
   - For $\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 1)^\top$: notice row 1 of $A$ is literally $(1, 1) = \sqrt{2}\,\ell_{\mathrm{sum}}^\top$, so $A^{-\top}\ell_{\mathrm{sum}} = \frac{1}{\sqrt{2}}(1, 0)^\top$ and
     $$\kappa(A, \ell_{\mathrm{sum}}) = \frac{1}{\sqrt{2}} \approx \mathbf{0.7071} \quad (\text{about }2{,}001\times\text{ smaller than for }e_1).$$
     Global $\operatorname{cond}(A) \approx 4{,}002$ describes the worst direction, not your specific target $\ell_{\mathrm{sum}}$!
2. *Appending the orthogonal helper $(0, 1)$:* Compute the normal matrix (letting $\epsilon \to 0$ first, then checking exact $\epsilon = 10^{-3}$):
   $$A_{\mathrm{new}}^\top A_{\mathrm{new}} \approx \begin{pmatrix} 2 & 2 \\ 2 & 3 \end{pmatrix} \;\Longrightarrow\; (A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1} \approx \frac{1}{2}\begin{pmatrix} 3 & -2 \\ -2 & 2 \end{pmatrix} = \begin{pmatrix} 1.5 & -1 \\ -1 & 1 \end{pmatrix}.$$
   Retaining $\epsilon$ gives $\kappa(A_{\mathrm{new}},e_1)=\sqrt{(3+2\epsilon+\epsilon^2)/(2+\epsilon^2)}\approx 1.225153$. At $\epsilon=10^{-3}$ the exact reduction factor is $\sqrt{2{,}002{,}001\,(2+\epsilon^2)/(3+2\epsilon+\epsilon^2)}\approx 1{,}154.89$. The third reading pins down the nuisance coordinate $x_2$.

**(b) Multi-Cut Surplus Budgets:**  
Summing the four singleton requirements gives $4(3+2+r)=4(5+r)$. The counts below are lower bounds. They are exact if the balanced allocations also satisfy every larger cut. For example, they are attained for four mutually orthogonal three-dimensional families spanning $\mathbb R^{12}$.
- Algebraic identifiability ($r=0$) requires at least $4\times5=\mathbf{20}$ rows.
- A finite first moment of $K_s$ ($r=1$) requires at least $4\times6=\mathbf{24}$ rows.
- A finite second moment of $K_s$ ($r=2$) requires at least $4\times7=\mathbf{28}$ rows. Allocating all eight extra rows to Family 1 leaves the other singleton requirements unsatisfied.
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

[Sources and contributions](#sources-and-contributions-for-chapter-7)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide single-layer network with Sigmoid/$\tanh$ completely misses a symmetric ring pattern, while an equally wide bias-free ReLU network completely misses a radial shift along a ray.
> - **Hidden Cause:** Subtracting $\phi(0)$ splits every activation into a constant mode, an even channel $f_+$, and an odd channel $f_-$. Sigmoid/$\tanh$ have $f_+ \equiv 0$ (blind to even shells); ReLU has homogeneous $f_+(s) = \frac{1}{2}|s|$ and linear $f_-(s) = \frac{1}{2}s$ (collapsing radii along lines and blind to higher odd moments).
> - **Core Law:** Zero-bias ReLU probes **unoriented lines** ($R_L = \sum_{v \in L}\|v\|t_v$) + global mean $M_1$; Sigmoid/$\tanh$ probes **antipodal differences** ($D_v = t_v - t_{-v}$); SiLU/GELU probes **antipodal sums** ($P_v = t_v + t_{-v}$) + $M_1$.
> - **5-Minute Check:** Check whether your residual discrepancy is symmetric ($t_v = t_{-v}$), antipodal ($t_v = -t_{-v}$), or one-sided before choosing an activation.

#### Opening Failure & Intuition

Imagine two datasets in $\mathbb{R}^d$ — Population A and Population B — encoded by signed masses $t_v = P_A(v) - P_B(v)$ at points $v \in V$ (equivalently $P_X(v) \cdot g(v)$ for a target residual $g$). A bias-free neuron with activation $\phi : \mathbb{R} \to \mathbb{R}$ and weight vector $w$ measures
$$\mathcal{O}_\phi(t)(w) := \sum_{v \in V} t_v\,\phi(w^\top v).$$
If $\mathcal{O}_\phi(t)(w) = 0$ for every $w \in \mathbb{R}^d$, then **every linear readout of a zero-bias hidden layer using $\phi$ has the same expectation under A and B**. The discrepancy lies in $K_\phi(V)$. The output distributions can still differ.

Test two concrete 1D discrepancies on $V = \{-2, -1, 0, +1, +2\}$ (and $\{1, 2, 3\}$):
1. **Symmetric Radial Ring:** $t = (+1, -2, +2, -2, +1)$ on $\{-2, -1, 0, 1, 2\}$ ($t_v = t_{-v}$).
   - **$\tanh(wx)$ and Sigmoid $\sigma(wx)$** return **exact zero** for every $w$. Antipodal pairs cancel the odd parts, and the ring has zero total mass, cancelling the sigmoid constant.
   - **SiLU** returns $2\tanh(1)-2\tanh(1/2)\approx 0.598954$ at $w=1$, detecting the ring.
2. **One-Line Radial Balance:** $t = (+1, -2, +1)$ on $\{+1, +2, +3\}$.
   - **ReLU $\max(wx, 0)$** gives $w(1 - 4 + 3) = 0$ for $w > 0$ and $0$ for $w \le 0$ — **exact `0`** for every $w \in \mathbb{R}$!
   - **Sigmoid, $\tanh$, and SiLU** all detect it immediately (e.g., $\operatorname{SiLU}(w) - 2\operatorname{SiLU}(2w) + \operatorname{SiLU}(3w) = \frac{1}{2}w^2 + O(w^4)$).

#### Exact Mathematics Built From Basics

Center the constant at the origin $c := \phi(0)$ and split $\phi$ uniquely into three pieces:
$$\phi(s) = c + f_+(s) + f_-(s), \qquad f_+(s) := \frac{\phi(s) + \phi(-s)}{2} - c, \qquad f_-(s) := \frac{\phi(s) - \phi(-s)}{2}.$$

> **Figure 7.1 · What survives when the input changes sign?** At ±1 the two tanh responses cancel in the average. ReLU and SiLU both have odd part 0.5 at +1, but their even parts differ. All three activations vanish at the origin.

Inspect the major activations right away:
- **ReLU:** $0 + \frac{1}{2}|s| + \frac{1}{2}s$. Its odd part is purely linear ($\implies$ sees only global mean $M_1 = \sum_v t_v v$, blind to all higher odd terms like $X_1 X_2 X_3$). Its even part is positively homogeneous ($|rs| = r|s|$ for $r > 0$), collapsing every point along an unoriented line $L$ into one sum $R_L := \sum_{v \in L}\|v\|t_v$.
- **$\tanh$ / Sigmoid:** $f_+(s) \equiv 0$, while $f_-(s)$ is smooth and nonpolynomial ($\tanh(2s) \neq 2\tanh(s)$). The odd part ignores every antipodal sum $P_v = t_v + t_{-v}$. Every antipodal difference $D_v = t_v - t_{-v}$ at every distinct radius is separated! Sigmoid additionally has $c = \frac{1}{2} \neq 0$, measuring $M_0 = \sum_v t_v$.
- **SiLU / GELU / Softplus:** Odd part is purely linear ($\frac{1}{2}s \implies M_1 = 0$), while even part is smooth and nonpolynomial ($\implies$ separates every $P_v$ at every radius). Softplus has $c = \log 2 \neq 0$ (seeing origin mass $t_0$); SiLU and GELU have $c = 0$ (leaving $t_0$ invisible).

> **[Figure 7.2 · Does a zero at one weight imply zero at every weight?](https://localsymmetry.github.io/hidden-information-book/ch07.html#fig-cancellation)** The ring has five masses along one diameter. Each mark gives the mass at the position below it. At w = 0 all three probes read zero. At w = 1, tanh cancels within each pair. ReLU cancels across radii, giving −2 + 2. The two SiLU subtotals give −0.924234 + 1.523188 ≈ 0.598954. On the ray, ReLU gives 1 − 4 + 3 = 0. A nonzero reading proves visibility. A sweep of zeros still needs a cancellation argument.

On a single line the line sum and the global first moment together recover the two ray sums. To see what depth buys us, we need several lines whose first moments cancel. Try three diameters of the same circle.

> **Figure 7.3 · Which activations can tell the two triangles apart?** Around the unit circle place six equally spaced points starting at (1, 0). Alternate +1 and −1. The positive and negative vertices form two equilateral triangles with the same center. Each line balances, yet each ray carries +1 or −1. The two triangles have opposite masses on each diameter. The antipodal differences are ±2 and the sums are zero. With zero bias, tanh, sigmoid and two ReLU hidden layers can detect the discrepancy. One ReLU layer, SiLU and GELU miss it.

#### When This Works — and Where It Breaks
- **Strengths:** Explains the exact geometric blind spots of every standard zero-bias activation in three lines of high-school algebra.
- **Limitations & Failure Boundaries:** This chapter analyzes a *single zero-bias layer* over unrestricted weights $w \in \mathbb{R}^d$; Chapters 9–10 show what changes when you add biases, multiplicative gates, depth, or bounded weight distributions.

#### Practitioner Checklist & Next Bridge
- **Remember the three geometric quotients:** unoriented lines (ReLU even), oriented rays (deep bias-free ReLU), and radius-resolved antipodal pairs $\{v, -v\}$ (Sigmoid/$\tanh$ odd, SiLU/GELU even).
- *Next:* Can we classify **every** continuous activation $\phi \in C(\mathbb{R})$ — including $\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, compact bumps, and exotic curves — with one single structure theorem? Chapter 8 proves it.

#### Sources and contributions for Chapter 7

**What we contribute.** We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

##### Earlier and related work

- [Héctor J. Sussmann (1992), Uniqueness of the weights for minimal feedforward nets with a given input-output map](https://doi.org/10.1016/S0893-6080%2805%2980037-1). The main theorem identifies irreducible single-hidden-layer tanh networks up to sign changes and permutations. Reading the signed input points as neuron weights gives the antecedent for tanh contrasts. The logistic case follows by centering and rescaling.
- [Yedi Zhang, Andrew Saxe and Peter E. Latham (2025), When Are Bias-Free ReLU Networks Effectively Linear Networks?](https://arxiv.org/abs/2406.12615). Theorem 1 and Corollary 2 give the linear-plus-even restriction for a bias-free ReLU network with one hidden layer. Applied to a signed contrast, the odd part measures its first moment.
- [Jamie Simon (2025), A complete characterization of the expressivity of shallow, bias-free ReLU networks](https://jamiesimon.io/blog/the-expressivity-of-shallow-relu-nets/). This expository note gives the converse in uniform approximation on the sphere. It explains why an even angular signal can survive while radial information is lost.
- [Dan Hendrycks and Kevin Gimpel (2016), Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415). Section 2 gives the Gaussian CDF and sigmoid gates defining GELU and SiLU. Their parity decompositions here follow by reflection.
- [Elfwing, Uchibe & Doya (2017 preprint), Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning](https://arxiv.org/abs/1702.03118). Defines the sigmoid-weighted linear unit. The signed-mass examples here use that activation.

---

## Chapter 8 — A General Theory of What an Activation Can See
### *The Activation Structure Theorem (`ACT.MASTER` Part I), Four Radial Regimes, One-Sided Smooth Rigidity, and Log-Periodic Counterexamples*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-8)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Ad-hoc activation proofs break down whenever a new activation appears ($\mathrm{ReLU}^k$, ELU, HardSwish, $\sin$, $e^{-1/s^2}$), or a tempting folklore rule ("infinite-dimensional span means full separation") turns out to be false.
> - **Hidden Cause:** Different lines can only interact via polynomials; along a single line, nonpolynomial curves fall into four distinct radial dilation regimes — including sneaky log-periodic curves with infinite span that still collapse selected radii!
> - **Core Law (`ACT.1` & `ACT.1g+`):** If both centered parity profiles admit complete integer-power expansions at $0^+$ (for instance, if the activation is smooth up to zero separately from both sides), each parity channel on $s \ge 0$ is **either** a global polynomial (retaining exact power moments) **or** automatically **DIP** (separating every distinct radius on every line).
> - **5-Minute Check:** Write $f_+(s)$ and $f_-(s)$ for $s \ge 0$. Is it a polynomial on $[0, \infty)$? If not (and smooth at $0^+$), that parity channel separates every radius automatically!

#### Opening Failure & Intuition

You might guess that once a centered parity curve $f(s)$ has an infinite-dimensional span of stretched copies $\{f(rs) : r > 0\}$, distinct radii can never collide. **Counterexample (`ACT.1d`):** Take the continuous, nonpolynomial function
$$f(s) = |s|^{1.3}\exp\bigl(\cos(2\pi\log_2 |s|)\bigr) \quad (s \neq 0), \qquad f(0) = 0.$$
Its dilations span an **infinite-dimensional** space, yet substituting $2s$ shifts $\log_2|s|$ by $+1$, leaving $\cos(2\pi\log_2|s|)$ unchanged:
$$f(2s) = 2^{1.3} f(s) \qquad \forall s \in \mathbb{R}!$$
Putting mass $+2^{1.3}$ at $r = 1$ and $-1$ at $r = 2$ gives **exact zero** (`1.60e-15` in FP64)! Even subtler (`ACT.1e`): adding a base-2 and base-3 log-periodic wave $f = f_2 + f_3$ ($p \neq q$) has no nontrivial positive rescaling symmetry $f(as) = cf(s)$ with $a>0$, $a\ne 1$, yet still obeys a 4-radius collision $(D_2 - 2^p I)(D_3 - 3^q I)f = 0$ (`1.52e-15`)! No finite smoothness $C^K(\mathbb{R})$ rules this out (`ACT.1l`).

#### Exact Mathematics Built From Basics

Let the nonzero points of $V \subset \mathbb{R}^d$ lie on $q$ distinct unoriented lines $L_1, \dots, L_q$ with unit representatives $u_1, \dots, u_q$. Define the 1D line profiles $h_{\ell,+}(s) = \sum_r p_{\ell r} f_+(rs)$ and $h_{\ell,-}(s) = \sum_r d_{\ell r} f_-(rs)$ where $p_{\ell r} = t_{r u_\ell} + t_{-r u_\ell}$ and $d_{\ell r} = t_{r u_\ell} - t_{-r u_\ell}$.

> **Figure 8.1 · Can we add all the masses on the same circle?** Place +1 at both ends of the horizontal diameter of a unit circle and −1 at both ends of the vertical diameter. The two antipodal sums are +2 and −2. Point a ReLU probe to the right. Only the rightmost point contributes, giving +1. Point it up and the answer is −1. Pooling the whole circle would erase both readings. This is why the profile keeps a line index as well as a radius.

> **Theorem 8.1 (Exact Activation Quotient Theorem — `ACT.1`, Finite-Set Zero-Bias Classification).**
> *For any finite set $V \subset \mathbb{R}^d$ and continuous activation $\phi \in C(\mathbb{R})$, $t \in K_\phi(V)$ **if and only if**:*
> 1. **Constant mode:** $\phi(0) M_0 = 0$ (and if all $p_{\ell r} = 0$, then $M_0 = t_0$ — `[FORMALIZED]` `origin_vanish_of_antipodal_sum`).
> 2. **Line-local radial quotient:** For every line $\ell$ and parity $\sigma \in \{+, -\}$, $h_{\ell,\sigma} \in \mathcal{P}_{\le q-2}$ (interpreted as $\{0\}$ if $q = 1$).
> 3. **Global angular polynomial compatibility:** Writing $h_{\ell,\sigma}(s) = \sum_{j=1}^{q-2} a_{\ell,\sigma,j} s^j$, every surviving degree $j$ obeys $\sum_{\ell=1}^q a_{\ell,\sigma,j} u_\ell^{\otimes j} = 0$.

*Whiteboard proof sketch of line decoupling (`ACT.1a`):* For each $j \neq i$, pick $a_j \perp u_j$ with $u_i^\top a_j = 1$. Applying the $q - 1$ finite-difference operators $\Delta_{s_j a_j} H(w) = H(w + s_j a_j) - H(w)$ annihilates every line $\ell \neq i$, leaving $\Delta_{s_1}\cdots\Delta_{s_{q-1}} h_i(x) = 0$ — forcing continuous $h_i$ to be a polynomial of degree $\le q - 2$. **Lines can talk to each other ONLY through ordinary polynomials.**

Call a centered parity channel $f$ **DIP (Dilation-Independent modulo Polynomials)** if $\sum_i a_i f(r_i s) \in \mathcal{P}$ ($0 < r_1 < \dots < r_m$) forces all $a_i = 0$. Every continuous parity channel falls into **Four Exact Regimes**:
1. **Polynomial** ($f(s) = \sum_{j \in J} c_j s^j$) $\implies$ imposes global tensor moments $M_j = 0$.
2. **Finite-Dimensional Nonpolynomial Dilation Module (`ACT.1c`):** $\dim\operatorname{span}\{f(r\cdot)\} < \infty \iff f(s) = \sum_\lambda s^\lambda P_\lambda(\log s)$ on $s > 0$ ($\operatorname{Re}\lambda > 0$). Match the ordinary polynomial terms of the correct parity globally. The remaining terms impose finitely many power and log-power moments per line.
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
| **ReLU / LeakyReLU** ($0\le\alpha<1$ for the negative slope) | $\propto s$ | $\propto s$ | All $R_L^{(1)} = 0, M_1 = 0$ | One-sided directional spread & hinges | Higher odd moments; within-line radii |
| **$\mathrm{ReLU}^k$ (integer $k \ge 1$)** | $\frac{1}{2}s^k$ | $\frac{1}{2}s^k$ | $M_k = 0$ + opp.-parity $R_L^{(k)} = 0$ | Degree-$k$ directional spread | Collapses within-line radii to 1 moment |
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

#### Sources and contributions for Chapter 8

**What we contribute.** We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

##### Earlier and related work

- [Martin D. Buhmann and Allan Pinkus (1999), Identifying Linear Combinations of Ridge Functions](https://doi.org/10.1006/aama.1998.0623). The uniqueness argument for sums of ridge functions gives the polynomial ambiguity behind ACT.1a. Here the directions are input lines and the variable is the neuron weight.
- [Allan Pinkus (2013), Smoothness and uniqueness in ridge function representation](https://doi.org/10.1016/j.indag.2012.10.004). Proposition 3.1 gives the precise degree bound q − 2 for a vanishing sum in q pairwise nonparallel directions. Theorem 8.1 applies it separately to the two parities and writes the remaining polynomial cancellation as tensor equations.
- [P. M. Anselone and J. Korevaar (1964), Translation invariant subspaces of finite dimension](https://doi.org/10.1090/S0002-9939-1964-0169048-7). Their classification by exponential polynomials becomes the finite dilation-span classification in ACT.1c under s = exp(x). One finite relation between translates need not imply finite-dimensional span.
- [Didier Sornette (1998), Discrete scale invariance and complex dimensions](https://arxiv.org/abs/cond-mat/9707012). The review explains log-periodic modulation of power laws under discrete rescaling. ACT.1e and Exercise 3.1 turn that known symmetry into explicit invisible signed contrasts.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). Theorems 2–5 use finite differences and obtain strict positivity without biases under a nonproportionality hypothesis. The same-line radial relations treated here fall outside that hypothesis.
- [Leyang Zhang, Yaoyu Zhang and Tao Luo (2023), Geometry and Local Recovery of Global Minima of Two-layer Neural Networks at Overparameterization](https://arxiv.org/abs/2309.00508). The analytic activation assumptions and associated neuron independence argument already exploit infinitely many nonzero Taylor coefficients of both parities. Theorem 8.2 treats a single half-line profile with a full asymptotic expansion and also handles flat remainders.

---

## Chapter 9 — What Biases and Gates Change
### *Affine Lifting, Gating Pullback, SwiGLU Parity Flip, and the Deep ReLU Ray Wall*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-9)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Adding a learnable bias eliminates every continuous nonpolynomial activation's kernel, adding a SwiGLU gate suddenly unlocks odd 3-way interactions, yet stacking 100 bias-free ReLU layers STILL cannot detect the contrast $2F(v)-F(2v)$.
> - **Hidden Cause:** Variable bias lifts every point onto its own line $(v, 1) \in \mathbb{R}^{d+1}$; multiplicative gating pulls back masses via $g \odot t$ (flipping $P \leftrightarrow D$); and bias-free ReLU remains positively homogeneous at *every* depth.
> - **Core Law (`ACT.2a–2g`):** Variable bias kills $K_\phi$ for all continuous nonpolynomial $\phi$; linear gating swaps $P \leftrightarrow D, M_j \mapsto M_{j+1}$; arbitrary-depth bias-free ReLU is forever stuck at the oriented-ray quotient, while depth-2 bias-free SiLU/GELU separates every nonzero point.
> - **5-Minute Check:** Never assume deep bias-free ReLU networks can separate radial shells along the same ray; include explicit biases, normalization, or non-homogeneous activations (SiLU/GELU/SwiGLU).

#### Opening Failure & Intuition

If zero-bias ReLU collapses lines, Sigmoid misses even shells, and SiLU misses odd interactions, what happens when we switch on the three architectural levers of real deep learning: **biases**, **multiplicative gates (SwiGLU/GEGLU)**, and **depth**? Each obeys a crisp functorial law.

#### Exact Mathematics Built From Basics

1. **Variable Bias as Affine Lifting (`ACT.2a`):** Rewrite $w^\top v + b = \widetilde w^\top \widetilde v$ with $\widetilde w = (w, b)$ and $\widetilde v = (v, 1) \in \mathbb{R}^{d+1}$. Can two distinct points $(v_1, 1)$ and $(v_2, 1)$ lie on the same line through the origin in $\mathbb{R}^{d+1}$? No: $(v_2, 1) = \lambda(v_1, 1) \implies \lambda = 1 \implies v_2 = v_1$. Thus every distinct point gets its own private line, and Theorem 8.1 immediately forces $\bigcap_{b\in\mathbb R}K_{\phi(\cdot+b)}(V)=\{0\}$ for every continuous nonpolynomial $\phi$!
   - *Single Fixed Offset Trap (`ACT.2b`):* Fixing one constant $b$ replaces $\phi(s)$ by $\psi_b(s) = \phi(s+b)$, giving a trivial kernel on **every finite set, including sets containing the origin**, iff $\phi(b) \neq 0$ and both parity channels of $\psi_b$ are DIP. For necessity, a nontrivial dilate relation yielding a polynomial can be turned into a zero relation. Apply $\prod_{j=0}^{m}(D_2-2^j I)$ for a polynomial of degree at most $m$, where $D_2 h(s)=h(2s)$. The largest surviving dilation has a unique nonzero coefficient. Place the resulting masses on opposite rays with the chosen parity. A single prescribed set may require less. For $\sin(s + b) = \sin b\cos s + \cos b\sin s$, choosing $b = \pi/2$ kills the odd channel (rank drops `7 → 4` on $\{-3,\dots,3\}$), and $b = \pi$ kills the even channel (rank `3`).
2. **Multiplicative Gating as Parity-Flipping Pullback (`ACT.2c–2d`, `[FORMALIZED]` `silent_gate_iff`):**
   $$\sum_v t_v\bigl(g(v)\phi(w^\top v)\bigr) = \sum_v \bigl(g(v)t_v\bigr)\phi(w^\top v).$$
   For $g_u(v)=u^\top v$, the gated signal has $P_v(g_u\odot t)=(u^\top v)D_v(t)$ and $M_1(g_u\odot t)=M_2(t)u$. With **all** $u$ available, SwiGLU is silent precisely when $D_v=0$ for every nonzero pair and $M_2=0$. With **one** fixed $u$, only the displayed products have to vanish. Adjoin one gated family to the ungated SiLU probes with $g(v)\ne g(-v)$ on every nonzero pair. Then $P_v(t)=P_v(g\odot t)=0$ gives an invertible two-by-two system on each pair.
3. **The Deep Bias-Free ReLU Ray Wall (`ACT.2f–2g`, `[FORMALIZED]` `pos_homog_comp`, `pos_homog_ray_blind`):**
   Because $\operatorname{ReLU}(cx) = c\operatorname{ReLU}(x)$ for all $c \ge 0$, **every bias-free ReLU network of arbitrary width and arbitrary depth remains positively homogeneous**: $F(rv) = r F(v)$ ($r \ge 0$). Two hidden layers allow independent values on distinct unit directions. At every depth, any ray-balanced pair like $t_v = +2, t_{2v} = -1$ produces **exact `0.0`** (`0.0` across 5 random layers in FP64)! By contrast, **two hidden layers of bias-free SiLU or GELU** separate every nonzero point (`ACT.2g`). To see this, choose $w$ with distinct nonzero projections $p_v=w^\top v$ on the nonzero inputs. The first layer returns $(\phi(p_v),\phi(-p_v))$. The coordinate difference equals $p_v$, and the sum is strictly positive. These vectors are distinct, nonzero and never antipodes, so the second layer separates the masses by Chapter 7.

> **Figure 9.1 · Can a second ReLU layer pick out just one vertex?** Use the six vertices of Figure 7.3. From the positive parts of x, −x, y and −y in the first hidden layer, form F(x, y) = ReLU(x − |y|) in the second. At v = (1, 0) the probe returns 1. At the other five vertices it returns zero. Now put +2 at v and −1 at 2v. Every bias-free ReLU network gives 2F(v) − F(2v) = 0, however many layers we use.

#### When This Works — and Where It Breaks
- **Strengths:** Gives exact architectural separation rules for biases, gates, and depth without hand-waving.
- **Limitations & Failure Boundaries:** Check homogeneity again after adding biases, normalization or other activations. The sphere of radius $\sqrt d$ describes the normalized vector before any learned affine map, at zero stabilizer and nonzero denominator. A residual sum need not lie on that sphere. A trivial kernel alone gives no sample guarantee.

#### Practitioner Checklist & Next Bridge
- **Use SwiGLU/GEGLU when you want odd/higher-order interaction visibility without sacrificing smooth gradients.**
- **Never expect bias-free ReLU depth to fix within-ray radial blindness.**
- *Next:* How large is the signal from one visible contrast? Chapter 10 compares squared correlations and derives the RMSNorm Jacobian used in Chapter 17.

#### Sources and contributions for Chapter 9

**What we contribute.** We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers.

##### Earlier and related work

- [Moshe Leshno, Vladimir Ya. Lin, Allan Pinkus and Shimon Schocken (1993), Multilayer feedforward networks with a nonpolynomial activation function can approximate any function](https://doi.org/10.1016/S0893-6080%2805%2980131-5). The main density theorem with variable thresholds implies separation on any finite set for continuous nonpolynomial activations. With only finitely many points, a dense linear subspace of the response vectors already spans the whole space.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). The discussion after Theorem 2 explicitly appends a constant coordinate to make distinct inputs nonproportional. This is the lifting used in ACT.2a. A fixed offset gives a different family of probes.
- [Yann N. Dauphin, Angela Fan, Michael Auli and David Grangier (2017), Language Modeling with Gated Convolutional Networks](https://proceedings.mlr.press/v70/dauphin17a.html). Section 2 introduces the gated linear unit as a product of two branches. The multiplication of the signed masses by a fixed gate is the dual description of that operation.
- [Noam Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). The GLU variants include GEGLU and SwiGLU. The chapter analyzes their bias-free form with independently variable linear projections.
- [Stefan Bamberger, Reinhard Heckel and Felix Krahmer (2023), Approximating Positive Homogeneous Functions with Scale Invariant Neural Networks](https://arxiv.org/abs/2308.02836). Theorem 2.5 covers the approximation of continuous positively homogeneous functions with at least two hidden layers, including bias-free ReLU. On a finite set this gives separation between distinct oriented rays subject to the homogeneity constraint.

---

## Chapter 10 — Why a Tiny Direction Can Dominate a Network
### *Normalized Probe Gain, $199\times$ Outlier Dominance, Small-Bias Collapse, and RMSNorm Angular Sensitivity*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-10)

> **TL;DR — Diagnostic Card**
> - **Symptom:** In a symmetric mixture with 1% outliers, the ratio of squared correlations for a steep $\tanh$ probe and a ReLU probe approaches 199 in a joint limit. Small positive biases can lose rank on a weight grid. Small-RMS keys can amplify tangential errors.
> - **Hidden Cause:** Statistical SNR is governed by the **variance-normalized probe Gram** $C_\phi$ (not binary rank); unbounded ReLU lets 1% outliers hijack variance; tiny bias $b$ leaves a $\Theta(b)$ rarity bottleneck; and RMSNorm amplifies tangential perturbations by $1/r(k)$ while crushing radial changes!
> - **Core Law (`ACT.3a–3j` & RMSNorm Jacobian):** $\mathbb{E}_{\omega\sim\mu}\mathrm{SNR}_\omega^2 = \frac{n\theta^2}{\sigma^2}\langle g, C_\phi g\rangle$; in the seven-point continuum example, small-bias conditioning decays as $s_{\min} = \Theta(b^{3/2})$ raw and $\lambda_{\min}(C_b) = \Theta(b)$ normalized; $DN(k) = \frac{I}{r(k)} - \frac{kk^\top}{d r(k)^3}$.
> - **5-Minute Check:** Check input outlier tails before using unbounded activations, never rely on tiny near-zero biases for radial separation, and inspect *post-RMSNorm cosine error* rather than raw pre-norm MSE alone.

#### Opening Failure & Intuition

If both ReLU and sigmoid have trivial kernels with freely varying biases, why might a particular probe work much better on a given dataset?

Algebraic visibility asks whether some probe responds. Normalized gain measures how much of a particular contrast a chosen probe captures. A sample interpretation requires a noise model and a statistic.

#### Exact Mathematics Built From Basics

##### 1. Normalized Probe Gain $C_\phi$ & Three-Point Dominance (`ACT.3a`, `ACT.4a`)
Fix $n$ design points and use the empirical inner product $\langle u,v\rangle=n^{-1}\sum_i u_i v_i$. Center $g$ and scale it to unit variance. In $Y_i=\theta g_i+\varepsilon_i$, take conditionally independent mean-zero errors of variance $\sigma^2$. Center each nonconstant $h_\omega(X)=\phi(w^\top X+b)$ and divide by its standard deviation to get $a_\omega$. For a probe fixed independently of the errors, $\langle a_\omega,Y\rangle$ has variance $\sigma^2/n$ and squared signal-to-noise ratio $n\theta^2G_\omega(g)/\sigma^2$, where $G_\omega(g)=\langle g,a_\omega\rangle^2$. Averaging over probes gives $\mathbb E_\mu G_\omega(g)=\langle g,C_\phi g\rangle$ with $C_\phi=\mathbb E_\mu[a_\omega\otimes a_\omega]$. The following population correlations use the stated input laws instead of empirical averages.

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
- **Outliers:** For symmetric $X$ with $|X|=1$ with probability $1-\eta$ and $|X|=R$ with probability $\eta=0.01$, take $g(X)=\operatorname{sign}(X)$. Write $m_j=\mathbb E|X|^j$. Then $\rho_{\rm ReLU}^2=m_1^2/(2m_2-m_1^2)\to\eta/(2-\eta)$ as $R\to\infty$. For $\tanh(aX)$, $\rho^2=(\mathbb E\tanh(a|X|))^2/\mathbb E[\tanh^2(a|X|)]$. As both $R$ and $a$ tend to infinity, the ratio of these squared correlations approaches $(2-\eta)/\eta=199$. This compares two probes on a specified target.
- **Small-bias conditioning:** Give $V=\{-3,\dots,3\}$ and $w\in[-1,1]$ their uniform laws. Let $A_bt(w)=\sum_{x\in V}t_x(wx+b)_+$ and form $C_b$ from the features centered and standardized over $V$, ignoring $w=0$ of measure zero. As $b\downarrow0$, $s_{\min}(A_b)=\Theta(b^{3/2})$ and $\lambda_{\min}(C_b|_{\mathbf1^\perp})=\Theta(b)$.
   - **Lower bounds:** Substitute $w=bt$ on $|w|\le2b$. The seven profiles $(1+tx)_+$ are independent on $[-2,2]$ because the six nonconstant ones have distinct interior kinks and the seventh is constant. Their Gram matrix is positive definite. The raw squared gain therefore has a lower bound of order $b^3$ from amplitude $b$ and interval width $4b$. Standardization cancels the amplitude and the centered features span the contrast space, giving a lower bound of order $b$ there.
   - **Upper bounds:** For $|w|\ge b$ the feature lies in the span of $x_+,(-x)_+,\mathbf1_{x\ge0},\mathbf1_{x\le0}$. Choose a unit contrast orthogonal to these four vectors and the constant. Only $|w|<b$ contributes, with amplitude $O(b)$ raw and $O(1)$ standardized. This proves both rates. On a symmetric grid of step $\Delta$ containing zero and at least two positive weights, $0<b\le\Delta$ leaves exactly those four independent directions and the constant, hence raw rank five.

##### 3. RMS Normalization and Angular Sensitivity (Direct Bridge to Chapter 17!)
Qwen3 uses QK-Norm in addition to pre-normalization. For a head that normalizes its key $k$ by stabilized RMS, first omit the learned gain and write
$$N(k) := \frac{k}{r(k)}, \qquad r(k) := \sqrt{\|k\|_2^2 / d + \epsilon}.$$
Differentiate $N(k)$ directly using the product and chain rules:
$$DN(k) = \frac{I}{r(k)} - \frac{k k^\top}{d\,r(k)^3}.$$
Test its action on two orthogonal perturbation directions:
- **Tangential perturbation ($h \perp k$):** $DN(k)h = \mathbf{\frac{h}{r(k)}}$! A token whose pre-norm RMS $r(k)$ is $10\times$ smaller has its directional perturbations **amplified $10\times$**!
- **Radial perturbation (parallel to $k$):** $DN(k)k = \frac{\epsilon}{r(k)^3} k \to \mathbf{0}$ as $\epsilon \to 0$: radial scale changes vanish while angular changes survive!

> **Figure 10.1 · What happens to the same sideways error on a smaller key?** Draw a circle centered at zero through the tip of the key. From the tip, draw two equal steps, one tangent to the circle and one along the outward radius. For a tangential perturbation, reducing the stabilized RMS from 1 to 0.1 multiplies the local gain by ten. The radial gain is ε/r³ and vanishes at zero stabilizer for a nonzero key.

With a learned gain vector $\gamma$, the Jacobian becomes $\operatorname{diag}(\gamma)DN(k)$. Chapter 17 tests the downstream effect in a particular model. Its measured trace share and loss change require data beyond this local derivative.

#### When This Works — and Where It Breaks
- **Strengths:** Bridges algebraic rank cleanly to finite-sample SNR, outlier robustness, bias conditioning, and RMSNorm amplification.
- **Limitations & Failure Boundaries:** No single activation dominates globally (`ACT.MASTER` boundary): if the true target *is* proportional to magnitude $|X|$ rather than $\operatorname{sign}(X)$, odd $\tanh$ has zero correlation on a symmetric input law, while ReLU can respond. Likewise, RMSNorm amplification cuts both ways — it rescues tiny-RMS signals from vanishing, while also amplifying quantization noise on tiny-RMS keys.

#### Practitioner Checklist & Next Bridge
- **Pair activation choice to tail geometry** (bounded activations or normalization for outlier-contaminated sign contrasts; hinges for one-sided magnitude signals).
- **Inspect post-RMSNorm cosine error alongside raw MSE** whenever analyzing normalized layers.
- *Next:* Chapter 11 finishes Part III with the exact calculus identity showing *how* an activation's second derivative $\phi''$ acts as a threshold filter, linking Radon curvature, Hermite spectra, and Walsh finite differences.

#### Sources and contributions for Chapter 10

**What we contribute.** We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

##### Earlier and related work

- [Francis Bach (2017), On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions](https://jmlr.org/papers/v18/15-178.html). Section 2, especially the integral-operator factorization on page 5, gives the operator construction for random features. The chapter applies it to centered, variance-normalized scalar probes.
- [Biao Zhang and Rico Sennrich (2019), Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). The RMSNorm definition and its gradient analysis precede this exercise. The displayed Jacobian differentiates the stabilized map before the learned gain.
- [Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar and Yuxuan Chen (2020), Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245). The attention modification normalizes queries and keys by their Euclidean lengths with a learned logit scale. It provides context for angular sensitivity. Its scaling differs from the stabilized RMS map in Exercise 3.4.
- [Mostafa Dehghani et al. (2023), Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442). The query-key normalization intervention uses LayerNorm for training stability. An RMS-only Jacobian applies to architectures that specifically use RMS normalization.
- [Qwen Team (2025), Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). Section 2 describes Qwen3 pre-normalization and QK-Norm. The trace share and quantization effects in Chapter 17 belong to the book’s own experiment.

---

## Chapter 11 — Curvature, Frequencies, and Hidden Interactions
### *Radon Curvature Transfer, Hermite Spectra, and Walsh Finite Differences*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-11)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Zero-bias ReLU misses odd contrasts orthogonal to linear functions. On three-bit parity, one parent-gated probe has a quadratic raw coefficient in the input scale, while the specified $\tanh$ probe has a cubic coefficient.
> - **Hidden Cause:** Once a discrepancy annihilates constant and linear functions, its response is a signed integral of hinge responses against curvature. Gaussian and uniform binary inputs also admit orthogonal degree expansions.
> - **Core Law (`ACT.3d–3f`):** $\int \phi(z)\,d\nu_w(z) = \int H_w(s)\,\phi''(s)\,ds$; Gaussian modes scale by $c_k = \mathbb{E}[\phi^{(k)}(Z)]/\sqrt{k!}$; binary cube correlations follow iterated finite differences $\prod_{i\in S}\delta_{w_i}\phi$.
> - **5-Minute Check:** Inspect $\phi''(s)$ (even vs. odd, localized vs. global) to know immediately which thresholds and parity orders an activation sees.

#### Opening Failure & Intuition

Which threshold responses does a smooth activation combine? Which parity orders survive on Gaussian input or on a uniform cube? These questions use different representations of the same probe.

#### Exact Mathematics Built From Basics

1. **Activation curvature as a threshold filter** (`ACT.3d`): Let $\nu_w$ be a compactly supported signed measure on the projection $z=w^\top x$ with $\int d\nu_w=\int z\,d\nu_w=0$. Its hinge sweep $H_w(s)=\int(z-s)_+\,d\nu_w(z)$ has compact support and $H_w''=\nu_w$. The order-two Peano kernel formula gives, for continuous $\phi$ with locally finite signed second derivative,
   $$\int\phi(z)\,d\nu_w(z)=\int H_w(s)\,d\phi'(s).$$
   Here $d\phi'$ is the distributional second derivative, equal to $\phi''(s)\,ds$ for smooth activations.
   - **ReLU:** Curvature is a unit atom at zero, shifted to $-b$ by an offset $b$. A zero-bias ReLU is blind to an odd signed contrast with zero first moment because $\operatorname{ReLU}(z)=(z+|z|)/2$. A skewed distribution can also change $\mathbb E|Z|$, so skewness alone does not determine this response.
   - **Softplus:** $\phi'' = \sigma'(s) > 0$ (bell-shaped positive hinge average).
   - **Sigmoid / $\tanh$:** The second derivative is odd, with positive curvature on the negative half-line and negative curvature on the positive half-line.
   - **GELU:** $\phi''(s) = (2 - s^2)\varphi(s)$ (even Gaussian-weighted curvature, FP64-verified to `3.43e-9`).
   - **Exponential:** $\phi''(s) = e^s$ (exponentially focuses on the largest positive projections — foreshadowing Chapter 19!).
2. **Gaussian Hermite & Binary Walsh Spectra (`ACT.3e–3f`):**
   - For $X\sim\mathcal N(0,I_d)$, $\|w\|=1$, and square-integrable target and probe, put $Z=w^\top X$ and $h_k=\operatorname{He}_k/\sqrt{k!}$ using probabilists’ Hermite polynomials. Then $\mathbb E[g(X)\phi(Z)]=\sum_{k\ge0}c_k\mathbb E[g(X)h_k(Z)]$ with $c_k=\mathbb E[\phi(Z)h_k(Z)]$. Gaussian integration by parts gives $c_k=\mathbb E[\phi^{(k)}(Z)]/\sqrt{k!}$ when justified. For ReLU, $c_{2m+1}=0$ for $m\ge1$ and $|c_{2m}|\asymp m^{-5/4}$.
   - For sigmoid and $\tanh$, all positive even orders vanish. The constant coefficient is $1/2$ for sigmoid and zero for $\tanh$. Every odd order survives. Indeed, with $\widehat f(\xi)=\int e^{-i\xi x}f(x)\,dx$, substituting $u=\sigma(x)$ gives $\widehat{\sigma'}(\xi)=\int_0^1u^{-i\xi}(1-u)^{i\xi}\,du=|\Gamma(1+i\xi)|^2>0$. Hence $\mathbb E[\sigma^{(2m+1)}(Z)]=(-1)^m(2\pi)^{-1}\int \xi^{2m}\widehat{\sigma'}(\xi)e^{-\xi^2/2}\,d\xi\ne0$. The same argument applies to $\tanh x=2\sigma(2x)-1$.
   - On the **uniform** binary cube, $\mathbb E[\chi_S(X)\phi(b+w^\top X)]=\mathbb E_{X_{S^c}}[(\prod_{i\in S}\delta_{w_i})\phi(b+\sum_{j\notin S}w_jX_j)]$ with $\delta_a f(z)=(f(z+a)-f(z-a))/2$. For $g=X_1X_2X_3$ and $T=X_1+X_2+X_3$, the raw coefficients of $\operatorname{ReLU}(aT)$ and $\operatorname{SiLU}(aT)$ vanish. Direct averaging gives $\mathbb E[g\tanh(aT)]=(\tanh(3a)-3\tanh a)/4=-2a^3+O(a^5)$ and $\mathbb E[gX_1\operatorname{SiLU}(a(X_2+X_3))]=(a/2)\tanh(a)=a^2/2+O(a^4)$. The parent multiplier $X_1$ stays at unit scale.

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
- **Limitations & Failure Boundaries:** The hinge argument needs the stated support or suitable tail control. The Hermite argument uses a standard Gaussian projection. Whitening sets second moments but does not generally restore Gaussian orthogonality.

#### Practitioner Checklist & Next Bridge
- **Match $\phi''$ to your residual geometry** (localized kink vs. odd contrast vs. smooth even bell vs. multiplicative gate).
- *Next:* Part III mapped what a static bank of neurons can see. **Part IV** turns on gradient descent and shows what networks actually *learn* first — and how to prove your discovery is real.

#### Sources and contributions for Chapter 11

**What we contribute.** We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

##### Earlier and related work

- [Giuseppe Peano (1913), Resto nelle formule di quadratura espresso con un integrale definito](https://dolecki.perso.math.cnrs.fr/dolecki_greco_pro_Peano_II.pdf). Peano’s order-two kernel formula is the hinge integral in ACT.3d after the signed functional annihilates constants and linear terms. The link points to the historical account by Dolecki and Greco, page 12 and reference 48, which identifies the original, pp. 562–569.
- [Amit Daniely, Roy Frostig and Yoram Singer (2016), Toward Deeper Understanding of Neural Networks: The Power of Initialization and a Dual View on Expressivity](https://arxiv.org/abs/1602.05897). The normalized Hermite discussion on page 15 gives the orthonormal convention for Gaussian activation expansions. Correlating with a target keeps the signed coefficients. A dual kernel uses their squares.
- [Surbhi Goel, Sushrut Karmalkar and Adam Klivans (2019), Time/Accuracy Tradeoffs for Learning a ReLU with respect to Gaussian Marginals](https://arxiv.org/abs/1911.01462). Claim 1 computes the univariate ReLU Hermite coefficients. The odd orders above one vanish.
- [Surbhi Goel, Aravind Gollakota, Zhihan Jin, Sushrut Karmalkar and Adam Klivans (2020), Superpolynomial Lower Bounds for Learning One-Layer Neural Networks using Gradient Descent](https://arxiv.org/abs/2006.12011). Lemma A.2 reproduces the ReLU expansion. Remark A.11 explicitly leaves nonvanishing of every odd sigmoid coefficient unproved there. The Fourier calculation in the chapter supplies a separate justification.
- [Mo Zhou and Rong Ge (2024), How does Gradient Descent Learn Features – A Local Analysis for Regularized Two-Layer Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf). Lemma A.1 gives the explicit ReLU coefficients and Stirling estimate. The exponent −5/4 concerns the nonzero even subsequence under orthonormal normalization.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Definition 2.16 and Proposition 2.19 give the discrete derivative and its Fourier action. Iterating and averaging on the uniform cube yields the Walsh finite-difference formula used here.

---

## Part III Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 7](https://localsymmetry.github.io/hidden-information-book/ch07.html#sources-and-contributions-for-chapter-7), [Chapter 8](https://localsymmetry.github.io/hidden-information-book/ch08.html#sources-and-contributions-for-chapter-8), [Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html#sources-and-contributions-for-chapter-9), [Chapter 10](https://localsymmetry.github.io/hidden-information-book/ch10.html#sources-and-contributions-for-chapter-10), [Chapter 11](https://localsymmetry.github.io/hidden-information-book/ch11.html#sources-and-contributions-for-chapter-11). The numerical examples and worked solutions are Gnomon teaching materials.
### *Activation Classification (`ACT.1g+`), Gating Pullback, Heavy-Tail Reversals, and RMSNorm Amplification*

These four problems exercise the full General Activation Structure Theorem (`ACT.MASTER`, Chapters 7–11) — from zero-bias exact kernels to statistical reversals and differential geometry.

#### Problem 3.1 (★ Computation) — Rapid Classification via `ACT.1g+`

Using the parity decomposition $\phi^\pm(s) = \frac{1}{2}(\phi(s) \pm \phi(-s))$ and One-Sided Smooth-at-Zero Dilation Rigidity (`ACT.1g+`, Theorem 8.2), classify the **exact zero-bias kernel** of four activations not listed in the headline 4-row summary:

1. $\phi_1(s) = \operatorname{ReLU}(s)^2 = \max(0, s)^2$,
2. $\phi_2(s) = \log(1 + e^s) - \log 2$ (centered Softplus),
3. $\phi_3(s) = \operatorname{ELU}(s) = \begin{cases} s, & s \ge 0 \\ e^s - 1, & s < 0 \end{cases}$,
4. $\phi_4(s) = |s|^{1.5}\exp\!\bigl(\sin(2\pi\log_3 |s|)\bigr)$ for $s\ne0$, with $\phi_4(0)=0$.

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
   - *Full kernel:* The origin is free. On each line with unit representative $u$, group positive radii by $r\sim r'$ when $r/r'=3^j$ for some integer $j$. In each class $B$ require $\sum_{r\in B}r^{3/2}(c(ru)+c(-ru))=0$, taking missing masses as zero. Indeed, every line profile scales by $3^{3/2}$ under tripling, so the only possible polynomial profile is zero. In $\log_3 s$, the remaining translates have distinct phases modulo one. Every Fourier coefficient of $\exp(\sin(2\pi x))$ is nonzero, since a shift turns sine into cosine and the product $\exp(e^{2\pi i x}/2)\exp(e^{-2\pi i x}/2)$ has strictly positive coefficients. The first as many modes as there are classes give an invertible Vandermonde system.
</details>


#### Problem 3.2 (★★ Whiteboard Proof) — SwiGLU Pullback & Deep Bias-Free ReLU Ray Wall

**(a)** *(Whiteboard proof, $\le 5$ lines)* Let $g_u(x) := u^\top x$ be a linear gate and $t : V \to \mathbb{R}$ any signal on a symmetric finite set $V$. Recall $P_v(h) := h(v) + h(-v)$ (antipodal sum) and $D_v(h) := h(v) - h(-v)$ (antipodal difference). Prove the **Gating Pullback Identities** (`ACT.2c–2d`):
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

After reading Chapter 10's limiting `199×` squared-correlation ratio, an engineer decides to replace **every** ReLU in their model with $\tanh$. Show quantitatively why no single activation dominates universally:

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
   - For ReLU the mean and covariance with the sign target are both $0.995$. Its variance is $49.5050$ to four decimals, giving $\rho^2\approx 0.0200$. The squared-correlation ratio is about $49.96$ at $R=100$ and tends to $198.81$ at slope one as $R\to\infty$. The limit 199 also requires saturation of the bulk.
2. *Magnitude target $g_{\mathrm{mag}}(X) = |X| - 1.99$ ($\operatorname{Var} = 97.0299$):*
   - Because $\tanh(X)$ is purely **odd** and $|X|$ is purely **even** under the symmetric distribution of $X$, $\mathbb{E}[\tanh(X)\cdot |X|] = 0$, so **$\rho^2(\tanh, g_{\mathrm{mag}}) = \mathbf{0.0000}$** (complete blindness!).
   - Meanwhile $\operatorname{ReLU}(X)$ carries the positive half of $|X|$ ($\operatorname{Cov} = 48.5150$), giving **$\rho^2(\operatorname{ReLU}, g_{\mathrm{mag}}) = \frac{48.5150^2}{49.5050 \times 97.0299} = \mathbf{0.4900}$**!  
   *Takeaway:* On this mixture, the sign target favors $\tanh$ and the magnitude target favors ReLU. The target matters even when the input law stays fixed.

**(c) Fixed-Offset Collapse at $b = \pi/2$:**  
By the trig identity $\sin(s + \pi/2) = \cos(s)$, the shifted activation becomes **purely even**, killing its odd channel identically! On $\{0, \pm e_1, \pm e_2, \pm e_3\}$, all three antipodal differences $D_{e_1}, D_{e_2}, D_{e_3}$ fall into the kernel, leaving only the 4 even combinations ($c(0)$ and $P_{e_1}, P_{e_2}, P_{e_3}$) — collapsing rank from **`7 → 4`**.
</details>


#### Problem 3.4 (★★★★ Systems Challenge) — Exact RMSNorm Tangential Amplification & Radon Curvature Transfer

**(a) Exact RMSNorm Jacobian Calculation:** Let $N(k) := k / r(k)$ where $r(k) = \sqrt{\frac{1}{d}\|k\|_2^2 + \epsilon}$ is per-head RMSNorm in dimension $d = 4$ with $\epsilon = 10^{-6}$. Consider a low-norm attention-sink key vector $k = (0.1, 0, 0, 0)^\top$.
1. Compute $r(k)$ and write out the exact $4 \times 4$ Jacobian matrix $DN(k) = \frac{1}{r(k)}\!\left(I_4 - \frac{1}{d\, r(k)^2} k k^\top\right)$.
2. Evaluate the output norm $\|DN(k) h\|_2$ for a unit **tangential** perturbation $h_\perp = (0, 1, 0, 0)^\top$ and a unit **radial** perturbation $h_\parallel = (1, 0, 0, 0)^\top$. Compute the ratio $\|DN(k) h_\perp\|_2 / \|DN(k) h_\parallel\|_2$ and explain how this links Chapter 10 directly to Chapter 17's `0.0004%` attention-sink collapse.

**(b) Radon Curvature Transfer (`ACT.3d`):** Recall $\langle \phi(w^\top \cdot), g\rangle = \int_{-\infty}^\infty H_w(t)\,\phi''(t)\,dt$ for zero-mean, zero-first-moment targets $g$. Compute $\phi''(0)$ for both $\operatorname{SiLU}(t) = t/(1 + e^{-t})$ and $\operatorname{GELU}(t) = t\,\Phi(t)$ (where $\Phi$ is the standard normal CDF), and explain why smooth, integrable $\phi''(t)$ attenuates high-frequency oscillations relative to ReLU's point mass $\phi''(t) = \delta_0$.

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
   - **Ratio:** $(1/r)/(\epsilon/r^3)=r^2/\epsilon=0.002501/10^{-6}=\mathbf{2{,}501\times}$.  
   *Bridge to Ch. 17:* In this four-dimensional example, small tangential errors are amplified about 20-fold before any learned gain. Chapter 17 separately measures a `0.0004%` share of the input covariance trace for the first-token positions in its calibration sample.

**(b) Curvature at Zero & Smooth Filtering:**  
- For $\operatorname{SiLU}(t) = t\sigma(t)$: $\operatorname{SiLU}'(t) = \sigma(t) + t\sigma'(t)$ and $\operatorname{SiLU}''(t) = 2\sigma'(t) + t\sigma''(t)$. At $t = 0$, $\sigma'(0) = \frac{1}{4}$, so **$\operatorname{SiLU}''(0) = 2(\frac{1}{4}) = \mathbf{0.5000}$**.
- For $\operatorname{GELU}(t) = t\Phi(t)$: $\operatorname{GELU}'(t) = \Phi(t) + t\varphi(t)$ and $\operatorname{GELU}''(t) = 2\varphi(t) - t^2\varphi(t)$ where $\varphi(0) = \frac{1}{\sqrt{2\pi}}$. Thus **$\operatorname{GELU}''(0) = \frac{2}{\sqrt{2\pi}} = \sqrt{\frac{2}{\pi}} \approx \mathbf{0.7979}$**.
- *Why sharp oscillations are attenuated:* The curvature of ReLU is $\delta_0$, whose Fourier transform equals one. The SiLU and GELU second derivatives are smooth, integrable signed functions. Their Fourier transforms tend to zero at high frequency by the Riemann–Lebesgue lemma. Both curvatures integrate to one, the difference of their limiting slopes.
</details>


---

# PART IV — HOW NEURAL NETWORKS LEARN HIDDEN INFORMATION

Part III asked what a fixed bank of neurons can *see*. Now we turn the optimizer on. Why does gradient descent learn some visible signals $1{,}000\times$ faster than others? Why does an overparameterized neural network starve weak signals even from isotropic initialization? Why do fast shortcuts hijack training? And once a model *does* converge, how do you prove statistically — without fooling yourself via data leakage, wrong denominators, or floating-point floors — that it discovered something real?

---

## Chapter 12 — What Neural Networks Learn First
### *Spectral Learning Speed, the SwiGLU Binding Leap, and Fidelity Debt*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-12)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Two patterns are both 100% visible to your architecture, yet gradient descent masters one in 10 steps while the other stalls indefinitely.
> - **Hidden Cause:** Fixed-feature residuals decay on time scales $1/\lambda_j$ for positive eigenvalues. In our one-gate model a positive parent alignment changes the loss near $z=0$ from third order or flatter to negative quadratic curvature.
> - **Core Law (SwiGLU Binding Leap):** With $\alpha=u^\top w_*>0$, the loss has curvature $-6c_2\alpha$ along the target geodesic at $z=0$. In a chain that transmits only a scalar fraction $\alpha_j$ per step, the retained fraction is $\prod_{j=1}^{k-1}\alpha_j$.
> - **5-Minute Check:** Check whether target interactions have observable lower-order parents; use multiplicative gating (SwiGLU/GEGLU) when a hierarchical staircase exists, and verify parent fidelity before stacking depth.

#### Opening Failure & Intuition

Train a wide fixed-feature neural network by gradient descent on squared loss $\mathcal{L} = \frac{1}{2}\mathbb{E}[(f(X) - g(X))^2]$. Suppose the true target $g$ contains two completely observable components: Component 1 has normalized probe eigenvalue $\lambda_1 = 10$, and Component 2 has eigenvalue $\lambda_2 = 0.01$. Both modes have positive eigenvalues. With step size $\eta=0.001$, the residual multiplier after 1,000 steps is $(1-\eta\lambda_j)^{1000}$. The fast mode retains about 0.0043% of its initial residual and the slow mode retains 99.005%.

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
Take $u,v,w_*$ to be unit vectors, $G\sim\mathcal N(0,1)$ and $\sigma=\operatorname{SiLU}$. Three Gaussian integrations by parts along $w_*$ differentiate the linear factor either once or zero times. In the second case, integrating the remaining $u^\top X$ factor by parts gives the term containing $h$. Thus $c_2=\mathbb E[\sigma''(G)]\approx0.350845$ and $D_\sigma=\mathbb E[\sigma^{(4)}(G)]\approx-0.185206$.

Evaluate the negative-correlation loss $\mathcal{J}(v) = -\mathcal{C}(u, v)$ moving away from an orthogonal start ($z = 0$) along $v(t) = v_0 \cos t + w_* \sin t$:
- **Without a parent ($\alpha=0$).** Write $h_0=u^\top v_0$. Then $\mathcal J(v(t))=-D_\sigma h_0 t^3+O(t^4)$. The cubic term requires $h_0\ne0$. Along this one-dimensional path, growth from a small seed on the side $D_\sigma h_0 z_0>0$ takes time $\Theta(1/|z_0|)$ to reach a fixed small threshold. The opposite side approaches zero.
- **With ANY imperfect parent ($\alpha > 0$):** the second derivative immediately turns strictly negative:
  $$\left.\frac{d^2}{dt^2}\mathcal{J}(v(t))\right|_{t=0} = -6 c_2 \alpha < 0.$$
  With $u$ fixed, an exactly orthogonal gate remains stationary in noiseless gradient flow. For fixed $\alpha>0$ and $0<z_0<z_1$ in a sufficiently small neighborhood, the leading escape law is $T=\log(z_1/z_0)/(6c_2\alpha)+O(1)$ as $z_0\downarrow0$. At $\alpha=0.7$ the curvature is $-1.473551$. The linearized flow predicts $3.125$ time units from $10^{-3}$ to $0.1$ and our reported $d = 64$ experiment (`PARITY-DYN-02`) measured curvature **`-1.473551`** (error `7.5e-9`) and **`128/128`** escapes at median time **`3.16`** vs. **`0/128`** at $\alpha = 0$.

#### When This Works — and Where It Breaks
- **Strengths.** A fixed, positively aligned multiplier gives a direct route to faster local escape for this Gaussian cubic target.
- **Limitations (Fidelity Debt).** Suppose each transition transmits just $\alpha_j$ times the preceding signal. Then $\alpha_{\mathrm{eff}}=\prod_{j=1}^{k-1}\alpha_j$. For a sample mean at fixed per-sample variance, matching the original signal-to-noise ratio takes $\alpha_{\mathrm{eff}}^{-2}$ times as many samples. Nine transitions at $0.5$ cost a factor of $4^9=262{,}144$. Separately, statistical-query lower bounds apply to large parity families at specified tolerances. There are only $\binom{d}{k}$ possible supports of size $k$, polynomial in $d$ for fixed $k$.

#### Practitioner Checklist & Next Bridge
- **Separate *representability* (Part III) from *learning speed* (Part IV).** An activation can represent a function and still take infeasible steps to learn it.
- **Verify whether intermediate parent signals exist before adding multiplicative depth.**
- *Next.* Two learnable signals can arrive at different times. We will separate this delay from a shortcut that suppresses learning of another feature.

#### Sources and contributions for Chapter 12

**What we contribute.** The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

##### Earlier and related work

- [Jacot, Gabriel & Hongler (2018), Neural Tangent Kernel: Convergence and Generalization in Neural Networks](https://arxiv.org/abs/1806.07572). Section 5 gives least-squares kernel flow and spectral decay. ACT.3b uses its fixed-feature case. A moving tangent kernel requires the time-dependent equation.
- [Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). Defines the SwiGLU and GEGLU feed-forward variants. The Gaussian cubic target and curvature calculation are separate.
- [Janzamin, Sedghi & Anandkumar (2014), Score Function Features for Discriminative Learning: Matrix and Tensor Framework](https://arxiv.org/abs/1412.2863). Theorem 6 gives higher-order integration by parts. For a standard Gaussian the third score in a unit direction is the probabilists’ Hermite polynomial H₃.
- [Ben Arous, Gheissari & Jagannath (2021), Online stochastic gradient descent on non-convex losses from high-dimensional inference](https://jmlr.org/papers/v22/20-1288.html). The information exponent relates the first nonzero local term to learning times in online high-dimensional inference. The chapter instead times a specified population flow with one parent held fixed.
- [Abbe, Boix Adserà & Misiakiewicz (2023), SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics](https://proceedings.mlr.press/v195/abbe23a.html). Prior work on leap complexity, successive feature acquisition and saddle escape. Its learning guarantees depend on the target class and algorithm.
- [Kearns (1998), Efficient Noise-Tolerant Learning from Statistical Queries](https://homepages.math.uic.edu/~lreyzin/papers/kearns98.pdf). Theorem 5 concerns learning the class of all Boolean parities through statistical queries. It does not give exponential hardness in dimension for a fixed parity degree.

##### Project records

- [LocalSymmetry / Gnomon (2026), PARITY-DYN-02 outcomes](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L483-L510). The recorded finite difference is −1.47355086. Hit fractions are 1 and 0 for a partial anchor and a frozen orthogonal parent. The median time for the first condition is 3.16.
- [LocalSymmetry / Gnomon (2026), Neural discovery lab](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/neural_discovery_lab.py#L349-L418). The code sets dimension 64 and 128 repetitions and records the first crossing of 0.1. The result file records a protocol hash. This review did not establish when the protocol was frozen.

---

## Chapter 13 — When Learning One Pattern Prevents Learning Another
### *Riccati Dynamics and Unequal Learning Times, Coverage vs. Weight Decay, Environment Agreement, and the `ShiftDepth` Shortcut Catch*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-13)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A wide neural network fits the training set cleanly — even achieving 100% validation accuracy — yet collapses to 0% under a slight change in task depth or deployment environment.
> - **Hidden Cause:** Even independent quadratic modes can reach their targets at very different times. Weight decay can drive a weak mode to zero, and a shortcut shared by the training and validation splits can hide a failure under a change in depth.
> - **Core Law.** At the strong mode’s halfway time, the weaker mode scales as $\Theta(c_0^{1-\alpha_2/\alpha_1})$ for fixed teacher eigenvalues. In the standardized two-feature model, the coefficient on the squared invariant residual becomes $C_{\mathrm{env}}=1-\bar\rho^2+\lambda\operatorname{Var}_\omega(\rho_e)$.
> - **5-Minute Check:** Always include an equal-parameter baseline AND a depth/environment-shifted control (`ShiftDepth`) before celebrating 100% benchmark accuracy.

#### Opening Failure & Intuition

Suppose you train a 256-neuron network from perfectly isotropic random weights on a task with two genuine signals: strong $\alpha_1 = 1.0$ and weaker $\alpha_2 = 0.2$. Surely 256 neurons keep ample capacity on $\alpha_2$? By the time the stronger mode is half-learned, the weaker one can still be tiny. It grows throughout the run. Its value at this checkpoint tends to zero as the initialization scale tends to zero.

Even more vividly, consider a real bug we caught in our own Stage 2 looped-Transformer benchmark (`Qwen/Qwen3-4B` register-tracking pilot, 2026):
- In **v1** of our synthetic multi-hop register-tracking generator, both a looped model (`G3`) and an equal-parameter nonrecurrent control (`B3`) shot straight to **`100.0%` accuracy** on in-distribution validation (`confirm_id`) AND **`100.0%` accuracy** on a reformatted prompt (`shifted_format`)!
- Yet on the reported **`shifted_depth`** split (changing hop count from $5 \to 7$), **BOTH models collapsed to `0.0%`!!**
- Why? One subtle line in the data generator (`chain_vars = [vars_used[i % n_vars] ...]`) caused the target variable to inherit the *first printed digit* whenever `hops < n_vars`, and always overwrite it when `hops == n_vars`. Both models’ scores are consistent with that shortcut. To identify the rule they used, vary the first digit while holding the correct final value fixed. Without our equal-parameter `B3` control and `ShiftDepth` anti-shortcut gate, a naive evaluation would have reported a spurious `100%` breakthrough.

#### Exact Mathematics Built From Basics

##### 1. The Riccati Equation and Unequal Learning Times
For $X\sim\mathcal N(0,I_d)$ and symmetric $D$ with $\alpha_1>\alpha_2>\cdots>0$, define $Y_D=(X^\top D X-\operatorname{tr}D)/\sqrt2$. Use the same formula for the student $C=W^\top W$. The Gaussian second moment gives $\mathcal L=\tfrac14\mathbb E[(Y_C-Y_D)^2]=\tfrac14\|C-D\|_F^2$, so $\dot W=W(D-C)$. Differentiating $C$ gives the matrix equation below. For $C(0)=c_0 I$ with $0<c_0<\min(\alpha_1/2,\alpha_2)$, the matrices commute and each mode follows its own logistic curve.
$$\dot C = D C + C D - 2 C^2 \quad \Longleftrightarrow \quad \dot c_j = 2\alpha_j c_j - 2 c_j^2, \qquad c_j(t) = \frac{\alpha_j c_0}{c_0 + (\alpha_j - c_0)e^{-2\alpha_j t}}.$$
At time $T_1 = \frac{1}{2\alpha_1}\log((\alpha_1 - c_0)/c_0)$ when dominant mode $\alpha_1$ reaches half-saturation ($c_1(T_1) = \alpha_1/2$), weaker mode $\alpha_2$ sits at:
$$c_2(T_1)\sim \alpha_1^{\alpha_2/\alpha_1} c_0^{\,1-\alpha_2/\alpha_1}\xrightarrow{c_0\downarrow0}0.$$
Now compare two regularizers:
- **Ordinary weight decay** $\frac{\lambda}{2}\|W\|_F^2$ shifts every growth rate to $\alpha_j - \lambda$ — **permanently killing** every genuine mode with $\alpha_j \le \lambda$.
- **Coverage regularization** $\frac{\gamma}{4}\|C - \tau I\|_F^2$ produces steady state $C_\infty = \frac{D + \gamma\tau I}{1 + \gamma}$, guaranteeing a strict measurement floor $\lambda_{\min}(C_\infty) \ge \frac{\gamma\tau}{1 + \gamma} > 0$ in every direction!

##### 2. Shortcut Starvation & Unit-Normalized Environment Agreement
Let $S,G$ have mean zero and unit variance in each environment, with $\rho_e=\mathbb E_e[SG]$, and let $\bar\rho=\sum_e\omega_e\rho_e$ for nonnegative weights summing to one. For residual $r=aS-bG$, the shortcut optimum is $a=b\bar\rho$. The pooled mean square is then $b^2(1-\bar\rho^2)$. The normalized population moment $g_e=\mathbb E_e[Sr]/\mathbb E_e[S^2]=a-b\rho_e$ has variance $b^2\operatorname{Var}_\omega(\rho_e)$. Hence the minimized objective below is $b^2 C_{\mathrm{env}}/2$. The sample normalization needs a positive second moment in each environment. The same correlation formula holds exactly for samples standardized within each environment.

When training spans multiple environments with *same-sign* varying correlations — e.g., $\rho_1 = +0.995$ and $\rho_2 = +0.85$ (so environment reweighting cannot cancel them!) — normalize the shortcut per environment via $P_i := S_i / \widehat{\mathbb{E}}_{e(i)}[S^2]$ so $\frac{1}{n_e}\sum_{i \in e} P_i S_i = 1$ identically in every environment, and penalize inter-environment variance of $g_e := \frac{1}{n_e}\sum_{i \in e} P_i r_{\theta, i}$:
$$\mathcal{J}(\theta) = \frac{1}{2}\sum_e \omega_e \mathbb{E}_e[r_\theta^2] + \frac{\lambda}{2}\operatorname{Var}_\omega(g_e) \quad \Longrightarrow \quad C_{\mathrm{env}} = 1 - \bar\rho^2 + \lambda\operatorname{Var}_\omega(\rho_e).$$
In our reported benchmark `SHORTCUT-CAP-03B` ($\rho = +0.995, +0.85$), both pooled ERM and balanced ERM stalled at shifted MSE **`3.7704`**, while unit-normalized environment agreement slashed shifted MSE **`28,498×`** to **`0.000132`** (`cos = 0.99999`).

#### When This Works — and Where It Breaks
- **Strengths.** With unequal correlations of the same sign, the penalty increases the coefficient of the remaining invariant error even when no mixture cancels the shortcut.
- **Limits.** Equal correlations across training environments give this penalty zero lift. Different causal models can agree on the observed training distribution, in which case distinguishing them requires additional information. A large penalty also changes the stable step-size range.

#### Practitioner Checklist & Next Bridge
- **Never trust an in-distribution 100% score without a symmetry/depth-shifted control (`ShiftDepth`) and an equal-parameter baseline.**
- **Compare coverage and weight decay on held-out weak signals.** A positive Gram floor preserves directions, including ones that may carry only noise.
- *Next:* Chapter 14 shows how to check a discovery for selection bias, numerical error and lost signal.

#### Sources and contributions for Chapter 13

**What we contribute.** The chapter evaluates a weak quadratic mode at the strong mode’s halfway point and compares the equilibria under decay and a scaled Gram penalty. It also derives a normalized shortcut coefficient for a two-feature model and reports how a changed hop count exposed a flaw in the register generator.

##### Earlier and related work

- [Saxe, McClelland & Ganguli (2014), Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120). Earlier sigmoidal mode acquisition and separated learning times for aligned deep linear networks.
- [Min & Vidal (2025), Understanding Incremental Learning with Closed-form Solution to Gradient Flow on Overparamerterized Matrix Factorization](https://arxiv.org/abs/2508.20344). Section II, equations (2)–(3) and Proposition 1 give this precise symmetric factorization flow and a more general solution. Set their U equal to our transposed W and their Y equal to D.
- [Liu Ziyin, Xu, Poggio & Chuang (2026 preprint), Neural Quadratic Forms: A Unified Minimal Model for Sudden Learning and Scaling Laws](https://arxiv.org/abs/2608.13335). Theorems 6–7 give logistic learning for orthogonal features and Riccati dynamics in an isotropic quadratic model. Compare the normalization of time.
- [Pezeshki et al. (2021), Gradient Starvation: A Learning Proclivity in Neural Networks](https://proceedings.neurips.cc/paper/2021/hash/0987b8b338d6c90bbedd8631bc499221-Abstract.html). Analyzes suppression of features in cross-entropy training. The uncoupled quadratic modes here demonstrate delay without cross-mode inhibition.
- [Bansal, Chen & Wang (2018), Can We Gain More from Orthogonality Regularizations in Training Deep CNNs?](https://arxiv.org/abs/1810.09102). Section 3.1 reviews the soft orthogonality penalty. Coverage uses a scaled identity as its Gram target.
- [Koyama & Yamaguchi (2020), When is invariance useful in an Out-of-Distribution Generalization problem?](https://arxiv.org/abs/2008.01883). Inter Gradient Alignment penalizes dispersion of domain gradients. The chapter specializes this idea to a scalar residual moment normalized separately in each environment.
- [Ramé, Dancette & Cord (2022), Fishr: Invariant Gradient Variances for Out-of-Distribution Generalization](https://proceedings.mlr.press/v162/rame22a.html). Fishr aligns variances of per-example gradients across domains. This chapter takes the variance across domain means, a different statistic.
- [Qwen Team (2025), Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B). Source of the pilot backbone. The register generator, controls and reported split scores are the authors’ own.

##### Project records

- [LocalSymmetry / Gnomon (2026), SHORTCUT-CAP-03](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L693-L825). Case 3B records the two ordinary arms at 3.770439 and the normalized arm at 0.000132305 shifted MSE. The large ratio is specific to this synthetic setup. The register study requires a separate run record.

---

## Chapter 14 — How to Know Whether a Hidden Signal Is Real
### *Empirical Whitening, Dense-Signal Floors, the Four-Certificate Gate, Denominator Traps, and BF16 Precision Audits*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-14)

[The handwritten 7](#opening-failure-intuition) · [Checking the evidence](#checking-the-evidence) · [Changing the scores](#change-one-answer-and-keep-the-others) · [Following a letter](#can-we-read-a-decoder-s-intermediate-answer) · [The 66 neurons](#can-the-same-neurons-explain-and-move-an-answer) · [The drawer experiment](#where-was-the-letter)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A freshly discovered feature or causal-intervention metric shows an exciting effect ($p < 10^{-6}$ or a large interaction term), yet fails to replicate in deployment or vanishes under higher precision.
> - **Hidden Cause:** Four silent traps ruin real ML studies: (1) post-selection / row-splitting leakage, (2) forced low-rank distillation destroying dense signals, (3) miscounted effective sample denominators, and (4) low-precision floating-point (`BF16`) ULP floors faking causal interactions.
> - **Core Law (Four-Certificate Gate):** Do ALL adaptive search, whitening, and distillation strictly inside an entity-split Discovery partition; freeze candidates (keeping undistilled dense models eligible!); certify strictly on independent Confirmation + Shifted Deployment splits with precision-floor controls.
> - **5-Minute Check:** Split at the entity level, log exact scored-position denominators, and rerun any small mechanistic perturbation in FP32 to verify it sits comfortably above 1 ULP.

#### Opening Failure & Intuition

A student writes a 7. Yesterday the network answered **seven**. Today it answers **odd**. If we ask whether the mark was a 1 or a 7, can the network still tell us?

#### The answer disappeared. Did the distinction?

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

> **[Figure 14.1 · Where did the old answer go?](https://localsymmetry.github.io/hidden-information-book/ch14.html#fig-readers)** Follow the two gradient flows to g = ab = 0. Both predict log-odds 1.2u. The slower encoder still sends ±√3/2, while the faster encoder sends zero for either sign. Even before the limit, a disturbance of size 0.1 can hide the sign in the second run once its encoder amplitude falls to 0.1.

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

### Checking the evidence

The handwriting test used 597 images. How many independent writers did those images represent? That is the number we need if we want to know how the result travels to a new writer.

Four cases from the project show how a measurement can give a misleading answer.

1. **Row-splitting instead of entity-splitting (`40.6×` illusion):** Splitting child transactions instead of parent customers on pure noise (`REL-PARENT-06`) produced a fake validation MSE of **`0.0246`** vs. true unseen-parent MSE **`1.000`**!
2. **Mandatory low-rank distillation (`95%` signal loss):** On a genuinely *dense* isotropic quadratic signal $Y = (\|Z\|^2 - d)/\sqrt{2d}$ ($d = 40$, `NEURAL-DISTILL-04`), Eckart–Young proves **every rank-$r$ distilled formula loses at least $1 - r/d$ variance**: forcing rank-2 distillation crashed $R^2$ from **`0.9974 → 0.0478`**, throwing away a real discovery!
3. **The Wrong-Denominator Trap (`2,040` vs. `4,096`):** In our early GGUF calibration probes, nominal calibration logs reported `4,096` input tokens across 8 windows of length 512. Auditing exact top-1 agreement fractions (`1797/2040 = 88.088%`, `1821/2040 = 89.265%`) revealed that `llama-perplexity` scored only the second half of each window: **`8 × 255 = 2,040` scored positions** — meaning `P99` KL was controlled by just **~20 extreme tokens** across only **8 context windows**. Treat the windows as independent only if their sampling supports it.
4. **The `BF16` Sub-ULP Precision Illusion (`~450×`–`~890×` fake signal!):** During our 3-way factorial causal-cut experiment on `Qwen/Qwen3.8-27B` (`EXT-13`), evaluating a small single-token perturbation ($\sim 0.004$/element) across a `104 × 5120` suffix in raw `BF16` — where 1 ULP near unity is **`~0.0078125`** — gave `‖mlp_u - mlp_s‖ = 0.677` in a zero-perturbation comparison. Changes in reduction order are a possible source of the discrepancy. See [PyTorch’s numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html). That noise spuriously inflated our sanity gate (`Gate 3 = 1.34`) and faked a massive non-additive interaction (`I = 1.34`). Switching the 4-layer measured core to **FP32** (keeping exact BF16 prefix states) immediately dropped `Gate 3` **`~450×`** on `M_9` (`1.34 → 0.0030`) and **`~890×`** on `M_8` (`1.34 → 0.0015`), and collapsed the fake interaction to `8.3 × 10⁻⁶`!

#### Exact Mathematics Built From Basics

##### The Four-Certificate Discovery Protocol
Freeze the candidate list and the analysis before examining independent confirmation data. Conditional on discovery, the confirmation tests then address a fixed list. Correct for the claims tested on confirmation, regardless of how many models were tried on discovery.

1. **Quarantine at the True Deployment Unit BEFORE Looking:** Partition entities (customers, documents, subjects — NEVER child rows!) into **Discovery**, **Confirmation** (multi-environment), and **Untouched Shifted Deployment**.
2. **Search inside Discovery.** Fit whitening on training folds, using $\widehat\Sigma^{-1/2}$ on supported directions and regularizing small eigenvalues if necessary. For a cross-fitted residual product $(Y-F(B))(A-H(B))$, let $A$ be the probe and set $f_0=\mathbb E[Y\mid B]$, $h_0=\mathbb E[A\mid B]$. Conditional on independent fitted functions, the change in expectation from replacing the true means is $\mathbb E[(F-f_0)(H-h_0)]$, bounded in magnitude by $\|F-f_0\|_2\|H-h_0\|_2$. Freeze a slate of $Q$ candidates, keeping dense models eligible alongside distilled probes.
3. **Audit Frozen Candidates Across Four Gates:**
   - **Gate I (Matched-Baseline Novelty):** Test residual prediction on matched-baseline pairs ($B_1 = B_2$, where baseline underfitting cancels identically).
   - **Gate II (Directional Concordance).** For independent Bernoulli comparisons sharing one success probability, require a one-sided Clopper–Pearson lower bound above 50%, adjusted for the frozen candidate count. For overlapping pairs use the independent entities and a justified randomization or clustered analysis. Define the treatment of ties in advance.
   - **Gate III (Cross-Environment Stability):** Confirm consistent direction across distinct environments.
   - **Gate IV (Untouched Shifted Utility):** Verify practical gain on the locked shifted split. Across `666` Clopper–Pearson endpoints in our validation suite, this protocol certified real signals (`51/51` exact, `46/46` empirical, vetoing `dense-Q/rank2` at `LCB = 0.495 < 0.50` while passing `dense-Q/full` at $R^2 = 0.9974$) and passed **`0/18`** pure-null controls!

##### Reporting Hygiene Standards (Applied Throughout Parts V–VI)
- Always log the **exact scored-position denominator** and independent clustering unit (e.g., sequences, not tokens) for bootstrap confidence intervals.
- Always name the **exact paired statistical test** (e.g., exact two-sided binomial sign test vs. Wilcoxon signed-rank test) alongside discordant win/loss counts.
- Once a locked confirmation split has been inspected and used to motivate a new hypothesis or algorithm version, **retire it as a historical certification suite** — never treat post-inspection tuning on the same split as fresh preregistered confirmation.

### Change one answer and keep the others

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

For one group and one rival, the forward calculation is the mode-estimation boundary in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Here we ask how far several ranks can move at once, and in either direction of KL.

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

<details>
<summary><strong>Why the recipe is optimal</strong></summary>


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

</details>

These are sharp bounds for one unrestricted distribution. A network sharing parameters across prompts can pay more. An average loss over prompts cannot certify every prompt separately. Ties count here even when a program would return the old answer by its tie rule.

The pooling argument is related to [order-restricted estimation](https://doi.org/10.1080/01621459.1972.10481216). For one group covering all labels and $k=1$, compare the order-one limit of the Rényi bound in [Li et al., Lemma 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/335cd1b90bfa4ee70b39d08a4ae0cf2d-Paper.pdf). [Try both directions on your own distribution](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/rank_cost.py).

#### Does the model prefer the answer or its seat?

Ask for $2+3$. The options are 4, 5 and 6. The first set of scores is $(6,-4,-2)$, so **4 wins**. Move the first option to the end. Now the scores for 5, 6 and 4 are $(8,-8,0)$, so **5 wins**. The first position won both times.

Put the second scores back in the original **answer** order before comparing anything. We get $x=(6,-4,-2)$ and $y=(0,8,-8)$. Their average $(3,2,-5)$ still selects 4. We have a second measurement. What exactly did it reveal?

The identification step is a [connected block design](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4). Remove the mean from each presentation and join every answer to each position it occupies. A cyclic shift makes one connected cycle. The question we pursue is how much error reaches a specified pair of answers.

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

<details>
<summary><strong>Why a single cycle works and how large the error can be</strong></summary>


**Proof of Theorem 14.2.** In original answer order, $x_i=f_i+b_i+c$ and $y_i=f_i+b_{i-1}+c'$. The cyclic differences of $b$ sum to zero. Hence the mean of $x-y$ is $c-c'$, and the centered differences recover $b$ up to one constant. A permutation with several cycles leaves one free constant per cycle. In that case cross-cycle comparisons require further information.

Walk from $j$ to $i$ in the positive direction. Let $I$ contain the $h$ indices visited after leaving $j$, including $i$. The estimate is

$$
x_i-x_j-\sum_{r\in I}(x_r-y_r)+\frac{h}{k}\sum_r(x_r-y_r).
$$

In the $x$ row, the coefficient is $-1+h/k$ on the $h$ indices obtained by replacing $i$ with $j$ in $I$, and $h/k$ elsewhere. In the $y$ row it is $1-h/k$ on $I$ and $-h/k$ elsewhere. Each row has absolute coefficient sum $2h(k-h)/k$. Multiply their sum by $\varepsilon$. Giving every error the sign of its coefficient and magnitude $\varepsilon$ attains equality.

</details>

**How to use the bound.** With four options, the score difference between opposite seats can move by $4\varepsilon$. If a recovered winner leads each rival by more than its respective bound, that winner survives every allowed perturbation. If you lack a defensible error bound, collect another order. Any two observed rows admit an exact fit with this single cycle. Fitting them perfectly supplies no evidence for additivity. For $k\ge3$, predict the centered scores for an unused permutation and measure the discrepancy. With only two options every order is already used. A separate test is then essential. Related work on selection bias includes [Zheng and colleagues' PriDe](https://arxiv.org/abs/2309.03882).

##### When reward encourages a position effect

[Zeng et al., §4.1.2](https://openreview.net/notes/edits/attachment?id=VJ78wIm5pm&name=pdf) use this binary cancellation in pairwise ranking. For two options, write the logit advantage of the correct answer in the two orders as $s+b$ and $s-b$. A strict win in both requires $s>|b|$. An order-averaged win requires only $s>0$. A change from $(s,b)=(1,2)$ to $(1,0)$ repairs the first measure while leaving the second unchanged.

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

### Can we read a decoder's intermediate answer?

Start with D and look it up twice. The first table sends D to E. The second sends E to C. You ask the model only for the final answer. **Did it use E?**

Make four versions of the problem. In the other first table D goes to F. The second table can change too. Here is the first group in our test set.

| First lookup | Second table 0 | Second table 1 |
|---|---|---|
| D becomes E | G | C |
| D becomes F | D | F |

[Try the recorded decoder swaps](https://localsymmetry.github.io/hidden-information-book/labs/decoder-bridge.html) for all 64 groups.

Use the top right problem as the recipient and the bottom left as the donor. Move the donor's proposed intermediate state into the recipient. If the state carries F and the recipient still runs its own second lookup, the new answer is **F**. Copying the donor's answer gives D. Keeping the original gives C. Mixing the tables the other way gives G.

This is an interchange intervention. A decoder-only transformer can revisit earlier tokens through attention. The residual vector at the last position is one possible carrier. The earlier keys and values are another. Patching that vector tests a particular route through the network. A successful linear probe by itself would only establish that a reader could extract information.

##### An attention head with a testable job

Give the decoder two marked table spans. In span $t$, retain the contextual key $h_i$ at every occurrence of a letter, including both sides of every arrow. Let $v_i$ be the visible letter there. Learn one query $w_s$ for each possible input letter $s$. Use the same queries in every span.

$$
P_t(s,y)=\sum_{i:v_i=y}\frac{\exp(w_s^\top h_i)}{\sum_{j\text{ in span }t}\exp(w_s^\top h_j)}.
$$

Both sums run over eligible letter positions in that span. Starting from a one-hot row $e_x$, predict with $e_x P_1 P_2$. The intermediate row $e_x P_1$ is available for inspection, substitution or reuse. The input $x$ enters this head only after the tables have been encoded. The second table's keys may still contain information about the first table because the encoder is causal.

For a fixed start, swap two first-table keys while the visible letters $u,v$ stay in their original slots. Their attention weights $a,b$ trade places. The change in the final distribution is exactly

$$
(a-b)\big(P_2(v,\cdot)-P_2(u,\cdot)\big).
$$

This separates two reasons an intervention can fail. The first reader may give both slots the same weight. The next reader may give both letters the same consequence. Test the two factors separately.

##### How much room does the message need?

Fix the tables. Suppose every one of $n$ starts has a different correct destination. Number the destinations by their correct starts. A message with $r$ possible symbols has an encoder $H$ with $n$ rows and $r$ columns and a reader $R$ with $r$ rows and $n$ columns. Each row is a probability distribution. All dependence on the start must go through the message.

> **Theorem 14.3 · A nearly exact finite message.** With uniform starts the mean correct probability is at most $\min(1,r/n)$. Suppose $r=n$ and every diagonal entry of $HR$ is at least $1-\varepsilon$, with $0\le\varepsilon<1/2$. There is a permutation $\pi$ of the symbols such that, for every $i$,
>
> $$
> R_{\pi(i),i}\ge1-\varepsilon,\qquad H_{i,\pi(i)}\ge1-\frac{\varepsilon}{1-\varepsilon}.
> $$
>
> The encoder bound is sharp for every $n\ge2$.

<details>
<summary><strong>Why near-perfect answers force a code</strong></summary>

Summing over starts gives $\sum_i (HR)_{ii}=\sum_m\sum_i H_{im}R_{mi}\le\sum_m\sum_i R_{mi}=r$. For the second assertion each diagonal entry is a weighted average of a column of $R$. Choose a row $\pi(i)$ attaining at least $1-\varepsilon$. A probability row cannot put more than half its mass on two different answers. The chosen rows are therefore distinct and exhaust all $n$ symbols.

Every other row puts at most $\varepsilon$ on answer $i$. Thus $1-\varepsilon\le H_{i,\pi(i)}+(1-H_{i,\pi(i)})\varepsilon$. Rearranging proves the claim.

For sharpness put $a=\varepsilon/(1-\varepsilon)$ and use

$$
H=\begin{pmatrix}1-a&a\\0&1\end{pmatrix},\qquad R=\begin{pmatrix}1&0\\\varepsilon&1-\varepsilon\end{pmatrix}.
$$

Both diagonal entries of the product equal $1-\varepsilon$. Append identity blocks for larger alphabets.
</details>

The bound concerns a sampled message or a linear mixture of the reader rows. A nonlinear decoder can read more than $r$ distinct real vectors of length $r$. A residual bypass can also carry the start. Even when the theorem applies, the permutation can depend on the tables. To give the symbols stable meanings across contexts, test the crossed examples.

##### What happened on a frozen decoder?

We used [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) with eight possible answer letters. We trained 20,480 query parameters on 256 random table pairs with all eight starts per pair. Supervision contained only the final answers. Keys came from block 8. We supplied the alphabet, table boundaries, start and order of operations. We withheld the role of each letter occurrence and the intermediate answers.

The main test contained 64 fresh groups of four prompts, each with distinct final answers. The four prompts in a group are related. We resampled whole groups for uncertainty.

| Method | Correct out of 256 |
|---|---:|
| Frozen decoder, direct completion | 41 |
| Frozen decoder, generated intermediate in the same context | 59 |
| Same number of learned query weights, both spans pooled at each step | 91 |
| Separate chat call for each table, carrying the chosen letter, follow-up | 177 |
| Learned queries with one span per step | 256 |
| Exact lookup with the given schema | 256 |

The learned head beat the separate-chat control by 30.9 percentage points, with a paired 95% bootstrap interval of 23.4 to 38.7 points. This exploratory comparison gives the head task training. The chat control received none. A parser is the simplest solution for clean tables.

**Did the native state transfer?** We selected block 30 from five candidates on 32 separate groups. A last-position transplant produced the desired crossed answer on 40 of 256 prompts. The cached identity control changed six predictions. Repeating the intervention with identical full-forward shapes reproduced every unpatched prediction and still gave 40 crossed answers. How many of those 40 responses actually changed? Hold the crossed target fixed and check the full-forward choices before and after the transplant. In 23 cases the decoder already gave that letter and kept it. In 17 it changed to that letter. Seven other answers changed away from it. The corresponding single-prompt chat test gave 39 crossed answers. With so few correct original pairs, these results give little evidence about how successful native computations work.

**Did the designed state transfer?** All 256 crossed answers were correct. Exchanging the relevant first-table key with the key at the next letter's output slot redirected all 256 answers as predicted. An irrelevant exchange preserved all 256. Across every start in the 256 fixed contexts the smallest probability of the correct final answer was 0.9482. Theorem 14.3 guarantees at least 0.9453 mass on the corresponding internal symbol. We then checked those symbols against the actual intermediate letters. They agreed in all 2,048 cases.

**What broke?** The same head solved 64 of 64 four-map trials. On a follow-up it solved 62 of 64 handoffs written as “A handed the parcel to B” and only 7 when the same events were written as “B received the parcel from A.” Transposing each table and normalizing its rows restored 56 of 64 when told the orientation. The key at a token can encode earlier words. If a destination comes first, its key cannot yet see the source that follows.

**Can examples tell us the direction?** In a fresh test we allowed each of the two rounds to run either way. We chose among the four possibilities by the likelihood of the final answers on three demonstrations. The fourth example used fresh tables with the same language convention. With “handed” and “received,” the score rose from 47 to 117 out of 128. With “sent” and “got,” it rose from 49 to 116 out of 128. This repair uses more examples and assumes the orientation stays fixed within each episode.

[Inspect the study, controls and checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge). This pilot tests a structured readout on generated tasks. It leaves open whether a model can learn the spans, alphabet and order from ordinary prose.

#### Can we change one fact?

Take two lines of text.

> Box 1: A
>
> Box 2: A

The donor says B in both boxes. We want its **first** letter and the original **second** letter. A clean prompt containing B and A gets three answers right on our frozen decoder. Box 1 contains B. Box 2 contains A. The letters differ.

Can we make the decoder answer the same way by copying positions of its memory? In 32 of the 128 possible edits it reported **B** for Box 1 and **A** for Box 2. In all 128 it said **Yes** when asked if the letters matched.

[Try every edit in the two-box lab.](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) Start with the newline selected. Each question begins from the same edited memory, so the model never sees its answers to the other two questions.

##### What counts as a piece of memory?

The model was Qwen3-4B in chat mode with thinking disabled. We cached the text through the last letter. At each chosen token position we copied the donor's keys and values across all layers. Then we appended a question. We compared the first-token scores for A through D, or for Yes and No. The reference was a fresh run with the desired pair of letters.

In this experiment, *first* and *second* refer to display order. In the reverse order the first line describes Box 2. On all 16 clean pairs in both display orders, the model made all 96 choices correctly. We predicted that copying the first-written letter's position would transfer that letter in at least 80% of edits. It did so in **0 of 96**. Copying the last-written letter's position worked in **96 of 96**. In this second case the last letter is all that differs in the prefix, so this is also a replay check. Li's earlier work on prefill describes how later positions can retain the old information after an edit.

##### Measure the whole interaction

There were seven positions from the first letter through the second. They held a letter, a newline, the word Box, a space, a box number, a colon and a letter. Give each position a binary switch. A switch set to one takes that position from the donor. Each question now has a seven-way table of answers for each prompt pair.

For discovery we displayed Box 1 first and changed its letter cyclically, A to B, B to C, C to D, D to A. We tried every combination of switches on all 16 pairs. The newline alone determined the first letter choice. The last position determined the comparison choice. Both switches together were the unique smallest edit that got all three questions right for every pair.

We froze the newline and last-position edit (mask 66) before changing the other letter in the donor. The target kept the original second letter throughout. There are $16 \times 2 \times 3=96$ ways to choose the original pair, the display order and a different first letter. Discovery used 16, leaving 80. Allow three different donor letters in the second position as well and we have $96 \times 3=288$ conflicts. These counts reuse the same prompts.

| Donor condition | Edits | First letter right | Second letter preserved | Comparison right | All three |
|---|---:|---:|---:|---:|---:|
| Same second letter, discovery | 16 | 16 | 16 | 16 | 16 |
| Same second letter, other orders or shifts | 80 | 80 | 80 | 80 | 80 |
| Different second letter | 288 | 288 | 0 | 144 | 0 |

In the last row the edit always returned the donor's second letter. Agreement between donor and recipient had made a destructive edit look selective.

**How much depends on the choice of positions?** We also tested copying the first letter and the newline (mask 3). On the 80 matched edits it recovered both letters 76 times and all three answers 40 times. On the 288 conflicts it recovered both letters 276 times and all three answers 144 times. The zero in the table belongs to mask 66.

Could a better choice of positions rescue every pair? In the second complete grid, we advanced **both** donor letters by one and tried every subset again. Eight of 16 pairs had no successful subset, even if an oracle could choose a different one for every pair. Copying just the newline recovered both letters on all 16 pairs. The joint shift preserves equality, so every edit gave the original comparison. Why exactly eight failures? Write the original letters as $a,b$ and the new first letter as $c$. The target flips the comparison in four cases with $a=b$ and four with $c=b$. These sets are disjoint because $a\ne c$. Comparing the reported letters outside the decoder repairs all eight failures for the newline edit.

Across the two grids, a short rule reproduces every top choice. Let $a,b$ be the original letters, $c,d$ the donor letters, $u$ the newline switch and $v$ the last-position switch. The first choice selects $a$ or $c$ by $u$. The second selects $b$ or $d$ by $v$. The comparison selects “$a=b$” or “$c=d$” by $v$. Check that against [all 12,288 recorded choices](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). How far does this rule travel? The four failures of mask 3 to preserve the second letter in the matched confirmation all occurred in the reverse order. The rule describes these two grids of choices only.

The distinction matters when we design a network. If we transfer a fact, which derived answers must we recompute? [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#which-facts-can-we-move-separately) turns this question into a rank calculation for a specified class of linear edits.

#### What does the signal carry?

The first notebook says *A is red, B is blue*. We ask for A. The second says *A is gold, B is green*. We ask for B. We take a small part of the second computation and give it to the first.

**Which color would convince you that you moved the address?** Blue. The first notebook has never associated B with green. Green would fit moving the chosen answer. Gold would fit moving the table while leaving the question alone. Moving both the table and the question would also give green. Red could mean the edit did nothing. One example separates four predictions because we arranged for all four colors to differ.

Goodfire's Shilov and colleagues found seven neurons involved in copying. They measured the effect of keeping subsets of those neurons. That gives us a particular group to try. We used the four predictions below on a different model. Testing this particular Llama group remains open. In a real model compare each edit with all four ordinary runs. If the model gives two ordinary runs the same distribution, that example cannot separate those two explanations.

Try an earlier cut too. Store the edited notebook **before** revealing the question. Ask for A, for B and for an unrelated fact in separate continuations from that same state. A faithful edit must give the right changes and leave the right things alone. Ma and colleagues already use later questions to find reusable interfaces. We will use the set of questions to ask when the evidence forces a particular conclusion.

##### How many questions separate the explanations?

For each proposed explanation, write one row of predicted answers to the available questions. To distinguish two rows we must choose a column where they differ. A smallest fixed test panel is therefore a minimum hitting set on these sets of columns. If up to $t$ answers can be wrong, every pair must differ in at least $2t+1$ chosen columns. Otherwise one can split their differing columns into two groups of size at most $t$, leaving a possible observation within $t$ errors of either row. In the other direction the triangle inequality rules this out. This is [Theorem 5.1](https://localsymmetry.github.io/hidden-information-book/ch05.html) with questions as measurements. If up to $s$ chosen answers can also be missing, require $2t+s+1$ differences.

[Try four questions in the switchboard lab.](https://localsymmetry.github.io/hidden-information-book/labs/probes.html) Imagine two switches in series. Each permutes three tracks numbered 0, 1 and 2. Call the permutations $A$ and $B$. We control the starting track $s$ and can insert a bridge $b$ between the switches. We see only the final track $B b A(s)$.

| Bridge | Start | Distinct answer lists so far |
|---|---:|---:|
| Straight | 0 | 3 |
| Straight | 1 | 6 |
| Swap 0 and 1 | 0 | 18 |
| Swap 1 and 2 | 1 | 36 |

The first two answers determine the whole permutation $Q=BA$. For each remaining answer, apply $Q^{-1}$ to the track we saw. That tells us what $A^{-1}bA$ does at one point. A swap of two out of three tracks is determined by its action on a single point, even when that point stays still. The first swap tells us where $A$ sends a track to 2. The second tells us where it sends a track to 0. The third track is forced. Now $B=QA^{-1}$. Three questions could never distinguish 36 pairs because $3^3=27$.

##### What makes a code travel?

Put six switches on a ring. Each stores one of six symbols. A writer can see all six switches when it writes those symbols. Only afterwards do we choose two neighbors, in order. A single reader gets their two symbols and must give all four answers. No switch names, positions, original input or other memory reach it. Could the writer and reader agree on a private convention for each pair of neighbors?

> **Theorem 14.4 · A shared code from overlapping questions.** Take an alphabet of $n\ge 2$ values and exactly $n$ available code symbols per site. Each ordered value pair has its own fixed, distinct target transcript. A deterministic reader sees only the two selected codes in order. The codes are fixed before the query. Suppose we can sample a path of two edges in one world, with the same stored codes throughout, so that each edge together with its world has the evaluation law and the three consecutive true values are jointly uniform on $n^3$ triples. Let $e$ be the probability of any error in an edge's transcript.
>
> If $e<1/n^2$, there is one permutation $g$ from values to symbols. On **every** symbol pair $(g(a),g(b))$ the reader gives the transcript for $(a,b)$. Some sites may still be written incorrectly.

<details>
<summary><strong>Why the middle switch must mean the same thing twice</strong></summary>

Every target occurs with probability $1/n^2$. Missing even one costs too much. The reader has just $n^2$ possible inputs, so it is a bijection onto the target transcripts. Write $(u(a,b),v(a,b))$ for the input that yields the transcript for $(a,b)$.

Take the consecutive values $A,B,C$ on the sampled path. Whenever both answers are correct, the same stored middle symbol satisfies $v(A,B)=u(B,C)$. The probability of disagreement is at most $2e$.

Condition on $B=b$. The two symbols are independent. If $v(\cdot,b)$ varies, even its most frequent output occurs at most $n-1$ times among $n$ possibilities. Disagreement conditional on this $b$ is at least $1/n$. And there cannot be just one varying slice. By bijectivity every second symbol occurs exactly $n$ times in the full table. Constant slices each consume a multiple of $n$ occurrences, leaving a final slice that must itself be constant. Thus any variation costs at least $2/n^2$ overall, a contradiction.

The same proof applies to $u(b,\cdot)$. If the two constant values for one $b$ differ, this costs $1/n\ge 2/n^2$. Hence they agree for every $b$. Call that common value $g(b)$. Bijectivity makes $g$ a permutation.
</details>

The strict inequality matters. Use correct codes and change the reader's answer at exactly one input. The error is $1/n^2$. A full transformer can also escape the theorem by reading a position, another cache slot or a real number carrying more than $n$ possible values.

**A prediction on new data.** On the six-switch ring, sample a random neighbor in either direction, independently of the stored values. For the path in the theorem keep walking in the same direction. Once the reader is identified, mark the switches with incorrect codes. A pair fails precisely when it touches a mark. On *any* new distribution of worlds, the error on uniform pairs two steps apart is at most $4/3$ times the error on uniform neighbors **on those same worlds**.

<details>
<summary><strong>Counting pairs touched by a mark</strong></summary>

For $0<k<6$ marks in $t$ circular runs there are $k+t$ failed neighbor edges. At distance two at most $\min(2k,6)$ edges fail. This gives the claim for $k=1,2,4,5$ and for $k=3$ with at least two runs. Three consecutive marks contain a distance-two edge, so at most five such edges fail, against four neighbor failures. Zero and six are immediate. Two adjacent marks attain the factor $4/3$. Both orientations double every count. Average the pointwise bound over worlds.
</details>

What if we train with just one partner per switch? For each matched pair, exchange the symbols if both belong to a fixed set of two symbols. The reader undoes the same exchange. Every familiar pair is correct. For independent uniform values a local label is right $17/18$ of the time. Yet take two switches from different pairs whose true values are the two distinct special symbols. The reader can succeed only if **both** old partners supplied the opposite special value. That happens with probability $1/36$.

##### What can no question settle?

Here are two different circuits that agree on every question. For ordinary examples let $U=T=V=a$ with $a$ a sign. A question supplies a second sign $q$. Each circuit has a branch $D$ that is always zero in ordinary use.

$$
D_A=U-V,\quad Y_A=q(T+D_A),\qquad
D_B=T-V,\quad Y_B=q(U+D_B).
$$

Even if we replace any or all of the three stored signs, both answers equal $q(T+U-V)$. No adaptive sequence of replacements and questions at this cut can identify the circuit. Equal histories give the same next observation by substitution. With equal prior odds a forced guess is right half the time.

Now flip $U$, hold the **internal branch** $D$ at zero and ask with $q=1$. Circuit A gives $a$. Circuit B gives $-a$. We gained access to one more place to intervene. The question became answerable.

This separates three claims a feature description can blur. We can read a fact, use an edit to change an answer, or show which route an ordinary computation takes. Each needs its own evidence. The [twelve probes and their controls](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Probes.md) include a harder version where every small set of coordinates even has the right distribution after the misleading edit.

### Can the same neurons explain and move an answer?

The prompt lists O and M. We ask for entry 2. The model answers M. A second prompt lists H and N and asks for entry 1. The same model answers H. If a group of neurons explains the M, what happens when we give it the values it had while answering H?

**It still answers M.** We can see why this was a serious candidate. In one run on Qwen3-4B, we found 66 neurons across layers 21 through 28. At the last prompt position we tried three edits, leaving the rest of the model running. The table shows how far each next-token distribution moved from the original. Smaller KL divergence means a closer match.

| What ran inside those layers | KL in nats | Required by the community test |
|---|---:|---:|
| Everything except the 66 neurons | 1.139 | At least 0.7 |
| Only the 66 MLP neurons, each computing its new value | 0.019 | At most 0.2 |
| No MLP neurons | 9.317 | At least 0.7 |

Now silence the same surrounding neurons but force all 66 survivors to the **original M run's own recorded values**. KL jumps to 1.031. Even the top token changes. We had allowed the later neurons to respond to the earlier edits. Playing back a recording took that freedom away. When we leave the surrounding neurons active and write the H run's values, KL is only 0.00061 and M stays on top.

That example came from a follow-up on two of 1,024 copying prompts. They yielded nine overlapping intervals that passed the community tests. With the rest of the model active, switching both the table and the question moved the answer in zero of the nine. The nine intervals share just two inputs. We cannot use them to estimate how often this happens across a model.

**The distinction can be exact.** Suppose two neurons both hold a sign $x$ and the reader also has access to $x$ through another path. Let $s$ be their average. One reader uses $s$. Another uses $x|s|$. When we zero any subset of the neurons, the two readers agree. When both neurons receive the opposite sign, the first reader changes its answer and the second keeps its answer. The [construction and proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/community/Transfer.md) give the logits and show that both readers pass the three numerical tests.

**How did our alternatives fare?** We adapted Shilov and colleagues' procedure to a smaller study. We kept each group's size in each layer fixed and tried choosing its members again, using either positive contributions to the original prediction or contribution magnitudes. On 1,536 new WikiText excerpts, we gave all three methods the same 2,542 eligible prompt and group pairs. Unscreened prompts still count in the denominator.

| Expanded search, twelve groups per method | At least one layer | At least four | At least twelve |
|---|---:|---:|---:|
| Original community method adapted to Qwen | 4 | 3 | 1 |
| Signed reselection | 6 | 4 | 0 |
| Absolute reselection | 6 | 4 | 0 |

The two extra prompts fall short of our required gain. When each method chose its own eligible pairs, the signed method covered 13 prompts and tried nearly four times as many pairs as the original. With just the paper's six clustering resolutions, all three methods scored zero under both the paper's one-hit screen and the released code's two-hit screen. Our model, discovery sample and layer range differ from Goodfire's. The [experiment and records](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) separate these results from a test of their particular Llama neurons.

**Try this on a circuit you find.** Take its strongest passing interval. Let its surviving neurons compute. Then replay their recorded values. Then supply a different answer's values with the rest of the model active. Write down three predictions before running the edits. The first test asks whether the group can do the work in a changed network. The last asks whether you can move the answer with it.

#### Where was the letter?

Giving the 66 neurons the values from the H prompt left the answer at M. What happens if we give them **the same values on every prompt**?

Here is one of the cards we gave Qwen3-4B.

```text
Card 9011611
Drawer 1 holds K.
Drawer 3 holds X.
Drawer 2 holds H.
Drawer 4 holds Z.
Read drawer 1. Answer with just its capital letter.
```

Change the last line to ask for drawer 2. The answer should change from K to H. Could the model still do that if all 66 numbers stayed fixed?

At the last prompt position we silenced the other MLP coordinates in layers 21 through 28, just before the down projections. We held 65 of the survivors constant and gave the last one, coordinate 138 of layer 28, either of two values. Attention, the residual stream and other positions remained available.

> **[Figure 14.2 · Which part of the answer changed?](https://localsymmetry.github.io/hidden-information-book/ch14.html#fig-drawers)** At −2.5, the first tokens for drawers 1 and 2 were ␠K and ␠H. At +2.5, they were K and H. The chance of a bare capital rose from 15.4% to 86.3% for drawer 1 and from 42.1% to 98.2% for drawer 2. Given a bare capital, the right letter had over 99% probability at all four settings.

Compare the two settings for each drawer. The mark **␠** stands for a space. At −2.5 the model gives a space followed by the right letter in a single token. At +2.5 it gives the bare letter. A grader that demands exactly K or H counts two repairs. A grader that ignores initial spaces counts none.

For either setting the 66 numbers are identical on the two prompts. The outputs differ. Somewhere else in the computation, a difference between the two requests must still be getting through. The original activations were free to vary. Could we predict the letter from them?

##### What happens on the other cards?

We fitted a linear classifier to the 66 unedited activations from one question format and tested it on another, then reversed the roles. On displays containing both candidate letters, it picked the right one **175 times in 256**. We also gave the model another prompt's values while keeping its other neurons active. The donor letter won **0 of 2,048** swaps between opposite answers. A different set of 128 coordinates moved the answer 459 times in that test. The choice of coordinates mattered.

Now silence the surrounding neurons again. On a fresh set of 512 prompts we asked for the correct top token **and** a next-token distribution within 0.2 nats of the original by KL divergence. Silencing all the MLP coordinates in the interval left 6 successes. Writing one fixed recording selected on earlier data raised that to **147**, covering 23 different letters.

The space on the card suggests a simpler check. On a separate sample of 512 prompts, how much of the change survives if we accept the same letter with a space?

| How we score the first token | −2.5 | +2.5 |
|---|---:|---:|
| Require the bare letter | 143 | 369 |
| Trim whitespace from the winning token | 400 | 369 |
| Sum the probabilities of each letter's spellings, then compare the 26 letters | 480 | 488 |

The first two rows grade the **same predictions**. A gain of 226 becomes a loss of 31. The last row asks which letter wins if we restrict the choice to capitals and combine spellings before choosing. On some prompts the preferred letter really did change.

We also tried keeping the other 65 numbers at **each prompt's own values**. We predicted that letting coordinate 138 recompute under suppression would improve the trimmed score. It fell from 459 to 401, even as exact hits rose from 5 to 401. Among the 26 letters the count went from 501 to 502. With the surrounding network intact, changing that coordinate to either fixed value changed none of the 512 top choices.

[Try the recorded drawer experiment](https://localsymmetry.github.io/hidden-information-book/labs/feature-role.html). Compare K and H as you change the request. Then leave the request alone and change the coordinate. How much probability goes to the bare letter H?

##### How many answers can a recording leave undecided?

Here is a small version you can do on paper. Each row is a prompt. A tick means that substituting that column's recording lets the model answer the row correctly.

| Required letter | Recording 1 | Recording 2 | Recording 3 |
|---|:---:|:---:|:---:|
| K, first prompt | ✓ | | |
| K, second prompt | | ✓ | |
| H, first prompt | ✓ | | |
| H, second prompt | | | ✓ |

Give the first K and the first H recording 1. Both succeed. Someone who sees only the recording has to guess between them. Can you do as well on the other two rows?

<details>
<summary><strong>Try sharing recording 2</strong></summary>


Give recording 2 to both remaining rows. The second K succeeds and the second H fails. That makes three correct answers out of four while the observer is still guessing. Four successes would require using recordings 2 and 3 on different letters, telling the observer exactly which letter to guess on those rows.

</details>

With $m$ equally likely prompts for each of two answers, let $C$ count rows with a tick. Join opposite answers when they share a ticked column. Let $M$ be the maximum number of disjoint pairs joined this way. Here $C=4$ and $M=1$.

Allow an oracle to choose a recording for each row, possibly at random. The observer knows the rule and sees only the chosen recording. If the observer's best guessing accuracy may be at most $g$, the largest fraction of successful rows is

$$
S^*(g)=\min\{C/(2m),\,g+M/(2m)\},\qquad 1/2\le g\le 1.
$$

At chance in our table this gives $1/2+1/4=3/4$. Each matched pair lets us keep one extra success without giving away which answer was requested.

<details>
<summary><strong>Why a maximum matching gives both bounds</strong></summary>


By the bipartite matching theorem a set of $M$ rows meets every edge. Remove those rows. Each column now has successful rows of at most one answer, so the observer can guess that answer. Success outside the removed set costs at most $g$ in total probability. The removed rows add at most $M/(2m)$. Only $C$ rows can ever succeed.

Conversely give each matched pair a shared successful recording. Among the remaining rows, pair as many solvable rows as possible with opposite unsolvable rows, then pair the leftovers across answers. Each pair shares a recording that solves at least one member whenever possible. A pair of remaining solvable rows has no common tick, so it loses one success. If the remaining solvable counts are $a,b$ on sides of size $m-M$, there are $\max(0,a+b-(m-M))=\max(0,C-m-M)$ such losses. Every recording is equally likely for each answer. Switching a failed row to a successful recording raises success by $1/(2m)$ and raises optimal guessing by at most that much. Randomize the last switch for a fractional budget.

</details>

In the Qwen experiment, replacing the whole residual stream entering layer 29 made all 512 prompts solvable. We required chance guessing separately in each of 64 groups of eight. Their matchings contained 164 pairs altogether, allowing **256 + 164 = 420** successes. Using recordings of the 66 recomputed coordinates under suppression allowed only 208 successes even with unrestricted guessing. All 208 survived the chance constraint. Always ask how many rows were solvable in the first place.

[The complete account](https://localsymmetry.github.io/hidden-information-book/feature-roles.html) gives the graded version, the failed predictions, the scope of the Lean checks and the results on unfamiliar letters.

#### When This Works — and Where It Breaks
- **Strengths.** Explicit splits, a frozen candidate list and numerical controls make leakage and false discoveries easier to detect. A failed gate can reflect low power or an inadequate reader.
- **Limitations & Failure Boundaries:** (1) Strict sample splitting reduces training data available to Discovery; on tiny datasets ($N < 200$), cross-fitting helps estimation but cannot manufacture independent confirmation environments. (2) A small adjusted $p$-value supplies evidence against the specified null under the sampling assumptions. Assess stability with effect estimates, uncertainty intervals and replication across environments.

#### Practitioner Checklist & Next Bridge
- For a grouped answer, report group mass, conditional choices and the information needed to reconstruct the old answer.
- **Split at the entity/document level; log exact scored denominators; name every paired test.**
- **Add a zero-perturbation precision control (the precision audit’s `Gate 3`, distinct from Gate III above) whenever measuring small mechanistic effects in `BF16`/`FP16`.**
- *Next:* Armed with Part IV's experimental hygiene, we pivot in **Part V** from *finding* hidden information to **reshaping and compressing trained neural networks** — uncovering hidden coordinate symmetries, the `0.0004%` attention-sink quantization trap, and what happens when a Transformer loops over its own weights.

#### Sources and contributions for Chapter 14

**What we contribute.** Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The book also contributes the four-gate workflow, the swapped-rate example and the digit and ink experiments, including failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

The matching argument draws on [optimal transport and robust classification](https://proceedings.neurips.cc/paper/2019/file/02bf86214e264535e3412283e817deaa-Paper.pdf) and [privacy-preserving signals](https://kaihaoyang.com/wp-content/uploads/2024/09/Privacy-Preserving-Signals.pdf). The intervention questions build on [Shilov et al.](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf), [Gong et al.](https://arxiv.org/abs/2607.01940) and [the previous Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/12b8fae242b26f95a9d2e5a00f23e0434de5a0c2/labs/community).

[Recorded examples and scoring rules](https://localsymmetry.github.io/hidden-information-book/records.html#qwen-and-the-four-row-problem). The proof for two answers assumes equal class sizes and allows randomized choices within a fixed menu of recordings.

##### Earlier and related work

- [Eckart & Young (1936), The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367). Best low-rank approximation in Frobenius norm. The Gaussian quadratic variance identity turns the discarded squared singular values into Problem 4.4’s prediction error.
- [Clopper & Pearson (1934), The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial](https://doi.org/10.1093/biomet/26.4.404). Gate II uses a one-sided exact binomial limit with a separate Bonferroni adjustment. Shared-entity comparisons need their own dependence analysis.
- [Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters](https://doi.org/10.1111/ectj.12097). Orthogonal scores and cross-fitting explain the product of nuisance errors under suitable conditions. A single residual alone can have first-order bias.
- [Rafailov et al. (2023), Direct Preference Optimization: Your Language Model Is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). Equations 4–5 connect the reference-weighted exponential tilt and the implied reward. The chapter compares unrestricted optima and makes no empirical claim about an RLHF run.
- [Du, Hu & Lee (2018), Algorithmic Regularization in Learning Deep Homogeneous Models: Layers are Automatically Balanced](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html). The scalar balance invariant follows after rescaling the factors by their learning rates. The finite-step swap argument uses a separate symmetry.
- [Jeffrey (1988), Conditioning, kinematics, and exchangeability](https://www.cambridge.org/core/books/abs/probability-and-the-art-of-judgment/conditioning-kinematics-and-exchangeability-1988/E06836F98796C52E0F49B0CB20868840). Probability kinematics revises partition masses while retaining within-group conditionals. The frozen reader implements this update.
- [Barlow & Brunk (1972), The Isotonic Regression Problem and Its Dual](https://doi.org/10.1080/01621459.1972.10481216). Order-constrained fitting and dual optimality are antecedents of Theorem 14.1. The chapter selects the rivals and solves two KL objectives on a probability simplex.
- [Li et al. (2019), Certified Adversarial Robustness with Additive Noise](https://proceedings.neurips.cc/paper_files/paper/2019/file/335cd1b90bfa4ee70b39d08a4ae0cf2d-Paper.pdf). Lemma 1 gives a Rényi bound for changing the winner. In the order-one limit it recovers the reverse KL cost for a single group and one challenger.
- [Jochmans & Weidner (2019), Fixed-Effect Regressions on Network Data](https://arxiv.org/abs/1608.01532). Connectedness identifies additive effects up to normalization. Once the presentation offset is removed, two orderings form a bipartite design with one connected component per permutation cycle.
- [Chujie Zheng et al. (2024), Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882). PriDe separates option content and identifier priors in log probabilities. Its estimation scheme includes the full set of cyclic shifts.
- [Zeng et al. (2026), LLM-RankFusion: Mitigating Intrinsic Inconsistency in LLM-based Ranking](https://openreview.net/notes/edits/attachment?id=VJ78wIm5pm&name=pdf). Section 4.1.2, pp. 6–7 averages log-odds from swapped presentations to cancel additive position bias. This is exactly the two-choice case of Theorem 14.2.
- [Jinquan Zheng et al. (2026), Mitigating Selection Bias in Large Language Models via Permutation-Aware GRPO](https://aclanthology.org/2026.acl-long.1621/). Section 3 combines accuracy and consistency across permutations. The binary derivative here uses a different reward, paying for two independent correct choices.
- [M. C. Chakrabarti (1963), On the C-matrix in design of experiments, via Peter J. Cameron, Block designs](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4). Cameron’s Theorem 1 attributes the connected-design criterion to Chakrabarti. Treat contents as treatments and positions as blocks after removing presentation offsets. The cycle identifies every contrast.
- [Shubham Anand Jain et al. (2022), PAC Mode Estimation using PPR Martingale Confidence Sequences](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Appendix D gives the forward KL boundary in the one-group, one-rival case. Theorem 14.1 also considers multiple prescribed ranks, reverse KL and fixed group masses.
- [Kaynak & Alpaydin (1998), Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). The book’s handwriting studies re-split the 1,797 examples distributed with scikit-learn. These experiments use a different sample from the MNIST study in Chapter 3.
- [scikit-learn contributors, load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Documents the 8 × 8 images and their source in the UCI test subset.
- [Geiger et al., Causal Abstraction](https://arxiv.org/abs/2301.04709) develop the interchange framework. [Makelov, Lange and Nanda](https://arxiv.org/abs/2311.17030) explain how an apparent effect can mislead in subspace patching. Our native intervention replaces the full vector at one site.
- [Feng and Steinhardt](https://arxiv.org/abs/2310.17191) study contextual binding. [Yang et al.](https://arxiv.org/abs/2402.16837) and [Biran et al.](https://arxiv.org/abs/2406.12775) investigate intermediate entities in multi-hop queries. The controlled permutations here distinguish the possible answers without relying on factual recall.
- [Vinyals, Fortunato and Jaitly, Pointer Networks](https://arxiv.org/abs/1506.03134) use attention to point into an input. [See, Liu and Manning](https://arxiv.org/abs/1704.04368) sum copy probabilities over occurrences. [Cohen, TensorLog](https://arxiv.org/abs/1605.06523) and [Yang, Yang and Cohen, Neural LP](https://arxiv.org/abs/1702.08367) connect rule execution to differentiable operations on relations.
- [Witsenhausen (1976)](https://doi.org/10.1109/TIT.1976.1055607) treats zero-error coding with side information. [Ding and Rhee (2013)](https://doi.org/10.4169/college.math.j.44.2.108) give the exact stochastic inverse result. A [discussion of near inverses](https://math.stackexchange.com/questions/5119790/inverse-of-a-stochastic-matrix-is-nearly-stochastic-iff-it-is-nearly-permutation) uses a different error criterion. Theorem 14.3 uses minimum diagonal success and a sharp row bound. Priority for this quantitative formulation is open.
- [Qwen Team, Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) describes the model family. The restricted letter-choice results are Gnomon experiments.
- [Bojie Li, Models Take Notes at Prefill](https://arxiv.org/abs/2606.17107) reports that the cache can retain a conclusion after the field changes. [Loos and Eberle](https://arxiv.org/abs/2610.41480) examine KV-cache patching. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) analyze how patch design and scoring affect conclusions.
- [Shilov et al., Large-scale Neuron Community Discovery](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf#page=24) give the copying group and its subset ablations. [Ma et al., Hidden APIs in Language Models](https://arxiv.org/abs/2607.27617) compare hidden states by their later use and evaluate transfers. [Huang et al., RAVEL](https://aclanthology.org/2024.acl-long.470/) test changes alongside protected attributes.
- [Makelov, Lange and Nanda](https://arxiv.org/abs/2311.17030) explain how an edit can activate an otherwise dormant path. [Liu and Chen](https://arxiv.org/abs/2609.39243) test deliberately planted routes. Our two small circuits give an exact indistinguishability example at a specified cut.
- [Keysers et al.](https://arxiv.org/abs/1912.09713) separate familiar components from novel combinations. [Yao et al.](https://arxiv.org/abs/2311.04056) study identification from overlapping views under different assumptions. The four questions use elementary permutation conjugation. Choosing questions by pair separation uses classical test cover and minimum distance.
- [De Bontridder et al.](https://iris.landsbokasafn.is/en/publications/approximation-algorithms-for-the-test-cover-problem/) treat test cover. [Hamming (1950)](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf) develops error-correcting codes. We use the same separation principle for questions with several possible answers.

##### Project records

- [Can the same neurons explain and move an answer?](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) gives the plans, code and intervention records. We adapted the [Goodfire implementation](https://github.com/goodfire-ai/neuron-communities/tree/f0fc9db972992ac00598812f998c5ce26ff9f4db) to [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext). The comparison uses the [Curveball null model](https://www.nature.com/articles/ncomms5114) and a local implementation of [Leiden clustering](https://arxiv.org/abs/1810.08473).

- [Gnomon, What does the signal carry?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Probes.md) gives the probe designs. [Proofs and limits](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Switchboard.md) sharpens the error threshold when the reader covers every transcript. [Executable checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/check_probes.py) reproduce the finite cases.
- [Gnomon, A fact and its consequences](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). The two seven-position grids include the failed projection from matched to conflicting donors.
- [Gnomon, Decoder messages](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge). The study includes the message proof checks, query training, full-forward controls and direction tests.
- [LocalSymmetry / Gnomon (2026), Rank calculations](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/rank_cost.py). Numerical tests of the two KL directions, with the hypotheses in the chapter.
- [LocalSymmetry / Gnomon (2026), Cyclic score recovery](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/cyclic_readout.py). Checks the error bound, sharpness witnesses and the binary reward derivative.
- [LocalSymmetry / Gnomon (2026), Digit study by seed](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/digits_results.json). The same test split is reused across seeds. This file records the project’s runs.
- [LocalSymmetry / Gnomon (2026), NEURAL-DISTILL-04](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2314-L2350). The dense experiment reports shifted centered R² of 0.99741 and 0.04783. The full and rank-two fits here are numerical illustrations of the population bound. The earlier model-precision audits still need run-level records.

---

## Part IV Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 12](https://localsymmetry.github.io/hidden-information-book/ch12.html#sources-and-contributions-for-chapter-12), [Chapter 13](https://localsymmetry.github.io/hidden-information-book/ch13.html#sources-and-contributions-for-chapter-13), [Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#sources-and-contributions-for-chapter-14). The numerical examples and worked solutions are Gnomon teaching materials.
### *Riccati Dynamics and Unequal Learning Times, SwiGLU Saddles, Experimental Hygiene Clinics, and Dense-Signal Walls*

These four exercises test both the exact differential equations of neural feature learning (Chapters 12–13) and the statistical/numerical forensics needed to prevent false discoveries (Chapter 14).

#### Problem 4.1 (★ Computation) — Riccati Dynamics and Unequal Learning Times & Coverage Regularization Floor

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
increase in samples at fixed variance and fixed signal-to-noise ratio (and if each rung drops to $0.5$, 6 rungs cost $4^6 = 4{,}096\times$!).

**(c) Unit Normalization & Same-Sign Boost:**  
Because $\widehat{\mathbb{E}}_e[S^2] = \frac{1}{n_e}\sum_{i\in e} S_i^2$ is constant within environment $e$:
$$\frac{1}{n_e}\sum_{i \in e} P_i S_i = \frac{1}{\widehat{\mathbb{E}}_e[S^2]}\left(\frac{1}{n_e}\sum_{i\in e} S_i^2\right) = \mathbf{1}.$$
For $\rho_1 = 0.99, \rho_2 = 0.80$ with $\omega = (0.5, 0.5)$: $\bar\rho = 0.895$ and $\operatorname{Var}_\omega(\rho_e) = \frac{1}{4}(0.99 - 0.80)^2 = \frac{0.0361}{4} = \mathbf{0.009025}$.
- At $\lambda = 0$ (ERM): $C_{\mathrm{env}}(0) = 1 - 0.895^2 = \mathbf{0.198975}$.
- At $\lambda = 100$: $C_{\mathrm{env}}(100) = 0.198975 + 100(0.009025) = \mathbf{1.101475}$ — a **`5.54×` increase in the coefficient** at the same sample size.
</details>


#### Problem 4.3 (★★★ Debugging Clinic) — Forensic Hygiene Clinic: Three Silent Mirages

A lab notebook claims three discoveries. Diagnose the **exact quantitative failure** behind each one:

**(a) The Denominator Mirage:** A quantized LLM evaluation runs `8` context windows of `512` tokens (`4,096` input tokens total) using a perplexity harness that scores only the second half of each window (`255` next-token predictions per window). The report claims `"P99 KL over 4,096 tokens"` with standard errors computed as if all `4,096` tokens were independent. What is the **actual scored denominator**, how many individual tokens control `P99`, and what sampling assumptions would justify a window-level bootstrap?

**(b) The `BF16` Sub-ULP Mirage:** `BF16` stores `1` sign bit, `8` exponent bits, and **`7` explicit mantissa bits**, so the unit in the last place for $x \in [2^k, 2^{k+1})$ is $\operatorname{ULP}_{\mathrm{BF16}}(x) = 2^{k - 7}$. Compute exact $\operatorname{ULP}_{\mathrm{BF16}}$ at $x = 1.0$ and $x = 4.0$, and compare both to a mechanistic suffix perturbation of magnitude `0.004`. How could rounding affect a non-additivity measurement? Illustrate with a positive perturbation at each value under round-to-nearest.

**(c) The Unidentifiable Shortcut:** An engineer runs unit-normalized environment agreement (`C_env`) across three hospitals where a spurious scanner artifact correlates identically with disease ($\rho_1 = \rho_2 = \rho_3 = +0.95$), then deploys at Hospital 4 where $\rho_4 = -0.95$. How much does the environment penalty add to $C_{\mathrm{env}}$? What can you infer about deployment?

<details>
<summary><strong>Show Worked Solution (Problem 4.3)</strong></summary>

**(a) Exact Denominator & Clustering Audit:**  
- Actual scored positions: $8 \times 255 = \mathbf{2{,}040}$ (eight fewer than half the claimed `4,096`).
- Extreme `P99` tail count: $0.01 \times 2{,}040 = \mathbf{20.4}$ tokens (just ~20 positions!).
- If the eight windows are independent samples, resample whole windows and treat uncertainty estimates from eight clusters cautiously. If windows share documents, resample independent documents or the higher-level sampling unit.

**(b) Exact `BF16` ULP Calculation:**  
- At $x = 1.0 = 2^0$: $\operatorname{ULP}_{\mathrm{BF16}}(1.0) = 2^{-7} = \frac{1}{128} = \mathbf{0.0078125}$.
- At $x = 4.0 = 2^2$: $\operatorname{ULP}_{\mathrm{BF16}}(4.0) = 2^{2 - 7} = 2^{-5} = \frac{1}{32} = \mathbf{0.03125}$.

A positive perturbation of $0.004$ is 51.2% of the upward spacing at $1$ and 12.8% at $4$. In BF16, rounding to nearest gives $1.004\mapsto1.0078125$ and $4.004\mapsto4$. Unequal rounding errors can survive subtraction in an interaction contrast. Run a zero-perturbation control and repeat the measured computation in FP32, where the upward spacing at $1$ is $2^{-23}$.

**(c) Observational Identifiability Ceiling:**  
Because $\rho_1 = \rho_2 = \rho_3 = 0.95$, the inter-environment variance is **$\operatorname{Var}_\omega(\rho_e) = 0$**! Hence $C_{\mathrm{env}} = 1 - 0.95^2 + \lambda(0) = 0.0975$ gets **zero lift** from the penalty. This statistic supplies no warning of the sign reversal. Other measured variables or assumptions might still identify the shortcut. A shifted validation environment could reveal the reversal directly.
</details>


#### Problem 4.4 (★★★★ Systems Challenge) — Dense-Signal Distillation Wall & Entity-Split 4-Gate Protocol

**(a) The Dense-Signal Distillation Wall:** Suppose true data follow an isotropic quadratic signal $Y = \frac{\|Z\|^2 - d}{\sqrt{2d}}$ with $Z \sim \mathcal{N}(0, I_d)$ in dimension $d = 30$ (so $\operatorname{Var}(Y) = 1$, symmetric coefficient matrix $A = \frac{1}{\sqrt{2d}} I_{30}$). A team insists on distilling every discovered neural signal into a rank-$r = 3$ quadratic formula $\widehat Y = Z^\top B Z - \operatorname{tr}(B)$ ($B=B^\top$, $\operatorname{rank}(B) \le 3$) before certifying it. Using the Eckart–Young theorem ($\|A - B\|_F^2 \ge \sum_{j > r}\sigma_j(A)^2$), prove the **exact minimum variance lost** ($1 - r/d$) and the **maximum possible $R^2$** any rank-3 formula can achieve.

**(b) Independent Confirmation Protocol.** You are auditing a fraud-risk feature discovery pipeline on a dataset of `10,000` customers (`250,000` transactions) across `4` regional banks. After exploring freely on Discovery, you freeze $Q = 5$ candidate models (including both distilled probes and an undistilled dense MLP) and require Family-Wise Error Rate $\alpha = 0.05$ across Gate II. Specify: (1) the exact entity-split partition rule, (2) the Bonferroni per-candidate significance level $\alpha / Q$, and (3) how keeping the undistilled dense candidate eligible prevents the trap from part (a).

<details>
<summary><strong>Show Worked Solution (Problem 4.4)</strong></summary>

**(a) Exact Eckart–Young Variance Floor:**  
For $Z \sim \mathcal{N}(0, I_d)$ and any symmetric matrix $M$, $\operatorname{Var}(Z^\top M Z) = 2\|M\|_F^2$. Writing the true signal as $Y = Z^\top A Z - \operatorname{tr}(A)$ with $A = \frac{1}{\sqrt{2d}} I_d$, its singular values are all equal: $\sigma_1 = \dots = \sigma_d = \frac{1}{\sqrt{2d}}$, so $\operatorname{Var}(Y) = 2\|A\|_F^2 = 2\cdot d\cdot \frac{1}{2d} = 1$.  
For any symmetric rank-$r$ approximation $B$, Eckart–Young gives:
$$\operatorname{MSE}(Y, \widehat Y) = 2\|A - B\|_F^2 \;\ge\; 2\sum_{j = r+1}^d \sigma_j(A)^2 = 2(d - r)\frac{1}{2d} = \mathbf{1 - \frac{r}{d}}.$$
Equality is attained by $B=P/\sqrt{2d}$ for any rank-$r$ orthogonal projector $P$. At $d = 30, r = 3$, **at least $1 - 3/30 = \mathbf{90.0\%}$ of variance is irreversibly lost**, capping *every* rank-3 distilled formula at **$R^2 \le \mathbf{0.100}$**!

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

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-15)

[Coordinate changes](#opening-failure-intuition) · [Independent edits](#which-facts-can-we-move-separately) · [The cost of an operation](#what-does-one-division-buy) · [Errors across layers](#how-fragile-is-one-layer) · [Choosing the connections](#what-should-a-network-keep) · [What the task forces](#can-a-task-force-a-residual-stream)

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
1. **Attention `V–O` Bridge (Full $\mathrm{GL}_{d_v}$):** Because attention computes a weighted sum $O_h \sum_i p_i(W_{V,h} x_i) = (O_h M^{-1})\sum_i p_i(M W_{V,h} x_i)$, every invertible $M$ works in real arithmetic when the attention weights are unchanged. With grouped-query attention, all query heads sharing a value projection must compensate the same $M$ in their output blocks.
2. **RMSNorm Fan-Out Positive Diagonal:** Positive diagonal scalings pushed out of RMSNorm into adjacent projections.
3. **SwiGLU neuron permutations and scaling.** Apply the same hidden permutation to gate and up outputs and undo it on the down projection. An invertible diagonal scaling on the linear up branch can be canceled by the down projection. Arbitrary rescaling inside the nonlinear gate is a different operation.
4. **RoPE pair centralizer.** For an isolated real frequency pair with a rotation angle outside $\pi\mathbb Z$, the invertible commuting maps are $\mathbb R_{>0}\cdot\mathrm{SO}(2)$. Repeated frequencies can also mix, and a scalar rotation imposes no restriction within its plane.

To choose the optimal continuous coordinate system on a $\mathrm{GL}_d$ bridge, measure activation covariance $P := \mathbb{E}[v v^\top]$ and downstream output sensitivity $Q := W_2^\top \Gamma W_2$. Under $M$, they transform oppositely ($\widetilde P = M P M^\top$, $\widetilde Q = M^{-\top} Q M^{-1}$), so $\widetilde P \widetilde Q = M(PQ)M^{-1}$ preserves the **Hankel singular values** $\sigma_j := \sqrt{\lambda_j(PQ)}$.

> **Theorem 15.1 (Optimal $\mathrm{GL}_d$ Balanced-Hadamard Gauge & Exact Latent Truncation — `Q.3 / Q.3b`).**
> 1. *Global Continuous Lower Bound:* For positive definite $P,Q$ and every $M \in \mathrm{GL}_d(\mathbb{R})$, both per-channel risk $J_{\mathrm{chan}}(M) = \sum_j \widetilde P_{jj}\widetilde Q_{jj}$ and per-row risk $J_{\mathrm{row}}(M) = \frac{1}{d}\operatorname{Tr}(\widetilde P)\operatorname{Tr}(\widetilde Q)$ satisfy
>    $$J_{\mathrm{chan}}(M),\; J_{\mathrm{row}}(M) \;\ge\; \frac{1}{d}\left(\sum_{j=1}^d \sigma_j\right)^2,$$
>    attained by diagonalizing $P^{1/2} Q P^{1/2} = U \Sigma^2 U^\top$, setting $M_{\mathrm{bal}} := \Sigma^{1/2} U^\top P^{-1/2}$ (so $\widetilde P = \widetilde Q = \Sigma$), and then, when one exists, rotating by a normalized flat Hadamard matrix $H_d$: $M^* = H_d M_{\mathrm{bal}}$.
> 2. *Scope of the construction.* The displayed inverse needs nonsingular covariance and the balancing transform needs positive singular values. Truncate in the balanced singular directions before any mixing. With singular data, reduce to a justified active subspace or analyze the limiting problem separately. A flat real Hadamard matrix is sufficient. At other widths an orthogonal equalizer still exists. Successive plane rotations can set one diagonal entry at a time to the mean of the remaining entries, which stays fixed throughout. For the lower bound, factor $Q^{1/2}P^{1/2}=(Q^{1/2}M^{-1})(MP^{1/2})$. Expanding into rank-one terms bounds the nuclear norm $\sum_j\sigma_j$ by $\sum_j\sqrt{\widetilde Q_{jj}\widetilde P_{jj}}$. Cauchy–Schwarz bounds its square by each of $dJ_{\mathrm{chan}}$ and $dJ_{\mathrm{row}}$.
> 3. *Why a rotation alone can lose.* An orthogonal change preserves both traces, so the per-row risk stays at $\operatorname{Tr}(P)\operatorname{Tr}(Q)/d$. This exceeds the optimum whenever $\operatorname{Tr}(P)\operatorname{Tr}(Q)>(\sum_j\sigma_j)^2$.
> 4. *Exact Latent Truncation (`Q.3b`):* Dropping channels $j > r$ in the balanced basis $M_{\mathrm{bal}}$ reduces stored value width $d_v \to r$ with exact mean squared error in the fixed linear output metric $Q$ (order the $\sigma_j$ from largest to smallest) $\mathcal{E}_{\mathrm{trunc}}(r) = \sum_{j=r+1}^d \sigma_j^2$.

#### Two readers, one protected bank

Return to the [handwriting exercise](https://localsymmetry.github.io/hidden-information-book/ch14.html#opening-failure-intuition). An old reader needs to distinguish **1 from 7**. Another needs **1 from 9**. Both distinctions can disappear behind the single word *odd*. If we want to preserve them, should we store two independent scores, a common representation, or nothing extra?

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

The trace minimum is the binary state-discrimination dual behind the [Holevo–Helstrom theorem](https://cs.uwaterloo.ca/~watrous/TQI/TQI.3.pdf). For $\operatorname{tr}(A+B)>0$, divide both matrices by that trace to get two weighted states, then rescale the optimum. A zero matrix can be given weight zero. If both vanish the answer is zero. We use this value to construct a bank at the minimum width and lift it to the available features.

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

### Which facts can we move separately?

A reader can report the contents of either of two boxes. A third reader reports whether the contents match. All three are perfectly accurate. You want to replace the first fact and leave the second alone. **What should happen to the third answer?**

If you replace A by B in the pair (A,A), the answer must change from Yes to No. If you replace A by B in (A,C), the answer must stay No. So we need to know how a change combines with the surrounding facts. In [the two-box lab](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html), the comparison followed the last position even when the reported letters changed. Those answers leave open how the decoder computes equality.

##### Keep the boundary visible

Take a small piece of a computation. Label every connection across its boundary. For a finite system, record a number for every combination of those labels. This array is a **tensor**. A boundary label might select a value in memory, a question, a setting of an experimental switch or a possible response.

As an example, let $T(a,b,c)$ be 1 for the four even-parity binary triples and 0 otherwise. Fix any two bits and the third follows. Sum over any one bit and you get a table of ones. Every two-bit marginal of the uniform distribution on those four triples looks independent. The three-way constraint is essential.

A deterministic operation $y=f(x)$ has a tensor $\mathbf 1\{y=f(x)\}$. To join two operations on a shared index, multiply their entries and sum over that index. For example,

$$
C(a,c)=\sum_b A(a,b)B(b,c).
$$

This is **contraction**. With more exposed indices we use the same rule. If a value feeds three consumers we must enforce equality of its copies. Grouping several operations into one larger tensor leaves every external contraction unchanged. This is just distributivity over finite sums. A reverse query can have several solutions or none. Deciding where we may intervene still requires the directed computation and a rule specifying what the intervention replaces.

A transformer has continuous states. We can form a finite tensor by *running* a grid of interventions, keeping one axis for each switch and one for the measured responses. All claims about that table are relative to the measured grid. An exact contraction of local finite operations and a table of responses sampled from a nonlinear network have different justifications.

##### A spectrum needs a cut

Put some indices on the row side and the others on the column side. The result is a matrix, called an unfolding. Its singular values give a **cut spectrum** once we declare inner products and weights. Moving an index across the cut can change the spectrum. Regrouping within a side only reorders coordinates.

On a tree of tensor contractions, deleting an edge splits the exposed axes into two sets. A bond with $r$ states writes the corresponding unfolding as a sum of $r$ outer products. Its rank is at most $r$. Over the reals, the unfolding ranks on all edges of a tree are simultaneously attainable as bond dimensions. One can see why by taking bases for the column spaces at each subtree. A parent's space lies inside the tensor product of its children's spaces. Expand each parent basis in those child bases, working up to the root. This classical result concerns unconstrained tensor cores. A nonnegative or otherwise restricted implementation may need more room.

**Why the list of spectra is incomplete.** Consider two tensors with the only nonzero entries

$$
T_{000}=1,\quad T_{011}=2,\quad T_{101}=3,\quad T_{110}=\pm6 .
$$

Each of the three cuts has two orthogonal rows. The pairs of squared row lengths are $(5,45),(10,40),(37,13)$ for either sign. Even the complete three Gram matrices agree. Now contract the first index against $(x,y)$. With the second bit indexing rows and the third indexing columns, the resulting matrix and its determinant are

$$
\begin{pmatrix}x&3y\\ \pm6y&2x\end{pmatrix},
\qquad 2x^2\mp18y^2 .
$$

At $(x,y)=(3,1)$ one response loses a direction while the other remains invertible. The relative signs at a junction have experimental consequences. The [research notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary) give a rank proof, an integer example and a cycle on which edge capacities mislead.

##### Can a determinant find separate blocks?

Take a nonzero real tensor with at least three ports. Fix an inner product on each port and use orthonormal coordinates. Ask whether every port has two perpendicular sets of directions, with one part of the tensor using only the first set on every port and the other part using only the second. First remove unused directions on each port by restricting to the column space of the unfolding with that port on the row side.

Choose a symmetric matrix $X_i$ on each port. Let $X_i^{(i)}T$ mean that we apply the matrix on that port alone. Build a linear system $L$ requiring all these answers to agree. The common identity tuple $\iota$ always solves it. If a split exists, its projectors give a solution linearly independent of $\iota$. Conversely, take such a solution and diagonalize each $X_i$. Every nonzero entry of the tensor must meet the same eigenvalue at every port. Grouping by that value gives a split.

Thus $\det(L^\top L+\iota\iota^\top)>0$ means there is only one block. In practice compute a rank. [The full proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Structure.md) shows that the nullity of $L$ counts the finest blocks. Adding $\iota\iota^\top$ to $L^\top L$ removes just the identity direction.

For a tree we can write the equations at each small tensor separately. Include every exterior port. Each internal edge must leave exterior ports on both sides when cut. At each small tensor, every unfolding with one port on the row side must have full row rank. Use symmetric matrices on the exterior ports. Allow an arbitrary matrix at one end of each internal bond and use its transpose at the other end.

In the worked example, 98 small tensors form a chain with 100 binary exterior ports. The expanded table would contain $2^{100}$ numbers. The local system uses **688 unknowns**. Change the internal coordinates and the count stays at two blocks. Change the computation at just one junction and it drops to one.

##### What a fixed linear edit can do

Choose a full grid of facts. Write $h(a,b)$ for a vector at a particular stage, with $a$ the group of facts to replace and $b$ everything to keep. The vector can include several recorded responses. To change $(a,b)$ with a donor $(c,d)$ we try

$$
h(a,b)+P\big(h(c,d)-h(a,b)\big).
$$

The desired result is $h(c,b)$. Here $P$ is a single fixed linear map. We may measure error through a specified linear reader $M$. Use $M=I$ to demand the entire state. Define

$$
U=\operatorname{span}\{h(c,b)-h(a,b)\},\qquad
V=\operatorname{span}\{h(a,d)-h(a,b)\}.
$$

Each span uses every allowed setting of the displayed variables. Take a direction $w$ in both spaces. Exact agreement through the reader requires $MPw=Mw$ for a change of the first fact and $MPw=0$ for a change of the second. A shared direction causes trouble precisely when the reader sees it. Two different directions can have the same reading, so intersect the spans **before** applying $M$.

> **Theorem 15.4 · The unavoidable edit error.** Let $D(P)$ be the span of all measured edit errors over every recipient and donor. With $b_0=\dim M(U\cap V)$ and $u=\dim MU$, for every nonnegative integer $r$,
>
> $$
> \min_{P^2=P,\ \operatorname{rank}P\le r}\dim D(P)
> =\max\{b_0,u-r\}.
> $$
>
> Allowing any fixed linear map of rank at most $r$ gives the same minimum. In particular, exact replacement is possible precisely when $M(U\cap V)=0$ and $r\ge u$.

<details>
<summary><strong>The obstruction and the editor that attains it</strong></summary>

Subtract the desired vector. In the donor difference, first move from $(a,b)$ to $(c,b)$ and then to $(c,d)$. The measured errors span exactly

$$
D(P)=M(P-I)U+MPV.
$$

Both terms occur separately by keeping one fact fixed. For $w\in U\cap V$, subtract the errors $M(P-I)w$ and $MPw$ to obtain $Mw$ up to sign. Also $MU\subseteq D(P)+\operatorname{im}(MP)$. These facts give the lower bounds.

Choose a basis of $M(U\cap V)$, extend it to a basis of $MU$, and lift the added vectors to $U$. Keep $k=\min(r,u-b_0)$ of the added lifts. Their span is disjoint from $V$. Complete a basis of $U$ with the other added lifts, lifts in the intersection for its image basis, and a basis of $U\cap\ker M$. Project onto the kept lifts, killing all the other basis vectors and all of $V$. This is consistent because the killed part of $U$ contains $U\cap V$. Extend by zero on any remaining complement. The resulting projection has rank $k$ and leaves error span of dimension $u-k$.
</details>

The theorem counts independent directions of error. It does not bound their lengths. The projection can be oblique and poorly conditioned. A nonlinear reader or a different allowed family of edits requires its own test.

##### The cost of comparing two letters

Let $e_a$ denote the one-hot vector of a letter. Compare the following two records.

| Record | First fact alone can move | Second fact alone can move | Shared dimension |
|---|---:|---:|---:|
| $(e_a,e_b)$ | 3 directions | 3 directions | 0 |
| $(e_a,e_b,\mathbf1\{a=b\})$ | 4 directions | 4 directions | 1 |

There are four possible letters. In the second record, take the change from A to B once with the other letter A and once with the other letter B. Subtracting the two changes cancels the letter coordinates and leaves twice the comparison coordinate, up to sign. Either fact can move that coordinate alone in its span. It is the only shared direction.

A rank-three projection copies the first letter exactly, preserving the second. The single remaining coordinate can be repaired by recomputing $e_c^\top e_b$. That bilinear operation combines the transferred and retained facts. A fixed linear edit of the second record cannot do the whole job. A larger hidden state could contain other useful features.

##### Finding the pieces before naming them

For many factors, form $U_i$ from all changes of factor $i$ alone. For an index set $S$ put $U_S=\sum_{i\in S}U_i$. This equals the span of all changes of the whole group by changing one factor at a time. With the identity reader and no width cap, the minimum error dimension across that cut is

$$
\lambda(S)=\dim U_S+\dim U_{S^c}-\dim U_{\rm all}.
$$

This familiar subspace connectivity function gives a direct construction. Gather basis vectors for all the $U_i$, tagging each with its factor of origin. Pick a basis for their total span from the gathered vectors. Express every gathered vector in that basis. Join its tag to every tag with a nonzero coefficient. Keep isolated tags.

> **Corollary.** The connected components are the unique finest partition allowing all groups to be replaced independently by fixed linear projections on these states.

<details>
<summary><strong>Why the construction does not depend on the chosen basis</strong></summary>

The vectors in each component expand entirely in disjoint sets of basis vectors. The component spaces therefore form a direct sum. Its coordinate projections carry out all replacements. Conversely any exact split has zero intersection by Theorem 15.4. A basis chosen from its two sides must restrict to a basis on each side, by the direct sum. No expansion can cross that split. Thus the algorithm respects every admissible split, even when the intermediate graph changes with the basis.
</details>

Pairwise intersection tests can miss the whole obstruction. Three factors can change a state along $(1,0),(0,1),(1,1)$ respectively. No two lines intersect away from zero. The third direction lies in the span of the first two. All three must stay together for independent linear replacement. This is one reason to examine the whole tensor.

The [companion proofs and checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary) give a tree of compatible minimum-error projections, a spectrum measuring the size of the obstruction and an additive readout where exact integer coefficients require five channels, exact real coefficients four and an arbitrarily close real fit three. These widths count columns. The bit cost of the coefficients is a separate question.

#### When the connections form a loop

Connect three identical tensors in a triangle. At each site a bit selects a matrix,

$$
M_0=\begin{pmatrix}1&1\\0&1\end{pmatrix},\qquad
M_1=\begin{pmatrix}1&0\\-1&1\end{pmatrix}.
$$

The external table is $T_{ijk}=\operatorname{tr}(M_i M_j M_k)$. Multiply the matrices. The answer is two when all three bits agree and zero otherwise. That gives two perpendicular blocks.

Now try sliding the distinction between zero and one along a single internal edge, as we did for trees. A candidate matrix $Z$ would have to satisfy $ZM_0=xM_0$ and $ZM_1=yM_1$. Both matrices are invertible. Hence $Z=xI=yI$ and the local test sees only one block. It missed the cancellations around the triangle.

> **Theorem 15.5 · A test that survives loops.** Take a nonzero real tensor on at least three exposed axes and remove the unused directions on each axis. Choose any connected graph on those axes. For each edge $ij$ let $F_{ij}$ be the unfolding with that pair as rows and let $G_{ij}=F_{ij}F_{ij}^\top$. The dimension of the solution space in symmetric matrices $X_i$ of
>
> $$
> (X_i\otimes I-I\otimes X_j)G_{ij}=0
> $$
>
> is the number of finest simultaneous orthogonal blocks. Even a path of pairs suffices.

<details>
<summary><strong>How pairs detect a global block</strong></summary>

The column spaces of $F$ and $FF^\top$ agree over the reals. Each equation therefore tests equality of the two actions on the full tensor. Equality propagates along the comparison graph. As in the determinant test above, the common actions form a commuting algebra. Its joint eigenspaces give the finest blocks and each block projector belongs to the algebra. Every solution is a scalar on each block. This proves the dimension formula.
</details>

These are **reduced Gram matrices**. They retain inner products of whole rows, including off-diagonal terms. Ordinary two-variable marginals of a probability table cannot replace them. On a ring of fixed local dimensions we can compute all adjacent Grams and solve the path equations in linear arithmetic time. On a general network obtaining even one Gram may be expensive.

A nearly shared action raises a second question. If we round it to two groups, how much of the tensor falls between them? The [stability bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Stability.md) controls that mass. It also explains how a very small group can produce a convincing spectral signal. [The complete ring argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Rings.md) includes an exact algorithm and the failure of single-edge tests.

### What does one division buy?

Consider two memories, $10$ and $01$. A reader reports only the number of ones. Its answer is one in either case. Write zero into the first slot of each. Now the answers are zero and one. Keeping only the previous answer leaves no way to perform this update.

A record of a state suffices for future questions if two states with the same record give the same answers after **every allowed sequence of edits**. If there are $K$ predictive labels, a pair that can be distinguished can already be distinguished by at most $K-2$ edits. Partition by the current answers. Refine the classes according to what happens after one more edit. Every strict refinement adds a class. Once nothing changes, no longer sequence helps. The [formal proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Future.lean) includes the distinction between predicting all answers and updating the record itself.

Now store $n$ bits and allow writing either value into any slot. Give an attention head $n$ fixed positions of score zero and value one, plus $n$ positions of score $x_i\log 2$ and value zero. Its entire answer is

$$
f(x)=\frac{n}{2n+\sum_i x_i}.
$$

[Try the fourteen-bit example](https://localsymmetry.github.io/hidden-information-book/labs/one-division.html). You can make two memories agree, change the same bit in both, and compare three ways of answering.

> **Theorem 15.6 · The cost of a linear answer.** Suppose the stored features may be arbitrary real functions of all $n\ge1$ bits. Require each specified write to act by one fixed matrix, exactly, on the stored vector. With one division at readout, $n+1$ features suffice and even an arbitrary readout cannot do better. With a linear readout the exact minimum is $2^n$. A constant feature counts toward the width.

<details>
<summary><strong>What the update matrices force us to keep</strong></summary>

Store a constant and the bits. Every write is linear in these coordinates and one division gives the answer. To see why fewer cannot suffice, write $\phi$ for any exact code. Each $v_i=\phi(e_i)-\phi(0)$ is nonzero. Resetting coordinate $j$ to zero fixes $\phi(0)$ and every $v_i$ except $v_j$, which it kills. Subtract that reset from the identity to isolate any one coefficient in a linear dependence. Also $\phi(0)$ cannot be zero because a linear write must take it to a distinguishable code. These $n+1$ vectors are therefore independent.

For the linear readout, expand $f$ in products of subsets of bits. The span of the stored feature functions contains $f$ and is closed under every reset. Resetting bit $i$ removes the products containing it. Subtracting this reset keeps just those products. Applying the appropriate choice to every bit isolates any individual term.

The coefficient of a product of $k$ distinct bits is

$$
n\int_0^1 t^{2n-1}(t-1)^k\,dt
=\frac{(-1)^k}{2\binom{2n+k}{k}}.
$$

Indeed, expand $n\int_0^1 t^{2n-1}\prod_i(1+(t-1)x_i)\,dt$. Every coefficient is nonzero. All $2^n$ products are independent and storing them realizes every write. This proves the claim.
</details>

**Exactness matters.** For $n^{-1/2}\le\epsilon\le 1/24$, allowing absolute answer error $\epsilon$ while keeping every update exact changes the minimum linear width to order $n/\epsilon^2$. The proof uses sampled products for the upper bound and two populations that agree on every interaction available to a small code for the lower bound. The interval starts to be nonempty at $n=576$.

For a smaller illustration, we checked a fixed sample of 182 features on all 16,384 fourteen-bit inputs. The largest error was $17/1280$. The same bound holds after any sequence of writes because the features remain exact. [The derivation and code](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Writes.md) include the exact first cost of removing a feature. This measures a prescribed representation class, with no implication that a trained transformer uses these coordinates.

The same division matters when joining attention segments. Two groups of zero values have identical normalized outputs. Give them total weights one and four. Appending a position of weight two and value one changes their outputs to $2/3$ and $1/3$. A neighbor needs the weight as well as the current answer. The [attention composition note](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Attention.md) gives the sharp error bound when both quantities change.

#### How much does multiplication save?

Imagine twelve editable switches. The lamp should be on when an even number are up. A single flip reverses the answer, whatever the other eleven switches do. Use $+1$ for on and $-1$ for off.

Require the same linear write rules as before. With a linear answer we need $4{,}096$ real coordinates. Allow one layer of binary products at readout. Split the switches into two groups of six. Store the products of every subset within each group. The empty product is one in both groups, so the cost is $64+64-1=127$. Each group can now give its own sign by expanding $\prod_{i\text{ in group}}(1-2x_i)$. Multiply the two signs to drive the lamp.

Why should this particular split be best?

> **Theorem 15.7 · Multiplication and memory.** Allow both writes at every bit, implemented exactly by fixed linear maps. If the multilinear expansion of the requested function has a nonzero term involving all $n$ bits, a polynomial answer of degree at most $d\ge1$ requires exactly
>
> $$
> 1+(d-r)(2^q-1)+r(2^{q+1}-1),\qquad n=dq+r,\quad 0\le r<d
> $$
>
> stored coordinates at minimum. Every minimum code is, up to a change of basis, the collection of subset products inside $d$ groups as equal in size as possible. For signed parity the same minimum holds at every uniform error strictly below one.

<details>
<summary><strong>Why overlapping groups cannot save space</strong></summary>

Zero resets isolate each stored monomial, as in Theorem 15.6. Writing ones forces all of its subsets to be available too. Products of monomials on bits take unions of their index sets. To get the full term some $d$ available sets must cover all bits. Assign each bit to just one covering set. Its group and every subset of that group are available. The groups share only the empty subset.

A group of size $a$ costs $2^a-1$ beyond the constant. Moving a bit from a group of size $a$ to one of size $b\le a-2$ saves $2^{a-1}-2^b>0$. Thus the minimum requires balanced groups and no extra terms. Conversely, splitting any monomial across the groups realizes it with at most $d$ factors. Finally every function within error less than one of parity has positive correlation with parity. Every term missing even one bit has zero correlation.
</details>

Each layer of binary products can double the degree. For twelve bits the sequence of minimum widths is $4096,127,29,17,13$ at depths zero through four. This counts stored coordinates. Evaluating an arbitrary polynomial on them can still take a great deal of work.

If a particular switch changes much more often than the others, isolating it can be worth the extra storage. The [full argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Depth.md) gives a way to choose the groups from write frequencies. It also asks what changes if we only need correct answers for the next few edits.

### How fragile is one layer?

[Flip a bit in the attention lab](https://localsymmetry.github.io/hidden-information-book/labs/head-gain.html). Begin with eight switches. All three circuits agree perfectly. Now let each head make an error of at most one ten-thousandth. Two of the circuits can give the wrong sign.

In the first two circuits each head takes a weighted average. Its query is fixed. Each visible slot reads at most one bit and has value between $-1$ and $1$. Flipping that bit multiplies the slot's positive weight before normalization by at most $\kappa$ in either direction. The list of slots is fixed. The answer is a constant plus a linear combination of head outputs.

If the output weights are $w_j$, errors of size $\delta$ at the head outputs can add up to exactly $\delta\sum_j|w_j|$. Call the sum of absolute weights the **gain**. We are testing the worst error signs and treating the final mixing as exact.

> **Theorem 15.8 · The price of an exact answer.** For $n\ge2$ and a finite $\kappa>1$, the smallest possible gain for exact signed parity in this model is
>
> $$
> G_*=2^{n-1}\prod_{j=1}^{n-1}\left(1+\frac{n}{j(\kappa-1)}\right).
> $$
>
> If each head can choose which bit value to favor at each position, this gain takes at least $2^{n-1}$ heads and that many suffice. With no constraint on gain, $n$ heads suffice and are necessary.

<details>
<summary><strong>How the best single head determines the best layer</strong></summary>

Let $\chi=(-1)^{\sum_i x_i}$. The largest possible $|\mathbb E[h\chi]|$ for one head under uniform bits is $1/G_*$. To see the key step, orient each bit toward the larger pooled weight, normalize the lower weights $a_i$ to sum to one, and write the reciprocal denominator as an integral of exponentials. The alternating sum factors across the bits. Its magnitude is largest for opposite endpoint values and the full allowed weight change. The resulting bound is

$$
2^{1-n}\int_0^\infty e^{-u}\sum_i a_i \prod_{j\ne i}g(a_j)\,du,\qquad g(a)=1-e^{-(\kappa-1)ua}.
$$

Averaging any two masses $a,b$ increases both $g(a)g(b)$ and $a g(b)+b g(a)$, by monotonicity and concavity. At equal masses the integral is $1/G_*$ by substitution. Equality gives, up to sign and bit flips, the head with weights $1,\kappa$ and values $+1,-1$.

The whole answer must have correlation one. At minimum gain every head must therefore maximize this correlation in the required direction. Each maximizing head is a translated copy of the same function on the cube, after transferring its sign to the output weight. Every nonconstant Walsh coefficient of that function is nonzero. To cancel all the intermediate interactions, the combined weights on translations $t$ must be of the form $2^{-n}(C+G_*\chi(t))$. At most half can vanish. Choosing $C=G_*$ uses only even flips. The output constant removes the mean.

For the independent head count, clearing the positive denominators gives a polynomial whose degree is at most the number of heads. It has the sign of parity, so its degree is at least $n$. Conversely, $n$ distinct reciprocal functions of the count together with a constant interpolate all $n+1$ answers. The [complete proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/AttentionGain.md) includes the equality conditions and the case of inexact answers.
</details>

At eight bits and $\kappa=3$ the best gain is $42{,}240$. The resulting error can be $4.224$. Now require every position in a head to use the same two weights and values, one slot per bit. The optimum rises to about $2{,}879{,}082$, and eight heads attain it. We can even calculate which eight settings to use. They occur at the alternating peaks and troughs of a rational Chebyshev function.

The difference grows exponentially with the number of bits. At any fixed ratio cap above one, the $n$th root of the ratio of these two optimal gains tends to a number strictly above two. The [design formula and proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Tied.md) give both growth rates. These are optima over all head counts. At a common head budget the comparison is still open here.

#### Can another layer protect the answer?

Have two children send their signs to a parent. If the signs agree, it should send $+1$. If they disagree, it should send $-1$. Give each parent time to pull its answer close to a sign before it goes any further. An error that stays within the same small interval at every parent stays there all the way to the root.

For example, two fixed-query heads can combine the incoming values $u,v$ into

$$
y=1-2d\,\frac{\tanh(d/2)}{\tanh(1/2)},\qquad d=(u-v)/2.
$$

This gives the right sign exactly at the four corners. Another head can apply $y\mapsto\tanh(y/2)/\tanh(1/2)$. That map fixes both signs and contracts errors near them. Sixteen repetitions restore a radius of $0.01$ even with the same $0.0001$ error budget after every head. The weight ratio stays below three.

At eight bits this construction uses 126 head evaluations over 51 sequential stages. The flat design at minimum gain uses 128 heads in one stage. The tree pays for routing and extra time. It also gives us a precise way to update an answer. Keep the children, edit one leaf, and recompute only its path to the root.

The [composition proofs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Gates.md) give versions with multiplication, gated activations and RMS normalization. They also show when a change at one token can be hidden by noise throughout an entire attention graph. A trained decoder may use other routes, scales or operations. Finding which route carries a particular edit remains an experimental question.

#### Why do shortcuts help?

Think of a single fact needed twice. A sentence gives the name of a city. A much later sentence asks for its country. In between, the model processes several unrelated details. Two things must go right. The city must remain distinguishable from other cities. The later question must also be able to find it.

A **residual connection** gives a direct way to carry a state across depth. **Attention** gives a way to fetch information across positions, with the source selected by content. A transformer uses both. Neither alone guarantees reliable composition.

For a plain chain $h_{j+1}=F_j(h_j)$, small changes pass through a product of derivatives. If each stage retains a factor $.95$ along the moving direction we care about, after a hundred stages less than six tenths of one percent remains. Orthogonal maps, on the other hand, preserve lengths perfectly at any depth.

A residual block writes $h_{j+1}=h_j+f_j(h_j)$. With a clean shortcut, setting the correction to zero reproduces the earlier computation. The derivative is $I+D f_j$. Both the signal going forward and the gradient going backward have an identity path. The learned branch can still cancel it. This is one reason to control the size of the updates and where normalization is applied.

There is a deeper problem. In the original [ResNet experiments](https://arxiv.org/pdf/1512.03385), the authors saw healthy gradient norms in the deeper plain network, yet it had higher training error than the shallower one. A large gradient may point in an unhelpful direction.

#### Which question is each layer answering?

Carry a small change $v_j$ forward through one derivative $A$. Pull the final question back through the same operation. If $q_{j+1}$ is the gradient of the answer at the next state,

$$
v_{j+1}=Av_j,\qquad q_j=A^\top q_{j+1},\qquad
q_j^\top v_j=q_{j+1}^\top v_{j+1}.
$$

The last number is the effect of our change on the answer. If we want an effect of one and the change shrinks to length $.001$, the reader must grow to length at least $1{,}000$. Even when the change stays large, the reader can grow by pointing across it. That extra component reads disturbances that were never part of the intended change.

> **Theorem 15.9 · Reading one distinction through a stack.** In a linear stack, let $v_j$ be the nonzero state at stage $j$ produced by a unit task input, with suffix map $Q_j$ from there to the final state. Add errors after the stages with $\sum_j\|e_j\|^2\le1$. Over arbitrary real task inputs, the smallest worst-case squared error in recovering that input is
>
> $$
> \sum_j\frac{1}{\|v_j\|^2}
> +\min_{w^\top v_L=1}\sum_j
> \left\|Q_j^\top w-\frac{v_j}{\|v_j\|^2}\right\|^2 .
> $$
>
> The first cost is forced by the strength of the signal at each stage. The second is the price of using a single final reader.

<details>
<summary><strong>Why the extra cost is a sum of squares</strong></summary>

Take any final linear reader $w$ with $w^\top v_L=1$. At each cut $Q_j^\top w$ pairs to one with $v_j$. Its component parallel to $v_j$ is exactly $v_j/\|v_j\|^2$. The remaining component is perpendicular. The squared worst error is $\sum_j\|Q_j^\top w\|^2$ by Cauchy–Schwarz, attained by aligning the collection of errors with the pulled-back readers. Pythagoras gives the displayed expression.

Why can a nonlinear decoder do no better? Put $C=\sum_jQ_jQ_j^\top$. It is positive definite since $Q_L=I$. The minimum over readers is $1/(v_L^\top C^{-1}v_L)$, attained by a multiple of $C^{-1}v_L$. To move a clean final state $a v_L$ to zero, take $e_j=-a Q_j^\top C^{-1}v_L$. Their total squared norm is $a^2v_L^\top C^{-1}v_L$. At the largest allowed $a$, both $a$ and $-a$ can give exactly the same observation. No decoder can guarantee a smaller error on both.
</details>

The extra cost is zero precisely when each map between measured layers sends directions perpendicular to today's signal into directions perpendicular to tomorrow's. The [matrix version](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) treats several facts at once. For a nonlinear model the formula applies to a linearization at one example. A finite change of fact needs its own test.

#### Same blocks, different order

[Move one disturbance through two networks](https://localsymmetry.github.io/hidden-information-book/labs/composition.html). Each block adds or subtracts half of the second coordinate from the first. Both networks have 32 additions and 32 subtractions. They return every input unchanged. On the two inputs $(1,0)$ and $(-1,0)$, the hidden states also agree at every depth across networks.

The first network frequently reverses direction. The second makes long runs. An error arriving in the middle of a run misses the earlier steps that would have canceled its effect.

> **Theorem 15.10 · When two answers can collide.** Let block $j$ send $(x,z)$ to $(x+d_jz,z)$, with $\sum_jd_j=0$ and $s_j=\sum_{i\le j}d_i$. Now bound every coordinate error separately by $\delta$ after every block. Starting from $(1,0)$ and $(-1,0)$, the first error budget at which two runs can end at the same point is
>
> $$
> \delta_*=\frac{1}{L+\sum_{j=1}^L|s_j-t|},
> \qquad t\text{ any median of the }s_j .
> $$

<details>
<summary><strong>How to force a collision and prove it is the first</strong></summary>

The remaining coefficients after block $j$ sum to $-s_j$. Read $x+t z$ at the end. An error at block $j$ therefore enters with coefficients $(1,t-s_j)$. The maximum possible change is $\delta$ times the denominator above. A median minimizes that denominator. Below the threshold the original sign survives.

For the positive input, subtract $\delta_*$ in the first coordinate after each block. In the second coordinate subtract $\delta_*$ at the lower half of the sorted heights and add it at the upper half, splitting ties as needed. The second-coordinate errors sum to zero. Their effects on the reader all push toward zero. The final state is exactly the origin. Opposite errors take the negative input to the same point.
</details>

With the lab's default orderings, the thresholds are $1/80$ and $1/320$. The same ordering changes the condition number on the positive spectrum of the training loss Hessian from $1.125$ to $22.375$ when every matrix entry is trainable and the model fits a specified squared-error task exactly. The [derivation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) gives the hypotheses and explains why this local calculation cannot predict an entire training run.

#### What does attention contribute?

One head returns $u=\sum_i p_i v_i$, with $p$ the softmax of scores $s$. Its derivative separates into two parts,

$$
du=\sum_i p_i\,dv_i+\sum_i p_i(v_i-u)\,ds_i .
$$

The first part moves the contents of a source. The second changes which source is chosen. A question can reach a distant token in one step. If the weight on that token is tiny, that direct path may still carry very little.

Averaging alone can destroy the distinction we want. If two tokens each keep $90\%$ of their own scalar and take $10\%$ of the other, their difference is multiplied by $.8$ at every step. One useful design is to preserve the source and write the retrieved value into a separate workspace. Further depth earns its keep when a later operation reads that new value, perhaps to choose the next source.

There is also a reason to shrink some changes deliberately. The map $(3x-x^3)/2$ fixes both signs and has derivative zero at each. It suppresses small errors near either answer. That helps after a decision and can make learning through the decision difficult. The central question is **which differences should survive, which should be corrected, and where the next reader will look**.

### What should a network keep?

You have four bits. Check whether the first two agree and whether the last two agree. Return 2 if both tests pass and 0 otherwise. Each bit is an independent fair coin, so the mean squared answer is one.

If a branch has both bits of a pair, it can report a single verdict. If it has only the first bit, it has to tell us which bit it saw. Knowing that the branch has seen a bit is useless. The missing partner determines what the answer should be.

This gives us a way to go from the task to the network and back. Write a table with the settings of one branch on the rows and all possible completions on the columns. Two settings may be identified precisely when their rows agree. In a tree of bilinear merges, the span of the columns gives the functions of those settings that the message has to carry. A rank-one table needs one coordinate. The two possible unmatched bits give independent rows and need two.

Now let every message have expected squared length at most one on clean inputs. Add independent centered noise of variance $z$ per coordinate after every message, including the leaves. The root reports its answer without an extra disturbance. Choose the best possible weights for each tree, requiring the exact clean answer. [Change the noise and watch the best tree change](https://localsymmetry.github.io/hidden-information-book/labs/selectivity.html).

> **Theorem 15.11 · When to finish a pair.** Among all bilinear binary trees on these four inputs, finish both pairs separately when $0<z<(\sqrt{17}-1)/8$. Above this threshold, finish one pair and read the other two bits one at a time. Both arrangements are optimal at the threshold. Their difference in mean squared error, chain minus balanced, is $z(1-z-4z^2)$.

<details>
<summary><strong>How to compare every tree</strong></summary>

For this task a cut splitting $b$ pairs has rank $r=2^b$ and equal nonzero singular values after probability weighting. Each complete pair contributes a rank-one factor. Each split pair contributes a scaled identity. The [proof for general trees](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) shows that the optimal allocation on such a cut divides the unit power evenly among its $r$ required directions. In coordinates where the clean second moment is the identity, a disturbance then contributes $rz$ times the identity. The two children are independent. Their second moments multiply at a normalized merge, which has orthonormal rows.

So each leaf starts at $q=1+2z$. Multiply the child numbers at a merge and add $rz$, except at the root where we just multiply. Subtract the clean second moment, one, to get the squared error. Joining a matched pair gives $A=q^2+z$. Joining unrelated bits gives $q^2+4z$ and increases the cost. A triple always splits one pair. There are just two shapes, giving best errors $A^2-1$ and $(Aq+2z)q-1$. Subtraction gives the claim.
</details>

The deeper tree has to keep an unfinished comparison alive. What does it gain? Errors from two parallel branches can multiply at their meeting point. A new error added above an earlier one never multiplies that earlier error directly. The best choice depends on the price of carrying the unfinished comparison and the price of multiplying errors.

With $m$ pairs the first change happens at a variance asymptotic to $\log(11/6)/(5m)$. Even a small disturbance per message can matter on a large task. A second example in the [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) needs only width two for exact computation. A different tree using width four beats every width-two tree under noise.

#### What can we learn from a network we already have?

Consider two messages $(u,a)$ and $(v,b)$, with $a=b=0$ on every clean input. The reader returns $uv+2ab$. If you change $a$ alone, nothing happens. The same goes for $b$. Change them together and you discover an interaction that none of the clean examples revealed.

> **Theorem 15.12 · The sibling test.** In a bilinear tree computing a nonzero finite task exactly, assume independent, full-support inputs and independent centered isotropic disturbances of positive variance at every nonroot message. For each message, project its clean coordinate functions onto the required task functions using the input probabilities. Call the span of the resulting message vectors its active space. The excess noise cost from reading outside those spaces vanishes exactly when every sibling pair passes one test. Replacing the two messages by arbitrary vectors must give zero output whenever either replacement is perpendicular to its active space, for every clean outside setting.

<details>
<summary><strong>Why testing neighbors can detect distant interactions</strong></summary>

Expand the output in the added errors. Each product involves branches with no ancestor relation. Different products are orthogonal in expectation because some centered disturbance occurs in only one of them. In each product the part of its coefficient tensor outside the product of the active spaces contributes a separate squared norm, weighted by the corresponding variances.

Vanishing of all those terms implies the sibling test. Conversely, passing each sibling test also places each single-message reader in its active space, by inserting the other sibling's clean value. These readers span the active space by the task rank at that cut. Thus pulling any active reader back through a merge puts it in the tensor product of the two child spaces. Begin with the entire output space and repeat down the tree. Every product coefficient has the required support. The [full derivation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) gives a second-moment calculation that avoids listing the products.
</details>

An audit can separate three costs. Did the message leave power unused or spend it on an irrelevant function? Did it distribute the remaining power poorly among the necessary functions? Did a later merge read noise from an extra direction? In this model a minimum-width network can remove all three costs at once. Weight sharing, extra paths and nonlinear decisions can change the answer.

#### Which heads can share keys?

Attention gives us a different, very concrete pairing. A query decides between two visible keys using their score difference. That difference equals the log ratio of the two attention probabilities, with any fixed bias accounted for. What would it cost to have two heads use the same keys?

Make a table $M_h$ for each head. Each row is a possible query and each column compares two keys in the same order across heads. Enter the dot product of the query with the key difference, before the usual division by $\sqrt d$. Weight rows and columns by the square roots of their probabilities. Use the same column probabilities in every head. The matrix $M_h^\top M_h$ records how the different comparisons vary together across queries.

> **Theorem 15.13 · Sharing keys without an extra noise cost.** Fix width $d$, positive head weights and the product grid just described, with common contrast probabilities. Allow arbitrary query and key tables that preserve the clean scores of these comparisons. Give the query and key difference independent centered isotropic noise with fixed positive variances, common across heads. A group can share keys exactly if its vertically stacked score table has rank at most $d$. Among feasible groups, the optimal average squared error in log attention odds equals the separate optimum exactly when all $M_h^\top M_h$ agree.

<details>
<summary><strong>What is forced on the key side</strong></summary>

With positive head weights summing to one, stack the tables after multiplying each by the square root of its head weight. Call this matrix $M$. Sharing means $M=QK^\top$ with $d$ columns per factor. The rank condition follows from factorization. For query and key-difference variances $z_q,z_k$, the error is

$$
z_q z_k+\frac{z_k\|Q\|_F^2+z_q\|K\|_F^2}{d}.
$$

This follows by expanding the noisy dot product and averaging the three uncorrelated error terms. The balanced singular value factorization minimizes the numerator. Every minimizing key factor satisfies $KK^\top=\sqrt{z_k/z_q}(M^\top M)^{1/2}$, as shown by [completing squares](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md). A tie with separate heads requires a common factor optimal for each head, forcing equal right Gram matrices. Conversely when the Grams coincide the stack has that same Gram, so the balanced factorization gives a tie.
</details>

[Try three heads](https://localsymmetry.github.io/hidden-information-book/labs/selectivity.html#sharing). One reverses every strict preference of the first head. Those two can share for free under the stated measure. A third head merely swaps which comparison is strong. It has the same singular values as the first and costs more to pair with it.

This is a test for the choice of source. The value read from that source still needs a separate test. The calculation allows arbitrary vectors at the dot product. A fixed position rule or projection layer can restrict which vectors a model can produce. A real quantizer can also change its noise when we change the size of the signal. The [code and proofs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) include the approximate solution when a clean score table cannot fit.

### Can a task force a residual stream?

Give a machine three numbers, say $(3,5,2)$. A command asks it to double one number and leave the others alone. The machine has two paths. One does the same calculation for every command. The other gets to send **one real number** through a continuous encoder that can inspect all three inputs. A decoder turns that number into a correction, which the machine adds to the shared result.

Ask it to double the first number. One solution copies $(3,5,2)$ and adds $(3,0,0)$. Another starts at $(6,10,2)$ and subtracts $(0,5,0)$. The first machine reads the requested number. The second reads its neighbor. Both can handle either of the first two commands on every input.

[Try the third command](https://localsymmetry.github.io/hidden-information-book/labs/overlap.html). For the second machine to produce $(3,5,4)$ it needs the correction $(-3,-5,2)$. As the input varies, those three numbers vary independently. One continuous number cannot carry them all.

Could a more ingenious shared calculation survive all three commands?

> **Theorem 15.14 · Three commands force the shared computation.** Let $x$ consist of at least three independently variable blocks of $r$ real numbers each. Command $i$ must double block $i$ and leave all others unchanged. Suppose the answer always has the form
>
> $$
> H(x)+D_i(E_i(x)),\qquad E_i(x)\in\mathbb R^r,
> $$
>
> with $H(0)=0$ and continuous $E_i$. Then $H(x)=x$. Each $E_i$ is an invertible recoding of the requested block alone, with the inverse defined on the code's image. The statement holds on the full real space or a product of open balls about zero.

<details>
<summary><strong>Why the third command removes every alternative</strong></summary>

Subtract the answers for commands $i$ and $j$. The shared result cancels. The two codes together tell us both $x_i$ and $x_j$. They have exactly enough coordinates to carry those two blocks.

To justify the word “exactly,” fix the other blocks. The map from the two requested blocks to their pair of codes is a continuous injection in dimension $2r$. By invariance of domain its image is open. Vary the remaining blocks a little. The resulting code pair is still in the original slice's image. Since the two requested blocks are determined by that code pair, its preimage on the original slice must be the original point. Thus the code pair is unchanged. Connectedness extends this conclusion to every setting of the other blocks.

Now pair $i$ first with $j$ and then with a third index $k$. The code $E_i$ depends only on $(x_i,x_j)$ and only on $(x_i,x_k)$. It must depend on $x_i$ alone. The difference $H(x)-x$ can therefore be calculated from any one block alone. The blocks vary independently, so the difference is constant. The anchor makes it zero. The correction recovers the requested block, proving the last assertion.
</details>

This is a place where architecture and interpretation meet. The task tells us how to build a shared path and a small reader. The same proof tells us what we will find inside **every** exact implementation with these resources. An identity function could still be implemented by several operations. Without the anchor, a constant can move between the branches. On a finite input list a lookup table can defeat the dimension argument.

If the small reader is a weighted average of the original blocks, with nonnegative weights summing to one and the same allowed range in every block, try an input where all blocks equal $z$. The reader has to return $z$. Since it depends only on the requested block, it must return that block on every input. When that block lies outside the convex hull of all the others, the entire weight has to land on it. We can identify the retrieved value more often than we can identify the weights.

[The general three-task test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) uses ranks of observable differences to decide whether an arbitrary common function is unique for three feasible linear tasks. It also gives a stability estimate for imperfect doubling.

##### What changes if each block is one bit?

Run all eight binary inputs through the same three commands. Give each branch two possible messages. Subtract the answers to commands 1 and 2. The common calculation cancels, leaving $(x_1,-x_2,0)$. The two messages must identify all four possibilities for $(x_1,x_2)$. There are only four message pairs, so changing $x_3$ cannot change either message.

Repeat with commands 1 and 3. The first message is now independent of $x_2$ as well. It can only rename $x_1$. The same holds for the other two messages. The shared calculation must copy the input, up to a constant offset that disappears if we require $H(0)=0$.

<details>
<summary><strong>Finite alphabets and a bound when some answers are wrong</strong></summary>


Let $X=(X_1,X_2,X_3)$ be independent uniform draws from finite sets of vectors of sizes $q_1,q_2,q_3$. Distinct values in each block have distance at least $d>0$. Write $P_i x$ for the vector retaining only block $i$. Suppose the output for command $i$ is

$$Y_i(x)=H(x)+D_i(E_i(x)),$$

where $H$ is shared, $E_i$ sees all three blocks, and $E_i$ can send at most $q_i$ different symbols. There are no continuity or linearity assumptions. On a common set $G$ of probability at least $1-\delta$ assume all three Euclidean errors satisfy

$$\|Y_i(x)-x-P_i x\| \le \varepsilon < d/4.$$

Then, padding unused symbol sets if needed, there exist bijections $\pi_i$ and one constant vector $b$ such that

$$\Pr(G\ \text{and}\ E_i(X)\ne\pi_i(X_i))\le\delta,$$

$$\Pr(\|H(X)-X-b\|>3\varepsilon)\le \min(1,5\delta,3\delta+9\delta^2).$$

For zero error on the whole product, each code is exactly a renaming of its addressed block and $H(x)=x+b$. With errors, $\delta$ is the probability of missing at least one command on a common example. Three separately reported accuracies give a union bound on that probability. The theorem is deterministic on the specified distribution. Fitting a finite sample alone gives no guarantee on unseen inputs.

**Two messages identify two input blocks on the good set.** If two good inputs have the same symbols for commands $i,j$, their differences $Y_i-Y_j$ coincide since the shared function cancels. Their targets $P_i x-P_j x$ are therefore within $4\varepsilon$ of each other. If either block differs, the distance is at least $d$. Thus the two blocks agree.

**One symbol occupies little space.** Fix $i$ and its symbol $e$. For each possible $a$ in block $i$, let $u_a$ be the fraction of values in block $j$ that occur together with $X_i=a$, $E_i=e$ on some good input. Define $v_a$ using the other block $k$. As $a$ varies, all these possible pairs $(a,X_j)$ together number at most $q_j$, since each needs a different partner symbol. Hence $\sum_a u_a\le1$, and similarly $\sum_a v_a\le1$. Independence conditional on $X_i=a$ gives

$$W_{ae}=\Pr(G,E_i=e\mid X_i=a)\le u_a v_a,\qquad
\sum_a\sqrt{W_{ae}}\le1.$$

The last inequality is Cauchy–Schwarz. This is the point where three commands matter.

**Decode by a permutation.** Every row and column sum of $W$ is at most one. For a fixed column write $w_a=W_{ae}$ and $s=\sum_a w_a$. Squaring the square-root inequality yields $1-s\ge2\sum_{a<b}\sqrt{w_a w_b}$. Squaring once more gives $(1-s)^2\ge2\sum_{a<b} w_a w_b$. Thus $\sum_a w_a^2\ge 2s-1$. Complete $W$ to a doubly stochastic matrix $B\ge W$ by filling row and column deficits with their outer product divided by the total deficit when it is nonzero. By the Birkhoff–von Neumann theorem, a permutation achieves inner product with $W$ at least $\langle B,W\rangle$. Let $\delta_0=1-\Pr(G)$. Its good agreement mass is at least

$$\frac{\langle B,W\rangle}{q_i}\ge \frac{\|W\|_F^2}{q_i}\ge 2\Pr(G)-1.$$

The mass of good inputs missed is at most $\delta_0\le\delta$.

**The shared map.** Set $b_i(X_i)=P_iX-D_i(\pi_i(X_i))$. Except on at most $2\delta$ of inputs, $H(X)-X$ is within $\varepsilon$ of $b_i$. For any two indices, both conclusions hold together except on at most $3\delta$, since the bad set is common. Hence $b_1$ and $b_2$ are within $2\varepsilon$ with probability at least $1-3\delta$. Freeze a value of $b_2$ for which the probability over $X_1$ is at least that large. A union bound gives $5\delta$ at radius $3\varepsilon$.

Alternatively freeze a value $b$ of $b_2$ so that the probabilities $p_i=\Pr(\|b_i-b\|>2\varepsilon)$ for $i=1,3$ sum to at most $6\delta$, by averaging. Except on a set of mass at most $3\delta$, both codes are correct on $G$. There a miss requires both independent deviations from $b$. Their joint probability is $p_1p_3\le9\delta^2$. This proves the second bound. The two choices of center may differ. Use the one giving the smaller bound.

</details>

##### What one extra symbol buys

With only commands 1 and 2, take $H(x)=x+P_1x+P_2x$. A branch reads the other block and subtracts it. On the binary cube, command 3 would then require eight different correction values.

With three binary commands and just **one extra symbol per branch**, take $H(x)=x$ except at zero where $H(0)=(1,1,1)$. Each branch sends its addressed bit on nonzero inputs and symbol 2 at zero. The decoder sends the usual addressed correction for ordinary symbols and $(-1,-1,-1)$ on symbol 2. All answers are exact. The deviation of the shared map from the identity is nonconstant. A branch with two bits of physical storage can implement this example.

A vector of 128 floating-point numbers need not satisfy this restriction. Applying the conclusion to a neural cache would require a separate bound on distinguishable messages. The companion binary-cube check enumerates the necessary two-message condition on all 255 nonempty subsets. Passing that condition alone does not construct decoders.

[Check the eight inputs and the message counts](https://localsymmetry.github.io/hidden-information-book/records.html#three-finite-commands).

#### What if we never specified two paths?

Give the same block a register $x$ and a command $a$ at each step. The command supplies an increment $v(a)$. We only inspect the raw register after a fixed number of steps. Could the block be doing something else in the middle?

> **Theorem 15.15 · Overlapping sequences force an update.** Suppose the same block $T_a$ acts on a real register with no other persistent state. Any desired increment can be supplied along a family of commands for which the next state varies continuously with the increment. For every initial register and every word of a fixed length $L\ge2$, the final register must be within $\varepsilon$ of the initial register plus the sum of the increments. Then every individual step satisfies
>
> $$
> \|T_a(x)-x-v(a)\|\le
> \begin{cases}
> 3\varepsilon/2 & L=2,\\
> \varepsilon & L\ge3.
> \end{cases}
> $$
>
> Both constants are sharp.

<details>
<summary><strong>Compare two windows sharing all their middle steps</strong></summary>

Call the difference between the actual step and its intended update its error. We can arrange for any two chosen transitions to be the first and last steps of a word of length $L+1$. Fix the first transition. Set all middle increments to zero except the last middle increment. The first $L$ steps give a continuous map of that free increment within a bounded distance of a translation. Such a map reaches every state by Brouwer's fixed point theorem. Aim it at the start of the chosen last transition.

Subtract the error sums on the two overlapping windows of length $L$. The middle errors cancel. Any two step errors are therefore within $2\varepsilon$ of each other. Comparing one step with the average along a word starting there gives the bound $(2-1/L)\varepsilon$. This settles $L=2$ and shows that varying one increment can reach any next state by the same fixed point argument.

For $L\ge3$ let $h$ be the error on a chosen step from $x$ to $y$, $c$ on a return to $x$ and $t$ on a loop at $x$. The three sums $A=h+(L-1)t$, $B=2h+c+(L-3)t$ and $C=c+(L-1)t$ each come from a legal word of length $L$. Use $Lh=A+(L-1)(B-C)/2$ and the triangle inequality. The [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) constructs examples attaining the bounds.
</details>

At zero error the update must add the requested increment. The task can specify that increment by giving the address of a packet and asking the machine to add or subtract its contents. The theorem uses every starting state and arbitrary real increments. Neither a single prompt nor successful training at one sequence length establishes those hypotheses.

#### What crosses overlapping paths?

Suppose a reader gets two averages of packets $u$ and $v$. The first is $3u/4+v/4$. The second is $u/4+3v/4$. Multiply the first reading by $1.5$ and subtract half the second. The unwanted packet cancels.

Now add disturbances of size at most $0.05$ to the two reads. If each can change separately, the worst error in that calculation is $0.10$. If both inherit the very same disturbance, the two coefficients combine to one and the error is $0.05$.

The rule for a linear graph is to **give each original packet or disturbance one column**. At a merge add the incoming coefficient rows with their local weights. A copied value keeps its column on every path. Only after the paths have met do we measure its effect. This also gives a small optimization problem to find the best reader, including a pair of indistinguishable inputs proving the result.

For nonlinear merges we can instead ask which possible future answers the entire live state must determine. Advancing a step restricts the list to futures beginning with that step. This one rule explains why the timing of a question matters. To return $x+v_j$ or $x-v_j$ after the sign arrives, the state must support both answers. Their half-sum gives the old register $x$, and their half-difference gives $v_j$. For independently variable $d$-dimensional packets, continuous encoding needs $2d$ coordinates at that cut if the address is known. If any of $n$ addresses could still be requested, it needs $(n+1)d$. Count every bypass and cache that can still supply the answer.

The [composition note](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Channels.md) gives the full rule for finite controls, a test for a prescribed graph and a path bound that does not deteriorate with depth. The rule distinguishes a value traveling along several paths from several independently chosen values.

#### Can two heads do what one cannot?

[Change the number of packets, the allowed weight ratio and the noise](https://localsymmetry.github.io/hidden-information-book/labs/overlap.html#pool). Keep the old register intact. A reader must deliver a requested packet using only weighted averages of the original vectors. Each packet is free to range throughout the closed unit ball. Within each head the largest weight is at most $R$ times the smallest. Each reading can be disturbed separately by a vector of length at most $\eta$.

> **Theorem 15.16 · The price of reading an address.** Allow arbitrary continuous softmax weights within that ratio budget, even weights depending on packet contents. Let $n\ge2$, $R>1$, $A=R/(R+n-1)$ and $B=1/(1+(n-1)R)$. The smallest worst-case error over all such readings and decoders is
>
> $$
> \begin{aligned}
> \text{one head}\quad &\min\{1,(1-A+\eta)/A\},\\
> \text{two or more}\quad &\min\{1,\eta(2-A-B)/(A-B)\}.
> \end{aligned}
> $$
>
> The decoder can know the address but receives no extra information about the packets.

<details>
<summary><strong>Why extra heads cannot beat this bound</strong></summary>

With one head put weight $A$ on the target and divide the result by $A$. With two heads give the target weights $A$ and $B$, sharing the remaining weight equally among the distractors in each. If the readings are $Y_A,Y_B$, the estimate $((1-B)Y_A-(1-A)Y_B)/(A-B)$ cancels the distractors. These constructions give the stated bounds. Guessing zero costs at most one.

For a matching lower bound call the claimed error $t$. Put the requested packet at $tu$ for an arbitrary unit direction $u$. With one head sweep all distractors together from $-u$ to zero. The coefficient along $u$ starts at most $At-(1-A)\le\eta$ and ends nonnegative, so somewhere a disturbance can bring the reading to zero.

With two or more heads put every distractor at $-tu(A+B)/(2-A-B)$. These vectors fit in the ball since $A+B\le1$. Every possible head has target weight between $B$ and $A$. Thus every reading has length at most $t(A-B)/(2-A-B)\le\eta$. All can be erased. Opposite unit directions now give identical observations and opposite targets of length $t$.
</details>

With no noise and a finite ratio greater than one, two heads can recover the exact packet even though neither head puts all its weight on the target. They can do it by subtraction. With noise the price of that subtraction matters. The [proofs and tests](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) cover different budgets per head and specify when optimal heads must take opposite extremes. Actual Transformers also learn value projections and share parameters across positions. Those additional constraints need their own tests.

#### Can we find the shared path without drawing it first?

Give the machine an old value $x$ and three numbers $a,b,c$. Let it fill four cells with any continuous functions of those four numbers. Ask for B. The machine can open two cells. It can choose the second after seeing the first. **Only then** do we tell it whether we want $x+b$ or $x-b$. The other cells are now out of reach.

If $x=10$ and $b=3$, the possible answers are 13 and 7. Their average is 10. Half their difference is 3. So before the sign arrives those two cells must already determine both values.

Draw a dot for each cell and an edge for each pair the machine reads. [Try a star, a chain and a triangle](https://localsymmetry.github.io/hidden-information-book/labs/cells.html). Where did we tell the machine which dot should be the old value?

> **Theorem 15.17 · Two reads force a star.** Let $x,v_1,\ldots,v_n$ be independently variable real vectors of dimension $d$, with $n\ge2$. A continuous encoder fills $n+1$ cells of $d$ coordinates each. Given $i$, a deterministic reader may inspect at most two cells before learning the sign. Its only data come from those reads. If it always returns $x\pm v_i$ exactly, the pairs are fixed across inputs. After renaming cells, request $i$ always reads cells $0$ and $i$. Cell $0$ depends only on $x$. Cell $i$ can depend only on $(x,v_i)$.

<details>
<summary><strong>How two reads leave only one possible graph</strong></summary>

The two possible answers recover $(x,v_i)$. Together the requests recover the entire input. By invariance of domain, storage is a homeomorphism onto an open region of the cell space.

Fix an input and one request. Vary all the unread cells slightly, keeping the read values fixed. The reader takes exactly the same steps. Inverting storage gives inputs with the same $(x,v_i)$. At most $(n-1)d$ coordinates can vary independently there. So the reader must open two distinct cells. The dimensions now match. Invariance of domain again says these variations cover a neighborhood within the set of inputs fixing $(x,v_i)$.

Thus the entire read transcript is locally constant on that set. The set is connected, so the transcript is constant there. Why must the *pair of indices* also stay fixed when $(x,v_i)$ changes? For each unread cell we just found a change of the other inputs that moves it. By continuity the same change still moves it at nearby inputs. A read cell could never move that way. Hence all unread cells remain unread nearby. Connectedness gives one pair throughout.

Now a cell shared by two requests can depend only on their common input $x$. No edge can have two shared ends, since then it could never supply its own $v_i$. Choose one private end per edge. These consume $n$ distinct cells. Every other end must be the one remaining cell.
</details>

The center need not literally display $x$. Even the encoding $(x,a+x,b+x,c+x)$ works. **We can make the task rule out this mixing.** Add a request for $a\pm b$ and one for $b\pm c$, each with the same timing. Every value now appears with at least two different partners. A cell used with two partners can depend only on that one value. The [general proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) shows why the same renaming of cells works across every request. This is one way to design tasks that make individual features identifiable.

The same argument leads to a practical test for more general linear requests. Count how many independent real numbers each request needs. Suppose the read budget equals that count for every request. If a continuous encoding with adaptive reads can solve them all exactly, a suitable **linear encoding with fixed read sets** can do it too, even with extra cells. The storage map may have to change. The [rank test and construction](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) use intersections of the spaces of requested measurements. The [technical proof for extra cells](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Adaptive.md) explains how to remove the assumption of smoothness.

#### When can a chain imitate a star?

Allow a small error. Put the following four numbers along a chain, with $|x|,|a|,|b|,|c|\le1$ and $0<\delta\le1/2$.

$$
a,\qquad x+\delta b,\qquad x-\delta b,\qquad c .
$$

Read consecutive pairs for A, B and C. At the ends, use the inner cell as an estimate of $x$. The error is at most $\delta$. In the middle, average the readings to obtain $x$ and divide their difference by $2\delta$ to recover $b$ exactly. If each reading can be disturbed separately by $\eta$, that last operation can turn $\eta$ into $\eta/\delta$.

> **Theorem 15.18 · The cost of avoiding the center.** Keep the continuous encoder, two reads and late sign of Theorem 15.17. Allow extra cells, fix one pair per address and ignore unused cells. For vectors in the closed unit ball, the graphs permitting arbitrarily small positive worst-case error are precisely the forests. Exact solutions require a disjoint union of stars. If an edge has two shared ends and the encoder and answer maps have Lipschitz constants $K$ and $L$ in the maximum over block norms, the uniform error satisfies
>
> $$
> \varepsilon\ \ge\ \frac{1}{1+KL}.
> $$

<details>
<summary><strong>Why a cycle fails and a chain must amplify</strong></summary>

Any $s$ requests together must approximate $x$ and their $s$ values, by the average and half-difference trick. A cycle gives only $s$ cells. Borsuk–Ulam on the boundary of the product of $s+1$ unit balls gives opposite inputs with identical readings. At least one block has norm one, ruling out error below one. Conversely, choose a root in each tree, store $x$ there and add a tiny multiple of the next packet as you move along each edge. The difference recovers that packet. The parent's accumulated error can be made arbitrarily small on a finite tree.

For the gain bound, change the middle packet between two opposite unit vectors with everything else zero. Each endpoint is used by another request. That other request has exactly enough space for its own two blocks. The [collision argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) bounds each endpoint's movement by $2K\varepsilon$. The answer to the middle request must move by at least $2-2\varepsilon$ and can move by at most $2LK\varepsilon$. Rearranging gives the bound.
</details>

The chain above has $K=1+\delta$ and $L=1/\delta$. It attains the leading constant as $\delta$ tends to zero. A useful experiment is to test accuracy again after a controlled perturbation of the stored values.

#### Can we force the update itself?

There is a different way to expose a hidden computation. Run a fixed sequence of commands and read the result. Run it again with **one more command**. In both runs the machine starts from the same input. Suppose we can do this for every initial value. We never observe the intermediate states inside either run.

> **Theorem 15.19 · One more command.** A machine encodes $x\in\mathbb R^d$ into a hidden state of exactly $d$ real coordinates. It uses the same update $F_a$ whenever command $a$ appears and the same final reader $D$. Encoding, updates and reading are continuous. Each command is supposed to add a known vector $v(a)$. Suppose the final error is at most $\varepsilon$ for one fixed prefix and for that prefix followed by any one command, uniformly over all $x$. Then for every hidden state $s$ and every command,
>
> $$
> \|D(F_a(s))-D(s)-v(a)\|\le 2\varepsilon.
> $$
>
> At zero error $D$ is a homeomorphism and $F_a(s)=D^{-1}(D(s)+v(a))$.

<details>
<summary><strong>Why one extra step reaches the whole state space</strong></summary>

Let $f(x)$ be the hidden state after the fixed prefix and $w$ its intended total increment. At zero error $(D-w)f$ is the identity. Hence the image of $f$ is open by invariance of domain and closed as the fixed set of $f\circ(D-w)$. It is the whole state space. The [bounded-error proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) shows that $f$ is still onto for any finite uniform error on the full space.

Choose $x$ with $f(x)=s$. The two final predictions are within $\varepsilon$ of $x+w$ and $x+w+v(a)$. Subtraction gives the bound. At zero error the first equation also supplies the inverse of $D$. To see sharpness, add a fixed bias of $2\varepsilon$ in one unit direction at each step and subtract $(2m+1)\varepsilon$ in that direction at the end, where $m$ is the prefix length.
</details>

Put the two experiments together. A command supplies fresh values, selects an address and eventually reveals a sign. Theorem 15.19 identifies an additive update in the reader's coordinates. If the machine prepares the step in the cells of Theorem 15.17 before seeing the address and has no other data path, the late sign also identifies which cells it must read. The only addition we specified was in the answers. The internal arithmetic, the encoding of each value and the physical implementation of the reads were left open.

These guarantees concern the stated continuous models. A cache accessible outside the counted cells, a reader that can inspect every key for free, or an experiment limited to a finite set of prompts changes the argument.

#### When This Works — and Where It Breaks
- **Strengths:** Exploits exact zero-FLOP coordinate freedom on `V–O` bridges and delivers optimal continuous latent truncation (used directly for KV-cache compression in Chapter 20!).
- **Limitations & Failure Boundaries:** (1) **Never assume a gauge is legal without checking every architectural seam** — nonlinearities, RMSNorm $\epsilon$, RoPE rotations, and tied input/output embeddings break arbitrary $\mathrm{GL}_d$ maps. (2) **Crucial warning (proved next in Chapter 16):** Continuous gauge optimality does **NOT** automatically carry over to fixed discrete vector-quantization codebooks!

#### Practitioner Checklist & Next Bridge
- **Verify exact pre-quantization logit identity** (max abs error, mean KL, top-1 agreement — not just perplexity!) whenever fusing a gauge into model weights, and never accidentally untie `lm_head`.
- *Next:* What happens when continuous weights actually meet a **discrete finite codebook**? Chapter 16 derives conditional least-squares quantization (`Q.2`) and proves why equivalent real-valued networks quantize completely differently (`Q.DISC-A`).

#### Sources and contributions for Chapter 15

**Finite commands.** The counting argument after Theorem 15.14 gives a finite-alphabet version and a bound on a common set of successful inputs. The capacity restriction and the assumption of a product distribution enter the counting argument.

**What we contribute.** The chapter translates balancing into a test for choosing coordinates at a transformer bridge. It pairs a placement rule for nested feature spaces with a minimum-energy construction for two readers, then shows how to lift the solution back to constrained raw features. The handwriting example reports when the tighter gain bound buys no additional certified decisions. Theorem 15.4 computes the minimum dimension of the error span for a fixed linear edit. The supporting notes derive the tree block test and integer width example. Theorems 15.5 and 15.6 give an exterior test on loops and a width separation for a normalized readout under repeated writes. Theorem 15.7 specializes set generation to write-invariant codes. Theorem 15.8 credits the head count to Rajaraman, Sundaram and Tesfaye. Our further calculations concern the extremal coefficient, gain, optimal settings and routed error budgets. Theorems 15.9 and 15.10 apply classical estimation and reachability to the compatibility of readers across layers and the order of residual updates. Theorems 15.11–15.13 concern optimal wiring, a local test for unwanted responses and the cost of sharing keys under explicitly stated noise models. The companion gives proofs and synthetic checks. Theorems 15.14–15.16 concern the necessity of a shared identity function, an additive update in a tied register and the minimax error of bounded attention mixtures. Their proofs use explicit resource assumptions. Theorems 15.17–15.19 derive the common cell, the accuracy cost of avoiding it and a repeated update from observation budgets. The formal checks cover future equivalence, distinguishing words, the combinatorial covering bound and the finite star count after the topological step. Priority for the specific formulations is unsettled.

##### Earlier and related work

- [Hong Wang and Kelly Wang (2026), Complete Characterization of Gauge Symmetries in Transformer Architectures](https://proceedings.mlr.press/v282/wang26a.html). The multi-head attention result identifies changes of basis in the value and output factors. The RoPE discussion restricts query and key changes to a centralizer. Check the sharing pattern of the actual block before applying either result.
- [C. T. Mullis and R. A. Roberts (1976), Synthesis of minimum roundoff noise fixed point digital filters](https://doi.org/10.1109/TCS.1976.1084254). The filter realization problem already optimizes sensitivity to roundoff under changes of state coordinates. This is a close antecedent to the continuous noise objective in 15.1.
- [B. C. Moore (1981), Principal component analysis in linear systems: Controllability, observability, and model reduction](https://doi.org/10.1109/TAC.1981.1102568). Balancing two Gramians by inverse changes of coordinates supplies the construction in 15.1. The chapter uses activation and sensitivity matrices for a static bridge.
- [Poorya Mianjy, Raman Arora and René Vidal (2018), On the Implicit Bias of Dropout](https://proceedings.mlr.press/v80/mianjy18b.html). Theorems 2.2 and 3.3 give orthogonal equalization and joint equalization for linear factors. Once the two Gramians coincide, their diagonals can be equalized in every dimension.
- [Carl Eckart and Gale Young (1936), The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367). The singular-value tail in Q.3b is the squared Frobenius error after truncation of the weighted linear map.
- [Philip Hall (1935), On Representatives of Subsets](https://doi.org/10.1112/jlms/s1-10.37.26). After adapting a basis to the nested intersections in 15.2, assigning basis vectors to available channels is Hall’s matching criterion for nested sets.
- [John Watrous (2018), The Theory of Quantum Information, Chapter 3](https://cs.uwaterloo.ca/~watrous/TQI/TQI.3.pdf). Section 3.1, Theorem 3.4 and the state discrimination dual give the binary Holevo–Helstrom value. Normalize A and B by their combined trace when positive. Rescaling the dual yields the minimum trace of a common upper bound in 15.3. Douglas’s factorization theorem, cited in the text, connects the matrix bounds to reader gains.
- [Forney and Vontobel](https://arxiv.org/abs/1102.0316) explain open boundaries of normal factor graphs. [Jacobs, Kissinger and Zanasi](https://arxiv.org/abs/1811.08338) describe interventions on causal diagrams. [Ye and Lim](https://arxiv.org/abs/1801.02662) establish the tree rank result.
- [Geiger et al.](https://proceedings.mlr.press/v236/geiger24a.html) develop distributed alignment. [Jeong, Kim and Oum](https://drops.dagstuhl.de/storage/00lipics/lipics-vol107-icalp2018/LIPIcs.ICALP.2018.80/LIPIcs.ICALP.2018.80.pdf) study decomposition using subspace connectivity. The criterion here permits oblique projection, counts the dimension of the entire error span and assumes a complete grid.
- [Riedel](https://arxiv.org/abs/1310.4473) proves uniqueness of maximal local orthogonality. [Huang et al.](https://arxiv.org/abs/2110.07915) study multilinear centers. [Singh and Vidal](https://arxiv.org/abs/1307.1522) study tensor network symmetries. The companion note derives local transfer equations for the tree test.
- [Hopcroft](https://doi.org/10.1016/B978-0-12-417750-5.50022-1) and [Rutten](https://pages.jh.edu/rrynasi1/NewFoundations4Math/Literature/Coalgebras/Rutten2000UniversalCoalgebra-ATheoryOfSystems.pdf) supply the automata and behavioral quotient background. [Brunton et al.](https://arxiv.org/abs/1510.03007) develop finite invariant spaces for nonlinear systems. The meet determinant is classical, as discussed by [Altınışık, Sagan and Tuğlu](https://users.math.msu.edu/users/bsagan/Papers/Old/gcd.pdf).
- [Spielman](https://cs.yale.edu/homes/spielman/561/lect11-18.pdf) explains spectral rounding. [Tropp](https://tropp.caltech.edu/notes/Tro21-Probability-High-LN-corr.pdf) develops Gaussian interpolation. [FlashInfer](https://docs.flashinfer.ai/tutorials/recursive_attention.html) describes attention merging and [Cohen and Fausti](https://arxiv.org/abs/2309.02413) prove the sharp probability bound used here.
- [Frein, Lévêque and Sebő](https://pagesperso.g-scop.grenoble-inp.fr/~seboa/sebo_files/papers/combprobcomp08diversity.pdf) and [Ellis and Sudakov](https://people.math.ethz.ch/~sudakovb/disjoint-unions.pdf) study generators by unions. The balanced construction is classical. Here linear writes give downward closure.
- [Hsu](https://arxiv.org/abs/2605.12171) gives a rational degree obstruction. [Rajaraman, Sundaram and Tesfaye](https://arxiv.org/abs/2609.04046) establish the parity head hierarchy. We credit the head count to that work. [Borwein, Erdélyi and Zhang](https://people.tamu.edu/~terdelyi/papers-online/BEZrat.pdf) give the rational Chebyshev construction used for homogeneous positions.
- [Hahn](https://aclanthology.org/2020.tacl-1.11/) studies single-token sensitivity. [Kozachinskiy, Steifer and Wałęga](https://arxiv.org/abs/2602.05896) treat parity in other regimes. [Shazeer](https://arxiv.org/abs/2002.05202) describes gated units, and [Zhang and Sennrich](https://arxiv.org/abs/1910.07467) introduce RMS normalization.
- [He et al.](https://arxiv.org/abs/1512.03385) introduced residual learning for deep image models. Their [identity mapping analysis](https://arxiv.org/abs/1603.05027) and [De and Smith](https://arxiv.org/abs/2002.10444) distinguish the shortcut from initialization scale. [Balduzzi et al.](https://proceedings.mlr.press/v70/balduzzi17b.html) study gradient correlation.
- [Vaswani et al.](https://arxiv.org/abs/1706.03762) give the attention path argument. [Dong, Cordonnier and Loukas](https://proceedings.mlr.press/v139/dong21a.html) analyze pure-attention collapse, [Xiong et al.](https://proceedings.mlr.press/v119/xiong20b.html) normalization placement and [Elhage et al.](https://transformer-circuits.pub/2021/framework/index.html) the ways attention heads can compose.
- The proofs draw on [least-energy reachability](https://web.stanford.edu/class/archive/ee/ee263/ee263.1082/lectures/contr2.pdf), [generalized least squares](https://instruct1.cit.cornell.edu/courses/econ620/Beamer_Lec11.pdf), [support functions](https://skoge.folk.ntnu.no/prost/proceedings/ifac2008/data/papers/0569.pdf) and [tangent kernels](https://arxiv.org/abs/1806.07572). [Wei and Ma](https://arxiv.org/abs/1910.04284) study margins under perturbations throughout a network.
- [Hackbusch and Kühn](https://doi.org/10.1007/s00041-009-9094-9) and [Grasedyck](https://doi.org/10.1137/090764189) give the nested tensor spaces. [Zhang and Solomonik](https://arxiv.org/abs/2001.01191) study tensor-network conditioning under perturbations of sites. The graph examples use the cut spectra of [Hein, Eisert and Briegel](https://arxiv.org/abs/quant-ph/0307130) and the tree connection in [Van den Nest et al.](https://arxiv.org/abs/quant-ph/0608060).
- [Shazeer](https://arxiv.org/abs/1911.02150), [Ainslie et al.](https://arxiv.org/abs/2305.13245) and [Cordonnier, Loukas and Jaggi](https://arxiv.org/abs/2006.16362) give context for sharing attention projections. The key calculation uses the [classical factor penalty and soft thresholding](https://arxiv.org/abs/1410.2596).
- [Block et al., Theorem 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/369d5d79908d1f7d4b4ac42e68037a13-Paper-Conference.pdf) establish three-task identification under linear positive-semidefinite low-rank adaptations. Theorem 15.14 allows continuous nonlinear encoders. The bottleneck proofs use [invariance of domain](https://people.math.ethz.ch/~salamon/PREPRINTS/difftop.pdf) and the [nonlinear width argument of DeVore, Howard and Micchelli](https://gwern.net/doc/cs/algorithm/1989-devore.pdf).
- [Bhattamishra et al.](https://arxiv.org/abs/2406.09347) and [Kozachinskiy, Opazo and Urrutia](https://arxiv.org/abs/2607.22361) study indexing under resource constraints. [Ran-Milo](https://arxiv.org/abs/2603.11487) studies forced sinks in a trigger task. [Guo et al., Lemma 9](https://arxiv.org/abs/2612.03155) give a fixed-coefficient retrieval result.
- The composition notes draw on [linear optimal recovery](https://arxiv.org/abs/2512.20826), [tensor trains](https://doi.org/10.1137/090752286), [linear switched systems](https://arxiv.org/abs/1103.1343), [shared-variable tensor circuits](https://arxiv.org/abs/2209.07410) and [network function computation](https://arxiv.org/abs/1501.01084).
- [Wang and Yin, Definition 1](https://arxiv.org/pdf/1404.5743#page=4) define certificates in the cell-probe model. [Jenkinson Alvarez, Lemma 11](https://arxiv.org/pdf/2610.13881#page=13) gives the continuous memory dimension bound. The new arguments use [invariance of domain](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=91) and [Borsuk–Ulam](https://www.ias.edu/sites/default/files/Imre%20Leader%20Lecture%20Notes.pdf#page=7).
- The general linear read test uses [Rado's theorem](https://page.math.tu-berlin.de/~felsner/Lehre/SemMatS/Literatur/Schrijver-41%3AMatIntersection.pdf#page=3). The design of requests to isolate individual values leads to [Spencer's completely separating systems](https://www.sciencedirect.com/science/article/pii/S0021980070800382). [Ehrig and Kühnel](https://www.numdam.org/article/ITA_1974__8_3_73_0.pdf#page=5) study topological automata and their realizations.

##### Project records

- [Gnomon, What can the task tell us about the wiring?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) and its [technical supplement](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Adaptive.md) give the two-read proof, linear replacement result and update classification. The [graph step in Lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) covers the finite counting argument.
- [Gnomon, When must a network carry the input and choose a source?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) proves the shared-function and tied-block results, the timing law and the bounded-mixture optimum.
- [Gnomon, Composition when paths overlap](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Channels.md) treats graph realizability, finite-control state widths, routing and repeated disturbances.
- [Gnomon, What should a network keep?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) gives the exact tree optimum, the sibling test, the matching and graph examples and the shared-key calculation.
- [Gnomon, What has to survive composition?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) derives the matrix decomposition, exact order bounds, local curvature example and attention test.
- [Gnomon, The price of multiplying later](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Depth.md), [the gain calculation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/AttentionGain.md), [optimal shared settings](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Tied.md) and [composing gates](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Gates.md) give the models, proofs and checks.
- [Gnomon, What does one division buy?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Writes.md) gives the Boolean write theorem, the error bounds and checks. [Which blocks survive a loop?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Rings.md) gives the cycle witnesses and corrected test.
- [Gnomon, What has to stay together?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Structure.md). Includes a rank test, exact finite checks and connections to earlier results.
- [LocalSymmetry / Gnomon (2026), Gnomon Operator-Quotient Quantization & Architecture Efficiency Theory, v2](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/GNOMON_OPERATOR_QUANTIZATION_THEORY.md). The project’s working paper gives Q.3 and Q.3b and credits the digital filter and balancing literature. The chapter develops the reader placement and energy questions separately.
- [LocalSymmetry / Gnomon (2026), Protected bank experiment](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/protected_bank.py). Provides the construction for the two-reader calculation and numerical checks.

---

## Chapter 16 — Quantization Is a Discrete Decision Problem
### *Schur Complements, 2D Kronecker-GPTQ, Compensation-Shadow Inversion, and Why Equivalent Models Quantize Differently*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-16)

> **TL;DR — Diagnostic Card**
> - **Symptom.** In these native IQ tests the largest perplexity increases occurred in variants that also added `0.778 GB`. In a separate PyTorch test, the rotated `PA-GPTQ` variant improved perplexity by `3.97%`.
> - **Hidden Cause:** Discrete projection onto a fixed codebook $\mathcal{C}$ is gauge-equivariant **only** if the codebook transforms as $\mathcal{C}' = G\mathcal{C}$ (`Q.DISC-A`); a trace-based budget can overlook how much a later column can compensate for an earlier rounding error.
> - **Core Law (`Q.2` & `Q.DISC-A`):** Exact 2D causal error propagation satisfies $\operatorname{Tr}(\Gamma(W-Q)H(W-Q)^\top) = \sum_{i,j}\tilde S_i S_j \delta_{ij}^2$ (Schur pivots $S_j$ measure residual variance after optimal linear prediction of centered inputs); gauge utility is strictly conditional on the discrete codebook and encoder.
> - **5-Minute Check:** Optimize the *encoder* inside the native target codebook space first; never transplant a PyTorch rotation blindly into a fixed GGUF superblock quantizer.

#### Opening Failure & Intuition

Take centered unit-variance inputs with correlation $0.99$. Rounding $w_1$ to $q_1$ leaves $\delta_1=w_1-q_1$. Replace the second weight by $w_2+\Delta_2$. The residual is $\delta_1 x_1-\Delta_2 x_2$. Minimizing its mean square gives $\Delta_2^*=+H_{12}\delta_1/H_{22}=+0.99\delta_1$. The error drops from $\delta_1^2$ to $0.0199\delta_1^2$. Using the opposite sign would give $3.9403\delta_1^2$. That minus sign belongs to the residual weight $w_2-(w_2+\Delta_2)$.

The following table reports changes from the `Qwen/Qwen3-4B` quantization study. The unquantized BF16 reference had `WT103 PPL = 14.0373`. The PyTorch row has its own control. The native percentages need the original control perplexities for each format before they can be compared across formats.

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

In the [llama.cpp block layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h), `IQ2_XS` uses 256-weight blocks with a shared half-precision scale, packed subscales and discrete vector codes — **$\mathcal{C}$ stays fixed while $G$ rotates $W$!** Meanwhile diagonal `imatrix` statistics are blind to rotated correlations. The lesson is sharp: **gauge utility is conditional on the discrete codebook and encoder.**

##### 2. 2D Kronecker-GPTQ & Compensation-Shadow Inversion (`Q.2`, `Q.2b`, `Q.8`)

[Chen, Hoefler and Alistarh](https://arxiv.org/abs/2607.27042) give a two-sided adaptive rounding algorithm. The calculation below tracks the loss in this chapter’s metric and its consequences for allocating precision.
Take positive definite $H$ and $\Gamma$. With inverse Cholesky factors $U^\top U = H^{-1}$ (input columns) and $V^\top V = \Gamma^{-1}$ (output rows), conditional Schur variances $S_j = U_{jj}^{-2}$ and $\tilde S_i = V_{ii}^{-2}$ yield:
1. **Exact 2D Causal Kronecker-GPTQ (`Q.2`):** Take $U,V$ upper triangular. Let $\delta_{ij}$ be the current entry minus its quantized value immediately before feedback and set $E_{ij}=\delta_{ij}/(V_{ii}U_{jj})$. Propagating entry errors rightward and row residuals downward gives $W - Q = V^\top E U$ and
   $$\operatorname{Tr}\!\bigl(\Gamma(W - Q)H(W - Q)^\top\bigr) = \sum_{i=1}^m \sum_{j=1}^n \tilde S_i\, S_j\, \delta_{ij}^2$$
   for every rounding grid under this feedback rule. Across 15 synthetic matrix pairs of size `24 × 32` at 3 bits the maximum relative discrepancy was `1.26e-14` in FP64. Reported quadratic loss fell `56%` against 1D GPTQ and `84%` against RTN.
2. **Compensation-Shadow Inversion (`Q.2b`).** Each Schur pivot satisfies $0<S_j\le H_{jj}$. A small product $\prod_j S_j=\det H$ alone gives no large reduction in their sum. Even a highly unequal diagonal $H$ has $\sum_j S_j=\operatorname{Tr}H$. In the Q.2b example, pricing by trace instead of the compensated pivots gave **`4.50×` higher** GPTQ error at matched `2.50 bpw`.
3. **Geometric mean decomposition (`Q.8`).** For the surrogate $J_{\mathrm{comp}}=\operatorname{Tr}(\widetilde Q)\sum_j S_j(\widetilde P)/d$, equal pivots and a scalar $\widetilde Q$ attain $d\det(PQ)^{1/d}$. Take $M=R_{\mathrm{GMD}}Q^{1/2}$ with the pivot order chosen accordingly. The ratio of the marginal floor to this compensated floor is $(\mathrm{AM}(\sigma)/\mathrm{GM}(\sigma))^2$. Rotating an already balanced pair equalizes pivots but generally leaves $\widetilde Q$ nonscalar.

#### When This Works — and Where It Breaks
- **Strengths:** Explains *both* why conditional least squares slashes quantization distortion AND why real-arithmetic gauges fail when mismatched to fixed discrete vector codebooks.
- **Limitations & Failure Boundaries:** (1) `Q.2` is exact for the *local quadratic surrogate* $\operatorname{Tr}(\Gamma(W-Q)H(W-Q)^\top)$, NOT exact for end-to-end model KL! (2) Even continuous post-quantization ridge repair (`PA-AM` on SwiGLU `down_proj`) regressed slightly (`0.35524 → 0.39048` on `V`) once projected back onto discrete 2-bit GGML codebooks.

#### Practitioner Checklist & Next Bridge
- **Keep the original BF16 parameterization as your default starting point for stock native GGUF quantization**; optimize the *encoder* inside the native codebook space first.
- **Price compensated bit allocation by post-compensation Schur residual, never raw `Tr(H)`.**
- *Next:* What happens when you build the optimal native-codebook Hessian-compensated encoder (`encE`) — it cuts local reconstruction error by **52.7%** across every tensor — and **explodes full-model KL by `+18.4%`**? Chapter 17 solves the crime scene.

#### Sources and contributions for Chapter 16

**What we contribute.** The chapter uses a codebook transport test to diagnose why an exact real change of coordinates can alter discrete rounding. It connects the project’s two-sided residual calculation and allocation reversal to concrete tests of the encoder and file format.

##### Earlier and related work

- [Elias Frantar, Saleh Ashkboos, Torsten Hoefler and Dan Alistarh (2023), GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323). The sequential compensation update and inverse Cholesky implementation supply the one-sided construction. The preprint appeared in 2022.
- [Jerry Chee, Yaohui Cai, Volodymyr Kuleshov and Christopher De Sa (2023), QuIP: 2-Bit Quantization of Large Language Models With Guarantees](https://arxiv.org/abs/2307.13304). LDLQ connects triangular error feedback to the factorization pivots. Incoherence processing also precedes the coordinate experiments here.
- [Ji Lin et al. (2023), AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978). Activation-aware channel scaling motivates the F2 comparator. F2 is a local variant of that idea.
- [Saleh Ashkboos et al. (2024), QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456). QuaRot uses compensating rotations and Hadamard transforms in transformers. Its quantization pipeline differs from the native GGUF tests.
- [Albert Tseng, Zhaofeng Sun and Christopher De Sa (2025), Model-Preserving Adaptive Rounding](https://arxiv.org/abs/2505.22988). YAQA adapts rounding to Kronecker factors of a layer Hessian for full-model KL. This precedes Q.2’s use of curvature on both sides of a weight matrix.
- [Jiale Chen, Torsten Hoefler and Dan Alistarh (2026), GPTQ-2D: Cubic-Time Two-Sided Adaptive Rounding](https://arxiv.org/abs/2607.27042). The preprint describes two-sided triangular rounding for separable curvature. Its stated scope overlaps Q.2 directly. An equation-by-equation comparison remains open.
- [Yi Jiang, William W. Hager and Jian Li (2005), The geometric mean decomposition](https://doi.org/10.1016/j.laa.2004.09.018). The equal-diagonal triangular factorization supplies the constructive step in Q.8. The Schur pivots are squared diagonal factors in the corresponding order.

##### Project records

- [LocalSymmetry / Gnomon (2026), Gnomon Operator-Quotient Quantization & Architecture Efficiency Theory, v2](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/GNOMON_OPERATOR_QUANTIZATION_THEORY.md). Q.2 gives the normalized innovation identity and the 15-matrix check. Q.2b reports the allocation reversal. Q.8 separates a balanced rotation from the full optimizing change of coordinates. The companion results table reports the PyTorch comparison.
- [LocalSymmetry / Gnomon (2026), Quantization and calibration study plan](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/PREREGISTRATION_GQQ_AND_GQA_EB.md). Read the dated amendment alongside the original hypotheses. The summary comparisons of native file formats still need encoder versions and run-level denominators.

---

## Chapter 17 — The Token That Was Almost Invisible
### *The $0.0004\%$ Attention-Sink Collapse, Stratified Trace-Normalized Curvature, Matched-Byte Wins, MILP Regret, and KL vs. Decision Margins*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

[Sources and contributions](#sources-and-contributions-for-chapter-17)

> **TL;DR — Diagnostic Card**
> - **Symptom:** A native Hessian-compensated `IQ2_XS` quantizer cuts calibration reconstruction error by **$-52.7\%$** (all `252/252` tensors) and unseen validation reconstruction error by **$-46.9\%$**, **yet blows up full-model validation KL by $+18.4\%$ and perplexity from `20.82 → 32.55`!**
> - **Hidden Cause:** Token position $t = 0$ (the attention sink) accounted for only $13/32{,}768 = 0.04\%$ of calibration tokens AND had $10\times$ smaller RMS — receiving just **`0.0004%` of unweighted $H_0$'s trace** while holding massive downstream attention influence amplified by per-head RMSNorm ($1/r(k)$).
> - **Core law (`Q.2-SINK`, `Q.RD`, `Q.KL-FLIP`).** Using the same calibration tokens, the project tested a fixed three-stratum mixture with diagonal shrinkage. Mean KL fell `21%–38%` against four byte-matched stock files. One comparison failed the decision guardrail. Theorems 17.1–17.3 explain what the surrogate can certify and where additional measurements are needed.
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
The estimated trace share of `0.0004%` is small and positive. At sequence starts, post-normalization cosine fell from `0.982` to `0.849`. A key at that position can affect many later outputs when those queries give it substantial attention.

#### Exact Mathematics Built From Basics

##### 1. Downstream Pullback & Attention-Key Sensitivity (`Q.2-PULLBACK`)
For teacher probabilities $p_u = \operatorname{softmax}(z_u(W))$ and perturbation $e = \operatorname{vec}(E)$ with Fisher matrix $F_u = \operatorname{diag}(p_u) - p_u p_u^\top$, assume locally bounded third derivatives. The second-order Taylor expansion then gives
$$\sum_u w_u D_{\mathrm{KL}}\bigl(p_u \,\|\, \operatorname{softmax}(z_u(W+E))\bigr) = \frac{1}{2} e^\top \left(\sum_u w_u J_u^\top F_u J_u\right) e + O(\|e\|^3), \qquad J_u e = \sum_t B_{ut} E x_t.$$
For a single attention head $o_u = \sum_{t \le u} \alpha_{ut} v_t$, differentiating with respect to key $k_t$ gives the exact identity:
$$\frac{\partial o_u}{\partial k_t} = \frac{\alpha_{ut}}{\sqrt{d}}(v_t - o_u) q_u^\top.$$
Chapter 10 gives the RMSNorm derivative $DN(k)=I/r(k)-kk^\top/(d\,r(k)^3)$ before any learned gains. A tangential perturbation scales by $1/r(k)$. The trace share above measures the input $x_0$, whereas this amplification depends on the projected key $k_0$. Assess them separately. A large downstream effect also requires a perturbation that changes the query score and a value different from $o_u$.

##### 2. Stratified Trace-Normalized Curvature (`Q.2-SINK-A/B`)
Partition calibration tokens into strata $g$ (here: body, $t = 0$ starts, and $t = 1..3$ early prefixes — sliced from the **exact same 32,768 tokens `C`**, zero new data!), compute $H_g = \frac{1}{N_g}\sum_{t \in g} x_t x_t^\top$, and assume $\operatorname{Tr}(H_g)>0$, $\omega_g>0$ and $\sum_g\omega_g=1$. Normalize each stratum to reference trace $\tau = \operatorname{Tr}(H_{\mathrm{body}})$:
$$H_\omega := \sum_g \omega_g \frac{\tau}{\operatorname{Tr}(H_g)} H_g \quad \Longrightarrow \quad \operatorname{Tr}(E H_\omega E^\top) = \sum_g \omega_g \tau \frac{\sum_{t \in g}\|Ex_t\|^2}{\sum_{t \in g}\|x_t\|^2}.$$
**`Q.2-SINK-A` (Trace Conservation):** $H_\omega$ preserves $\operatorname{Tr}(H_\omega) = \tau$ and measures a weighted sum of **stratum-relative reconstruction errors**!

> **Theorem 17.1 (Downstream Response Certificate — `Q.2-SINK-B`).** *If the linearized downstream response splits by stratum as $Ae = \sum_g A_g e$ with $\|A_g e\| \le L_g \sqrt{h_g(e)}$, then by Cauchy–Schwarz,*
> $$\|Ae\|^2 \;\le\; \left(\sum_g \frac{L_g^2}{\omega_g}\right)\left(\sum_g \omega_g h_g(e)\right),$$
> *whose prefactor, for every $L_g>0$, is uniquely minimized at $\omega_g^\star = L_g / \sum_j L_j$ (value $(\sum_g L_g)^2$).*

In our fixed `Gnomon v2.1` intervention (weights `(0.65, 0.25, 0.10)` + fixed-intensity `80%/20%` diagonal shrinkage $H_{\mathrm{reg}} = 0.80 H_{\mathrm{sink}} + 0.20\operatorname{diag}(H_{\mathrm{sink}})$ — an empirical surrogate inspired by `Q.2-SINK-B`, not a claim that `(0.65, 0.25, 0.10)` is universally optimal!):
- Testing ONLY `attn_k` flipped an increase of `26.52%` on `V_short` to a decrease of `15.90%` on `V` (`0.46670` vs. `0.55493`, `-6.46%` WT103)!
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

> **Figure 17.1 · Did a better KL score protect the answer?** All four formats reduced mean KL across five domains. IQ3_XXS cut it by 25.10% and still lost 3.6 percentage points on MMLU-Pro-500, missing the guardrail.

**Why can lower KL accompany lower accuracy?** In row 4 (`IQ3_XXS` against stock `L`), mean KL fell 25.10% across five domains and the `WT103` perplexity fell 3.71%. Yet `MMLU-Pro` lost 3.6 percentage points. There were 30 gains and 48 losses with a two-sided sign test giving $p=0.0535$. This failed the study's preregistered guardrail.

The tie distribution below appears in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). We use it to check when a lower average KL can still hide a changed answer.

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

> **[Figure 17.2 · When does the quantizer change its mind?](https://localsymmetry.github.io/hidden-information-book/ch17.html#fig-sink)** In the 2,501-token lab, give the first coordinate a fraction ω of the trace. The codeword that flips the sink costs 4ω and the one that preserves it costs 0.01(1 − ω). At ω = 1/401 the costs tie. Just below the tie the last token gives the first token 0.0004 of its attention. Just above it the share is 0.9885.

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

#### Sources and contributions for Chapter 17

**What we contribute.** The project isolates a key-projection failure and tests a three-stratum, trace-normalized calibration rule with diagonal shrinkage. The chapter reports matched-byte comparisons alongside a decision guardrail that failed despite lower KL and a separate allocation experiment that regressed.

##### Earlier and related work

- [Guangxuan Xiao et al. (2024), Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453). The initial tokens attracting substantial attention are the attention-sink phenomenon. The paper studies streaming inference. How much leverage a particular key has depends on the head and the input.
- [Yi-Lin Sung, Prateek Yadav, Jialu Li, Jaehong Yoon and Mohit Bansal (2025), RSQ: Learning from Important Tokens Leads to Better Quantized LLMs](https://arxiv.org/abs/2503.01820). RSQ scales tokens by importance before forming second-order GPTQ statistics. Its attention-based rule is a direct predecessor to reweighting calibration curvature. Here the rule uses three position strata and normalizes each trace.
- [Yongkang Yang et al. (2026), Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization](https://arxiv.org/abs/2612.21533). The December 14 preprint describes learning rounding offsets for the attention sink. It addresses the same vulnerable position with a different intervention.
- [Jerzy Neyman (1934), On the Two Different Aspects of the Representative Method: The Method of Stratified Sampling and the Method of Purposive Selection](https://doi.org/10.2307/2342192). The proportional allocation in Theorem 17.1 has the same optimization form as optimal allocation in stratified sampling. Here the coefficients bound downstream responses and the variables are metric weights.
- [Shubham Anand Jain et al. (2022), PAC Mode Estimation using PPR Martingale Confidence Sequences](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Appendix D opens with the exact alternative distribution for Theorem 17.2. Average the two leading masses and leave every other mass unchanged. The authors distinguish the tied boundary from a strict change of mode in the lower bound of Shah et al. (2020).
- [Shai Shalev-Shwartz and Shai Ben-David (2014), Understanding Machine Learning: From Theory to Algorithms](https://doi.org/10.1017/CBO9781107298019). Lemma 4.2 gives the standard uniform-error argument for an empirical minimizer. Theorem 17.3 uses the same two error terms for a surrogate on a byte-constrained set.
- [Yubo Wang et al. (2024), MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark](https://arxiv.org/abs/2406.01574). This is the benchmark source. The sampled questions, win and loss counts, decision margins and pass criteria belong to the project’s evaluation.

##### Project records

- [LocalSymmetry / Gnomon Research Series (2026), Hidden Information, public evidence register](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/docs/evidence.json). Claims Q-SINK-IQ2XXS-001 through Q-SINK-IQ3XXS-004-FAIL document the four stock comparisons. Q-RD-MILP-005-FAIL records the 4B allocation regression. These entries are project summaries of the historical evaluation.

---

## Chapter 18 — When a Transformer Thinks Twice
### *Looped Spherical Geometry, Coherent Perturbation Resonance, Equal-Storage Paired Codebooks, Finite Optimal Depth, and Channel vs. Reasoning*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]` · `[OPEN]`

[Sources and contributions](#sources-and-contributions-for-chapter-18)

[Repeated errors](#opening-failure-intuition) · [How many passes?](#how-many-passes-should-we-run) · [Sharing a reader](#when-can-two-passes-share-a-smaller-reader) · [Testing the channel](#does-the-model-use-the-extra-pass) · [Glimmer before the sign](#what-must-stay-available-until-the-sign-arrives)

> **TL;DR — Diagnostic Card**
> - **Symptom:** Repeating a shared Transformer block $T$ times improves observability on paper, yet (a) tied weight quantization errors accumulate **coherently** (the measured ratios were 2.548 for tied errors and 1.023 for independent passes, a factor of 2.49), (b) deeper looping peaks early and then degrades, and (c) opening a cross-token sidecar channel does not automatically teach multi-hop reasoning.
> - **Hidden Cause:** Shared perturbations obey `Q.JOINT` / `L.4` ($\|\sum J_s e\|^2 \in [0, T\sum\|J_s e\|^2]$), compulsory recurrent drift imposes a finite optimal depth $T^\star(\sigma)$ (`U.L4-B`), and a communication channel is distinct from a learned reasoning circuit.
> - **Core law (`U.L3` and `U.L4`).** For fixed indices and unrestricted real tables, the optimum of the linearized least-squares problem improves strictly iff $D_\perp^\top r\ne 0$. The equal-byte `M_9` comparison tests particular implementations. A separate model shows why adding observations can improve observability while total risk rises.
> - **5-Minute Check:** Test equal-storage baselines (`TIED_RTN4`, `TIED_FIT16`), verify `T=1` containment bit-for-bit, and ablate any new recurrent channel to verify the model actually *uses* it!

#### Opening Failure & Intuition

Why might we loop a pretrained middle block of a Transformer $T = 2, 4, 8$ times instead of storing $T\times$ more layers? On live `Qwen/Qwen3.8-27B` (`64` layers = `16` 4-layer macro-blocks `M_0..M_15`), our geometry scan (`EXT-5`) revealed a crisp 3-phase structure: middle blocks `M04–M11` perform **`88.8%–98.2%` pure angular spherical rotation** (`M_9 = 98.20%`, turning `24.18°` per block), whereas early/late boundary blocks reshape norms and vocabularies (and `L.2` proves you cannot fold adjacent blocks storing disjoint high-rank memories).

Yet the moment you actually loop a quantized middle block $T$ times, **three surprises hit at once**:
1. **Tied quantization errors resonate constructively!** On `M_9`, repeating the *same* 3-bit quantized weights 4 times amplified error by **`R_4 = 2.548`** vs. `1.023` for independent passes (`2.49×` worse!).
2. **Naive stochastic cancellation fails iso-bit honesty!** Using two stochastic 3-bit codebooks `(A, Ā, A, Ā)` cut NLL excess by `-81.2%` (`15.3×` at $\alpha = 1.00$), **yet cost `4.58 bpw` and lost `4.5×` on KL to ordinary `4.00 bpw` deterministic RTN!**
3. **More loop passes eventually make predictions worse — and passing information across a causal cut does NOT prove the network learned to reason with it!**

#### Exact Mathematics Built From Basics

##### 1. Coherent Perturbation Resonance (`L.4 / Q.10`) — Same Algebra as Chapter 17!
When a shared weight perturbation $e$ acts across $T$ loop passes, the linearized output shift is $\delta y_T = \sum_{s=1}^T J_s e =: \sum_{s=1}^T v_s$. When at least one $v_s$ is nonzero, define the **coherence ratio** $\mathcal{R}_T := \|\sum_s v_s\|^2 / \sum_s \|v_s\|^2$:
$$\mathcal{R}_T = 1 + \frac{2\sum_{s < t}\langle v_s, v_t\rangle}{\sum_s \|v_s\|^2} \;\in\; [0, T].$$
*(Precision note: $\mathcal{R}_T > 1$ is the **positive-resonance regime**, not a universal law — $\mathcal{R}_T = 0$ is exact destructive cancellation, $0 < \mathcal{R}_T < 1$ is net cancellation, $\mathcal{R}_T = T$ is perfect alignment!)* Notice this is **literally `Q.JOINT`** from Chapter 17, with pass index $s$ playing the role of token index $t$!

##### 2. Equal-Index Paired Codebooks (`U.L3-A/B`)
Can alternating tables turn positive resonance into cancellation while retaining the same index stream? The toy calculation counts the indices. A total-byte comparison must count the decoder tables and metadata too. Store ONE 4-bit index $q_i \in \{0, \dots, 15\}$ per weight, decoded on odd passes via $c^A_{q_i} = \mu_{q_i} + v_{q_i}$ and on even passes via $c^B_{q_i} = \mu_{q_i} - v_{q_i}$!

> **Theorem 18.1 (Paired Codebook Classification & 17-Weight Witness — `U.L3-A/B`).**
> 1. *Exact Classification:* For fixed index assignment $q$ and linearized objective $L_q(\mu, v) = \|Z_q\mu + D_q v - y\|^2$ (tied subclass $v = 0$), let $r = (I - P_Z)y$ and $D_\perp = (I - P_Z)D_q$. Then $L_{\mathrm{tied}}^\star(q) - L_{\mathrm{paired}}^\star(q) = \|P_{D_\perp} r\|^2$, strictly positive **iff** $D_\perp^\top r \neq 0$. This is [partial regression](https://doi.org/10.1080/01621459.1963.10480682) on $D_\perp$. For the swap check, hold $\mu$ fixed and write $r_0=Z_q\mu-y$, $D=D_q$ and $L(t)=L_q(\mu,tv)$. Swapping tables isolates the cross-term via $L(1) - L(-1) = 4\langle r_0, Dv\rangle$.
> 2. *17-Weight 16-Level Witness:* Take targets $w_i = i$ ($i = 0, \dots, 16$) with pass weights $a_0 = \frac{3}{4}, a_1 = \frac{1}{4}, a_i = \frac{1}{2}$ ($i \ge 2$) and effective value $\widehat w_i = a_i c^A_{q_i} + (1 - a_i)c^B_{q_i}$. Any 16-level tied table must collide two integers, forcing $R_{\mathrm{tied}}^\star = \frac{1}{2}$ when two adjacent targets share their midpoint and the other targets are exact. For the collision of 0 and 1 in Lab 2, splitting $a_i$ equally across the two odd passes and $1-a_i$ equally across the two even passes gives $\mathcal{R}_4=3.2$. Giving $w_0, w_1$ the same index with $c^A = -\frac{1}{2}, c^B = +\frac{3}{2}$ recovers $\frac{3}{4}(-\frac{1}{2}) + \frac{1}{4}(\frac{3}{2}) = 0$ and $\frac{1}{4}(-\frac{1}{2}) + \frac{3}{4}(\frac{3}{2}) = 1$ with **$R_{\mathrm{paired}}^\star = 0$**!

**Live `Qwen/Qwen3.8-27B` Equal-Storage Showdown (`M_9 down_proj`, `356.5M` weights, 24 completely unseen WT103 blocks `[100,124)`):**
Every single arm serialized to the **exact same `183,828,768` bytes** (`4.125 bpw` Track A, AND `64/64` audited pages passed literal `4.000 bpw` Kraft `{3,4,5}`-bit packing with `0.0` bitwise roundtrip error!):
- **`PQ4_Q10_ALT`** beat `TIED_RTN4` at both $\alpha = 0.30$ (**`KL_ratio = 0.9249`**, `17/24`, `p = 0.00295`) and $\alpha = 1.00$ (**`KL_ratio = 0.9211`**, `18/24`, `p = 0.00972`; `NLL -0.00690`, `p = 0.0212`), and beat `TIED_GPTQ4` (`0.8858` / `0.8900`).
- **Pure $v \neq 0$ isolation vs. fitted tied 16-level `TIED_FIT16` ($\alpha = 1.00$):** `TIED_FIT16` gave zero NLL gain (`-0.000017`, `p = 0.417`), while adding the paired differential $v \neq 0$ gave an extra `-3.67%` $E_H$, `-2.35%` KL, and **`-0.00688` held-out NLL** (`19/24` blocks, Wilcoxon `p = 0.00175`; one-sided exact sign-test `p = 0.00331`). Meanwhile `PQ4_MARGINAL` (ignoring cross-pass `Q.10`) **degraded KL (`1.0165×`)**!

#### Worked Examples & Executable Python Labs (Labs 2 & 4)

Run Lab 2 here to see which errors cancel. [Lab 4](#how-many-passes-should-we-run) follows the depth calculation.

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
```

*Verified outputs:*
`Lab 2 | Tied: L=0.5, R4=3.2 | Paired: L=0.0, R4=0.0 | bytes=9`

### How many passes should we run?

Lab 2 held the number of passes fixed. Now let the same system run for one more step. We get another observation, but any error already in the state gets one more step to grow.

##### 3. Why Deeper Loops Eventually Hurt: Finite Optimal Horizon (`U.L4-A/B`)
In a linear system $x_{s+1} = Ax_s, y_s = Cx_s$, stacking observations $\mathcal{O}_T = [C; CA; \dots; CA^{T-1}]$ monotonically shrinks the unobservable kernel ($\ker\mathcal{O}_{T+1} \subseteq \ker\mathcal{O}_T$, stabilizing at the Krylov plateau). **Yet adding passes can STILL hurt prediction!**

> **Theorem 18.2 (Finite Optimal Depth Under Compulsory Drift — `U.L4-B`).** *Take $A = \operatorname{diag}(\rho, 1)$ ($\rho > 1$), $C = I$, $S_T = \sum_{s=0}^{T-1}\rho^{2s}$, and centered observation noise with identity covariance across coordinates and times. Separately let $d_{s+1}=\rho d_s+\sigma\xi_s$ with $d_0=0$ and independent centered unit-variance innovations independent of the observations. Define risk as the expected squared error of the least-squares estimate of $x_0$ from $T$ observations plus $\mathbb E[d_T^2]$. The risk and its earliest minimizing depth for $\sigma>0$ are*
> $$R_T(\sigma) = \frac{1}{T} + \frac{1}{S_T} + \sigma^2 S_T, \qquad T^\star(\sigma) = \min\left\{T \ge 1 : \sigma^2 \ge \frac{1}{S_T S_{T+1}} + \frac{1}{T(T+1)\rho^{2T}}\right\}.$$
> *Subtract consecutive risks and use $S_{T+1}-S_T=\rho^{2T}$. The difference is nonnegative exactly at the displayed threshold, whose right side strictly decreases to zero. For every $\sigma > 0$, total risk has a **finite minimum $T^\star(\sigma)$** even while $\sigma_{\min}(\mathcal{O}_T) = \sqrt{T}$ strictly increases at every step!*

> **Figure 18.1 · Does the eighth observation help?** From seven to eight passes, estimation error falls from 0.1472 to 0.1269. Drift more than offsets the gain. Total risk rises from 0.1704 to 0.1794.

**Lab 4.** Vary the drift while keeping the observation matrix fixed. Which depth minimizes risk in each row?

```python
import numpy as np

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

`Lab 4 | Optimal depths T*(sigma): {0.0: 20, 0.001: 12, 0.01: 7, 0.1: 4}`

At zero drift, 20 is the last grid point. Risk keeps decreasing beyond it.

### When can two passes share a smaller reader?

You have a cheap reader from the first pass and a second reader fitted after re-entry. Both consume the same input vector. Can the two readers share a smaller set of coordinates without sacrificing most of either map? The exact width from [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#two-readers-one-protected-bank) can be discouraging. The approximate answer can be much better.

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

This is a two-criterion [fair PCA](https://papers.nips.cc/paper_files/paper/2019/hash/2201611d7a08ffda97e3e8c6b667a1bc-Abstract.html) calculation applied to readers. See also the [2025 preprint](https://arxiv.org/abs/2503.00299) and the [2026 journal article by Shen, Davis, Lu and Bai](https://doi.org/10.1007/s10543-026-01109-9).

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

### Does the model use the extra pass?

Suppose a later pass can read a message written by an earlier one. If we erase the message, which answers get worse? We tried this with a task in which each instruction swaps two registers. The final answer depends on their order.

##### 4. Communication Channel $\neq$ Learned Reasoning Circuit (Stage 2 Honest Post-Mortem)
On pure full-attention `Qwen/Qwen3-4B` (`layers[15:17]`, clean zero-shortcut $S_5$ register swaps after catching v1's positional leak):
- **Passed mechanistically:** Exact `0.0` bitwise `T=1` containment; freezing KV at `t=2` zeroed cross-token transfer (`0.0`, `U.L2-A`), and adding an $O(1)$ DeltaNet sidecar reopened suffix transfer to **`0.496`** (`27×` matched-KV ref `0.0183`).
- **Passed comparatively:** Looped `G3` beat equal-parameter nonrecurrent `B3` across all three splits (`21.1% vs 15.2%` ID `p=0.0314`, `23.4% vs 12.1%` ShiftDepth `p=7.69e-5`, `21.1% vs 9.8%` ShiftFmt `p=1.92e-5`).
- **Failed the reasoning bar (`[FAILED GATE]`):** NLL stalled near $\ln(5) \approx 1.61$ (active-register filtering, NOT 5-hop $S_5$ composition!); ablating the sidecar at test time did not drop accuracy (`23.4%` vs `21.1%`); and depth peaked at `T = 2` (`22.7%` vs `21.1%` at `T=4`).

Keep **four claims strictly separate**: *(1) A channel exists → (2) It carries information → (3) The predictor uses it (ablation drops accuracy!) → (4) It implements the intended algorithm.* Bridging steps (2)→(4) motivates the open **Anchored Defect-Correction Loop (ADCL)** design ($h_{s+1} = h_s + \alpha_s(F_\theta(h_s) - F_{\theta_0}(h_s))$).

#### What must stay available until the sign arrives?

In [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-we-force-the-update-itself) a sign revealed at the last moment told us which cells a machine had to read. Glimmer has many more paths than that machine. We can still use the late sign to test what reaches the answer. If we change what it can read, will it use the change in **two different calculations**?

Work out the inner sum and stop.

$$
(125+421)\ \square\ 189
$$

In a moment we will fill the square with a minus or a plus. The sum is 546, so the two answers should be 357 and 735. Now borrow part of the attention cache from a second calculation beginning with $484+229$. If the borrowed information replaces 546 by 713 and leaves 189 alone, what should the two answers be?

We used Muse Glimmer 1.5 30B with its weights frozen. In one group at one block, we could replace the **keys** that help decide which positions get attention, the **values** those positions contribute, or both. The other layers still had the original expression. After processing the last number we copied the same cache for the two possible signs.

> **[Figure 18.2 · What changes when we borrow the values?](https://localsymmetry.github.io/hidden-information-book/ch18.html#fig-signs)** Without an edit, the minus and plus answers were 357 and 735. Borrowing keys alone or both keys and values gave the same answers. Borrowing only values changed the answers to 524 and 902.

Choose **Values**. Glimmer gives **524** for minus and **902** for plus. Choose **Both** and the old answers, **357** and **735**, come back. Borrowing the keys along with the values undid the change on this example.

Why ask for both signs? Take the midpoint and half the gap of the answers we got with values alone.

$$
\frac{902+524}{2}=713,\qquad \frac{902-524}{2}=189.
$$

One correct answer could hide a change to both numbers. The pair fixes the inner sum and the last operand under this arithmetic rule. It still leaves open when the addition happened. The model could have kept both inputs and added them later.

##### Does the result survive a change of numbers?

On our first addition sample we had predicted at least 72 correct pairs of worked equations when we moved both keys and values. We got 40 out of 144. Asking for just the final number gave 43. Moving values alone gave 109. We froze that comparison and tried 24 fresh families of six pairs each.

| What we borrowed in block 38 | Both new answers correct out of 144 |
|---|---:|
| Values in group 1 | **105** |
| Keys and values in group 1 | 41 |
| Keys alone in group 1 | 0 |
| Values in the neighboring group | 0 |

Block and group numbers start at zero. Each pair had to give both final numbers on the first line, using the full vocabulary. The unedited model solved 143 of its own 144 pairs and none of the substituted pairs. Values alone won 65 comparisons against the joint edit and lost one. Resampling whole families gave a gain of 44.4 percentage points, with a simultaneous 95% interval of 31.9 to 56.9 points across three planned comparisons.

<details>
<summary><strong>Why can borrowing the keys undo the change?</strong></summary>


For a single attention read at a fixed query, write $A_0,A_1$ for the two rows of attention weights and $V_0,V_1$ for the two arrays of values. The part of a joint edit missed by adding the two separate effects is

$$
A_1V_1-A_1V_0-A_0V_1+A_0V_0=(A_1-A_0)(V_1-V_0).
$$

That product can have either sign along the direction the next layer needs. On the fresh sample the mean first-token logit margin for the substituted answer over the original was $-78.18$ unedited, $-73.06$ with keys, $49.01$ with values and $-6.64$ with both. The mixed difference of these downstream margins is about $-60.77$. This includes later nonlinear computation. It is a different measurement from the identity for a single read.

</details>

##### Could we put the original values back before the sign?

If the decoder had already saved everything it needed elsewhere, restoring the original values just before the sign should leave the new answers intact. We tried that and the reverse intervention.

| Borrowed while reading 189 | Borrowed from the sign onward | Pairs correct |
|---|---|---:|
| No | No | 0 |
| Yes | No | 0 |
| No | Yes | 105 |
| Yes | Yes | 105 |

The last two settings solved the same pairs. Whatever remained from earlier access was insufficient on its own. In a separate test, changing only the two numeral positions throughout reproduced all 288 output sequences of the full value edit, including the mistakes. We have yet to combine that position restriction with the timing restriction.

We then replaced the inner addition by multiplication. On two-digit factors the untouched model solved 144 pairs, and the value edit transferred only 16. The information came from a supplied second calculation. This experiment shows how Glimmer used it on these prompts. Whether an extra pass can produce the useful information on its own remains open.

[Check the recorded pairs](https://localsymmetry.github.io/hidden-information-book/records.html#glimmer-before-the-sign). For [cache compression](https://localsymmetry.github.io/hidden-information-book/ch19.html#opening-failure-intuition), keep the two answers from our first example in mind. A smaller cache needs to serve both possible requests.

#### When This Works — and Where It Breaks
- **Strengths:** Proves equal-storage paired quantization can beat tied quantization when cross-pass Jacobians are non-collinear and residual error aligns with differential directions ($D_\perp^\top r \neq 0$); establishes exact frozen-KV isolation (`U.L2-A`) and finite depth ceilings (`U.L4-B`).
- **Limitations & Failure Boundaries:** (1) Stage 3 `PQ4` tested `M_9 down_proj` (not full 64-layer deployment); coupled Schur `PQ4` won NLL (`-0.01153`) yet trailed on KL (`1.0019×`) due to 16-block calibration variance. (2) Stage 2 has NOT yet demonstrated multi-hop algorithmic reasoning surpassing conventional fine-tuning — that remains an open preregistered test (`ADCL`). (3) Distinguish index width (`4-bit`) from packed page payload (`4.000 bpw` Kraft) and total artifact bytes (`4.125 bpw` Track A).

#### Practitioner Checklist & Next Bridge
- **Audit coherent error ($\mathcal{R}_T$) before deploying quantized weight-tied loops**, and compare any multi-table scheme strictly at equal total serialized bytes against fitted tied codebooks (`TIED_FIT16`).
- **Always run an ablation gate (disabling the channel at test time) before claiming a recurrent sidecar drives task reasoning.**
- *Closing question leading into Part VI:* If repeated computation can reuse a frozen KV cache across depth passes (`+0.25%` PPL on `Qwen3.8-27B`!), **how much of the original KV cache actually needs to be stored in the first place?** Part VI delivers the complete answer — and the exact irreducible floor.

#### Sources and contributions for Chapter 18

**What we contribute.** The chapter gives an alternating two-table construction with a shared index stream, a collision example and a table-swap diagnostic. It derives a finite stopping threshold in an explicit drift model and translates two-reader compression into a width calculation and a one-channel test with gain and energy limits. The project reports comparisons against fitted tied tables and a reasoning test that missed its target.

##### Earlier and related work

- [Mostafa Dehghani et al. (2019), Universal Transformers](https://arxiv.org/abs/1807.03819). Recurrence over depth using a shared transformer transformation is established architectural work. The chapter investigates errors and reader sharing when reusing a particular fitted block.
- [Imanol Schlag, Kazuki Irie and Jürgen Schmidhuber (2021), Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). The delta-rule update in fast-weight linear attention supplies the architectural precedent for the DeltaNet side channel. The transfer and ablation results belong to the project.
- [Nux Li (2026), Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness](https://arxiv.org/abs/2609.30820). The preprint examines propagation of quantization errors under feedback and calibration on states that miss later recurrent inputs. The alternating table construction asks a narrower question.
- [Zhixiong Zhao et al. (2026), LoopQuant: Accurate and Efficient Post-Training Quantization for Looped Transformers](https://arxiv.org/abs/2610.16368). LoopQuant studies how activation distributions and quantization sensitivity vary across uses of shared weights. This is close prior work on quantization across passes.
- [Ragnar Frisch and Frederick V. Waugh (1933), Partial Time Regressions as Compared with Individual Trends](https://doi.org/10.2307/1907330). Theorem 18.1 uses the Frisch–Waugh–Lovell residualization principle. Projecting off the tied design before fitting the extra columns gives the reduction in squared error.
- [Uthaipon Tantipongpipat, Samira Samadi, Mohit Singh, Jamie H. Morgenstern and Santosh Vempala (2019), Multi-Criteria Dimensionality Reduction with Applications to Fairness](https://papers.nips.cc/paper_files/paper/2019/hash/2201611d7a08ffda97e3e8c6b667a1bc-Abstract.html). The exact two-group fair PCA result precedes 18.3. The normalized reader objectives are captured-variance criteria on two positive semidefinite matrices.
- [Junhui Shen, Aaron Davis, Ding Lu and Zhaojun Bai (2026), Fair principal component analysis via eigenvalue optimization](https://doi.org/10.1007/s10543-026-01109-9). The published version of the linked 2025 preprint gives the eigenvalue optimization approach to two-group fair PCA. Chapter 18 applies the two-criterion method to squared relative map errors.

##### Project records

- [Glimmer with a delayed sign](https://localsymmetry.github.io/hidden-information-book/records.html#glimmer-before-the-sign). The 144 paired outputs cover 24 related families. The edit uses a second expression supplied by the experimenter.

- [LocalSymmetry / Gnomon Research Series (2026), Hidden Information, public evidence register](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/docs/evidence.json). LOOP-PQ4-27B-006 records file sizes, the 64-page packing audit, KL ratios against tied rounding, and the held-out loss comparison with a fitted tied table over 24 blocks. The 17-weight witness is a separate calculation.
- [LocalSymmetry / Gnomon (2026), One-channel feasibility](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/one_channel.py). Computes the joint width, error and energy constraint for two scalar readers.

**Evidence limit.** The main paired comparison has a summary record. The geometry scan, sidecar ablations and archived map fits need separate run records for replication.

---

## Part V Practice Problems & Worked Solutions

The exercises use the methods and sources in [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#sources-and-contributions-for-chapter-15), [Chapter 16](https://localsymmetry.github.io/hidden-information-book/ch16.html#sources-and-contributions-for-chapter-16), [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#sources-and-contributions-for-chapter-17), [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#sources-and-contributions-for-chapter-18). The numerical examples and worked solutions are Gnomon teaching materials.
### *Schur Complements, Discrete Gauge Falsification, Attention Sinks, KL-Flip Margins, Paired Codebooks & Finite Horizons*

These four problems bring together continuous linear algebra (`Q.2`, `Q.3`), discrete quantization realities (`Q.DISC-A`, `Q.2-SINK`, `Q.KL-FLIP`, `Q.RD`), and looped computation (`L.4`, `U.L3`, `U.L4`).

#### Problem 5.1 (★ Computation) — Schur Complements & Compensation-Shadow Inversion

**(a) Exact 2×2 Schur Complement Reduction:** Two correlated inputs $(x_1, x_2)$ have covariance $H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$. Suppose weight $w_1$ is rounded with error $\delta_1$. Compute:
1. The uncompensated Round-To-Nearest (RTN) squared output error $H_{11}\delta_1^2$;
2. With $\delta_1=w_1-q_1$, find the optimal increment in $w_2+\Delta_2$, the surviving linear residual variance $S_1 = H_{11} - H_{12}^2 / H_{22}$, and the exact factor by which error drops!

**(b) Compensation-Shadow Inversion (`Q.2b`):** Now compare Layer A ($H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$) against an isotropic Layer B ($H_B = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$).
1. Compute $\operatorname{Tr}(H_A)$ and $\operatorname{Tr}(H_B)$: how does a naive RTN / `imatrix` bit allocator divide bits between them?
2. Compute the Schur pivots $(S_1, S_2)$ and their geometric mean $\sqrt{\det(H)} = \sqrt{S_1 S_2}$ for both layers. Assume a continuous high-rate model $v_j=c\,2^{-2b_j}$ with the same $c$ throughout, an interior optimum and freely adjustable column rates at fixed total bits. Under the optimized two-column surrogate ($2\sqrt{\det(H)}\sqrt{v_1 v_2}$), how many times larger is Layer B's error than Layer A's at equal bits, and how many **extra bits per weight** ($\frac{1}{2}\log_2(\mathrm{GM}_B / \mathrm{GM}_A)$) should Layer B receive over Layer A?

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

   At equal average rate with optimized column rates, Layer B’s modeled compensated error is $1.0000 / 0.1990 \approx \mathbf{5.03\times}$ **larger** than Layer A's! To equalize marginal distortion under GPTQ, Layer B deserves
   $$\Delta b = \frac{1}{2}\log_2\!\left(\frac{1.0000}{0.1990}\right) \approx \mathbf{+1.16\text{ extra bits/weight}}$$
   over correlated Layer A. A trace-only rule gives both layers the same budget.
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

**(b) When Equal-Index Paired Codebooks Do Nothing (`U.L3-A`):** A developer implements paired codebooks $c^A_q = \mu_q + v_q,\; c^B_q = \mu_q - v_q$ on a 2-pass loop, expecting a guaranteed win over tied quantization (`TIED_FIT16`).
1. Construct a concrete scenario where **every** weight has identical sensitivity across odd and even passes ($a_i = \frac{1}{2}$ for all $i$), and show via Theorem 18.1 (`U.L3-A`, $D_\perp^\top r = 0$) that paired codebooks yield **literally zero gain** over tied quantization!
2. Suppose instead an experiment measures $L(+v) = 1.40$ and table-swapped $L(-v) = 1.00$ (with tied $L(0) = 1.15$). Using the exact swap identity $L(1) - L(-1) = 4\langle r_0, Dv\rangle$, what sign error occurred in $v$, and what happens if you simply negate $v \mapsto -v$?

<details>
<summary><strong>Show Worked Solution (Problem 5.3)</strong></summary>

**(a) `Q.KL-FLIP` & `Q.MARGIN`:**  
1. The tie distribution averages the top two masses while leaving $p_3$ untouched: $q^\star = \left(\frac{0.55+0.43}{2}, \frac{0.55+0.43}{2}, 0.02\right) = \mathbf{(0.49, 0.49, 0.02)}$. By Theorem 17.2:
   $$D_{\mathrm{KL}}(p \| q^\star) = 0.55\ln\!\left(\frac{0.55}{0.49}\right) + 0.43\ln\!\left(\frac{0.43}{0.49}\right) \approx 0.063532 - 0.056167 = \mathbf{0.007365\text{ nats}}!$$
   The displayed distribution ties the leading answers. An arbitrarily small additional transfer from the leader to its rival gives a strict flip while staying below `0.0074` nats.
2. The teacher margin is $m = \ln(0.55 / 0.43) \approx \mathbf{0.2461\text{ nats}}$. Since $|\Delta m| \le 2\|\delta\|_\infty$, a logit perturbation of just **$\|\delta\|_\infty = m / 2 \approx \mathbf{0.1231}$** (`-0.1231` on choice 1, `+0.1231` on choice 2) closes the margin completely!

**(b) Paired Codebook Null Regime & Swap Diagnostic:**  
1. When every weight has $a_i = \frac{1}{2}$ (identical pass-1 and pass-2 Jacobians), the effective weight is $\widehat w_i = \frac{1}{2}(\mu_{q_i} + v_{q_i}) + \frac{1}{2}(\mu_{q_i} - v_{q_i}) = \mu_{q_i}$ — the differential vector $v$ cancels out of the objective identically ($D_q = 0 \implies D_\perp^\top r = 0$)! By `U.L3-A`, $L_{\mathrm{tied}}^\star - L_{\mathrm{paired}}^\star = \|P_{D_\perp} r\|^2 = \mathbf{0}$. For strict improvement the residualized differential columns must correlate with the tied residual. Non-collinearity alone is insufficient.
2. From $L(+v) - L(-v) = 1.40 - 1.00 = +0.40 = 4\langle r_0, Dv\rangle > 0$, the differential table $v$ was applied with the **wrong sign** (resonating constructively with the tied residual $r_0$ instead of cancelling it!). Simply swapping tables ($v \mapsto -v$) drops loss immediately from `1.40` (worse than tied `1.15`!) down to **`1.00`** (strictly beating tied `1.15`!).
</details>


#### Problem 5.4 (★★★★ Systems Challenge) — Coherent Resonance $\mathcal{R}_4$, 3-Weight Paired Cancellation & Finite Optimal Depth $T^\star(\sigma)$

**(a) Coherent Resonance Ratio $\mathcal{R}_4$:** Compute $\mathcal{R}_4 = \|\sum_{s=1}^4 v_s\|^2 / \sum_{s=1}^4 \|v_s\|^2$ for three 4-pass scalar perturbation trajectories:
1. Tied constructive resonance: $(+1, +1, +1, +1)$;
2. Alternating destructive cancellation: $(+1, -1, +1, -1)$;
3. Mixed resonance: $(+1, +1, -1, +1)$.

**(b) Mini 3-Weight, 2-Level Paired Witness (`U.L3-B`):** You must quantize three target weights $w = (0, 1, 5)$ using one 1-bit index per target with **two** possible values $q_i \in \{0, 1\}$, with odd-pass weights $a = (0.75, 0.25, 0.50)$ and effective weight $\widehat w_i = a_i c^A_{q_i} + (1 - a_i) c^B_{q_i}$. Assigning $q = (0, 0, 1)$:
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

> **Figure 19.1 · When can two cache slots answer as one?** With equal projected keys, a mass of 2 at value 10 and a mass of 3 at value 20 can be replaced by mass 5 at value 16. Every query in the subspace gets the same answer, even with other slots present.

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

> **[Figure 21.1 · What does a smaller value bank rule out?](https://localsymmetry.github.io/hidden-information-book/ch21.html#fig-needles)** With 32 orthogonal keys and orthonormal values, eight shared value rows leave 24 singular values in the tail. At s = 10 the lower bound on RMS error per query is about 0.8648. As s decreases toward zero, the tail shrinks continuously, although the response still has rank 32 at every positive s. At zero all queries agree.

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

#### Problem 6.1 (★ Computation) — Logit Span $R_g$, Sharp TV Stability & Cubic Log-Mass Bound

Compare two attention heads under query perturbation $\delta$:
- **Head A (Smooth Averaging):** shift-invariant logit span $R_g = 0.8$ and cross-covariance rank $\operatorname{rank}(C_g) = 5$ over `512` prefix tokens.
- **Head B (Tropical Induction Needle):** shift-invariant logit span $R_g = 24.0$.

**(a)** Compute the sharp multiplicative TV stability bound $\tanh(R_g / 4)$ (`KV.U1a+`) for both heads.  
**(b)** Assuming matched anchor mass, key mean and key covariance, and separately assuming equal spans $\widehat R_g=R_g$, compute the exact cubic log-mass error certificate $\frac{R_g^3 + \widehat R_g^3}{36\sqrt{3}}$ (`MOM.3` / `KV.U1b+`) for both heads.  
**(c)** How many virtual simplex slots $b = 1 + \operatorname{rank}(C_g)$ (`MMA.2`) does Head A require to reproduce its `512`-token group to first order, and what can the bound in (b) tell you about routing Head B?

<details>
<summary><strong>Show Worked Solution (Problem 6.1)</strong></summary>

**(a) Sharp TV Stability Bounds ($\tanh(R_g/4)$):**  
- **Head A ($R_g = 0.8$):** $\tanh(0.8 / 4) = \tanh(0.2) \approx \mathbf{0.1974}$ (tightly controlled!).
- **Head B ($R_g = 24.0$):** $\tanh(24.0 / 4) = \tanh(6.0) \approx \mathbf{0.999988}$ (vacuous — attention mass can swing 100% onto a single needle!).

**(b) Sharp Cubic Log-Mass Certificates ($\frac{2 R_g^3}{36\sqrt{3}} = \frac{R_g^3}{18\sqrt{3}}$):**  
- **Head A ($R_g = 0.8$):** $\frac{0.8^3}{18\sqrt{3}} = \frac{0.512}{31.1769} \approx \mathbf{0.01642}$ (tiny!).
- **Head B ($R_g = 24.0$):** $\frac{24^3}{18\sqrt{3}} = \frac{13{,}824}{31.1769} \approx \mathbf{443.41}$ (a **$27{,}000\times$ explosion** in log-mass uncertainty!).

**(c) Routing Verdict:**  
Head A needs **six slots** for the first-order target, an 85.3× reduction in slot count. The 0.0164 certificate also requires the conditions in (b). For example, a key covariance of rank seven cannot be matched by six slots. Head B’s bound is inconclusive. Measure the mass retained by a sparse subset before choosing a route.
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

**(a) Two passkey tests (`KV.U2b` and `KV.U2-R`)** Use $K=64$ orthogonal keys $k_i=e_i$ and queries $q_i=12e_i$. For the rank test take $V=I_{64}$ and a single fixed $b=16$ value-row readout. A vendor claims RMS Euclidean error per query below 0.10. For the separate bit test let each value vary independently over a fixed alphabet of $A=1{,}024$ symbols. Require confusion-free recovery on every assignment from the stored bits and query alone.
1. Using `KV.U2-R` (Theorem 21.1), compute $\lambda = \frac{e^s - 1}{e^s + K - 1}$ and the **Eckart–Young lower bound on RMS error** $\lambda\sqrt{\frac{K - b}{K}}$ for compressing $K = 64 \to b = 16$ slots. Can *any* 16-slot attention cache meet `< 0.10`?
2. Using `KV.U2b`, compute the absolute minimum number of bits $K \log_2 A$ required by *any* architecture (attention, recurrent, or nonlinear) to store the 64 passkeys without confusion.

**(b) Architectural Seams Audit (`KV.U1-E`):** Identify specifically how **each** of three modern Transformer design choices constrains exact key-value merging from Theorem 19.1: *(1) RoPE*, *(2) GQA*, and *(3) QK-Norm*.

<details>
<summary><strong>Show Worked Solution (Problem 6.3)</strong></summary>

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
</details>


#### Problem 6.4 (★★★★ Systems Challenge) — Full Four-Axis Packed VRAM Audit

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

Follow any term to a worked example or browse the [illustrated glossary by chapter](https://localsymmetry.github.io/hidden-information-book/glossary.html).

| Technical Term | Plain-English Translation | First Met |
|---|---|---|
| **[Fiber](https://localsymmetry.github.io/hidden-information-book/guide01.html#fiber)** $M^{-1}(y)$ | Bucket of all distinct raw realities producing the exact same summary $y$. | Ch. 1 |
| **[Quotient](https://localsymmetry.github.io/hidden-information-book/guide01.html#quotient)** $\mathcal{A}/E_M$ | The simplified world obtained by gluing every fiber into a single point. | Ch. 1, 8 |
| **[Transportation cycle](https://localsymmetry.github.io/hidden-information-book/guide02.html#transportation-cycle)** | Alternating signs on an even cycle of the row–column graph preserve every margin. A rectangle is the shortest case. | Ch. 2 |
| **[Double centering](https://localsymmetry.github.io/hidden-information-book/guide02.html#double-centering)** $P_I C P_J$ | Subtract the row and column means, then add the grand mean back once. | Ch. 2, 18 |
| **[Walsh basis](https://localsymmetry.github.io/hidden-information-book/guide04.html#walsh-basis)** $\chi_S(X)$ | Orthogonal products of binary $\pm 1$ features exposing hidden interactions (XOR, parity). | Ch. 4, 11 |
| **[Proximity-gap guarantee](https://localsymmetry.github.io/hidden-information-book/guide05.html#proximity-gap)** | Theorem separating common structured agreement from bounded random-probe false positives. | Ch. 5 |
| **[Hasse derivative](https://localsymmetry.github.io/hidden-information-book/guide05.html#hasse-derivative)** $D^{[j]}f$ | Coefficient of $T^j$ in $f(X+T)$ — agrees with $f^{(j)}/j!$ over $\mathbb{R}$, survives mod-2 arithmetic! | Ch. 5 |
| **[Saturated core](https://localsymmetry.github.io/hidden-information-book/guide06.html#saturated-core)** $S_*$ | Inclusion-maximal subset maximizing excess rows minus subspace dimension ($b(S) - \dim W(S)$). | Ch. 6 |
| **[DIP](https://localsymmetry.github.io/hidden-information-book/guide08.html#dip)** | *Dilation-Independent modulo Polynomials* — stretched copies $f(rs)$ never collapse to a polynomial. | Ch. 8 |
| **[Euler–Cauchy module](https://localsymmetry.github.io/hidden-information-book/guide08.html#euler-cauchy-module)** | Finite-dimensional stretch space spanned by power/log-power curves $s^\lambda(\log s)^k$. | Ch. 8 |
| **[Radon curvature transfer](https://localsymmetry.github.io/hidden-information-book/guide11.html#radon-curvature-transfer)** | Twice integrating by parts: $\int \phi\,d\nu_w = \int H_w(s)\phi''(s)\,ds$. | Ch. 11 |
| **[Hermite polynomials](https://localsymmetry.github.io/hidden-information-book/guide11.html#hermite-polynomials)** $\operatorname{He}_k$ | Orthogonal polynomials under the standard normal bell curve. | Ch. 11 |
| **[Riccati ODE](https://localsymmetry.github.io/hidden-information-book/guide13.html#riccati-equation)** | Matrix differential equation $\dot C = DC + CD - 2C^2$ giving independent logistic modes from isotropic initialization in the stated model. | Ch. 13 |
| **[Gauge symmetry](https://localsymmetry.github.io/hidden-information-book/guide15.html#gauge-symmetry)** | Coordinate change $(W_1, W_2) \mapsto (MW_1, W_2 M^{-1})$ preserving exact real-arithmetic output. | Ch. 15 |
| **[Hankel singular values](https://localsymmetry.github.io/hidden-information-book/guide15.html#hankel-singular-values)** $\sigma_j$ | Square roots of eigenvalues of $PQ$ — gauge-invariant importance of each internal channel. | Ch. 15 |
| **[Schur complement](https://localsymmetry.github.io/hidden-information-book/guide16.html#schur-complement)** $S_j$ | Residual variance after optimal linear prediction for centered inputs. For jointly Gaussian inputs this equals the conditional variance. In general the conditional mean may be nonlinear. | Ch. 16 |
| **[Woodbury identity](https://localsymmetry.github.io/hidden-information-book/guide17.html#woodbury-identity)** | Exact fast inverse of block-diagonal plus rank-$r$ update $(D + UU^\top)^{-1}$. | Ch. 17 |
| **[Kraft prefix code](https://localsymmetry.github.io/hidden-information-book/guide18.html#prefix-code)** | Variable-length binary code ($\sum 2^{-\ell_j} \le 1$) packing 4-bit pages at exact `4.000 bpw`. | Ch. 18 |
| **[Krylov plateau](https://localsymmetry.github.io/hidden-information-book/guide18.html#krylov-subspace)** | Step where appending further powers $CA^T$ adds no new linearly independent rows to $\mathcal{O}_T$. | Ch. 18 |
| **[Tropical limit](https://localsymmetry.github.io/hidden-information-book/guide19.html#tropical-limit)** | Regime where Softmax collapses from smooth averaging to sharp `max` needle selection. | Ch. 19 |
| **[Metric covering number](https://localsymmetry.github.io/hidden-information-book/guide21.html#covering-number)** | Minimum number of $\epsilon$-balls needed to cover all possible query-response functions. | Ch. 21 |

---

## Appendix C — Executable Pure-Python / NumPy Lab Index

Every embedded Python snippet in this book is mechanically executed during build verification (`100% PASS`, deterministic seeds, pure Python stdlib + NumPy/SciPy, `< 1s` each):

| Lab | Chapter | What It Demonstrates Live |
|---|---|---|
| **Lab A** | Ch. 1 | Automatic First-Loss Breakpoint collision finder (`{(2, 1010, 1): [0, 1]}`) |
| **Lab B** | Ch. 2 | Double-centering attribution audit (`rank(P C P, tol=1e-10)` = `0` vs `1`) |
| **Lab C** | Ch. 5 | `[18,13,3]_2` (19 1-error patterns) & `[36,13,6]_2` (667 2-error patterns) fault-tolerant probe banks |
| **Lab D** | Ch. 6 | Gaussian surplus cliff ($r = 0$ Cauchy explosion vs. $r \ge 2$ finite second moment of the amplification factor) |
| **Lab E** | Ch. 11 | 3-point activation dominance (`1.0000` peaks) & 8-row cube (`ReLU 0`, `tanh` cubic, `SwiGLU` quadratic) |
| **Lab F** | Ch. 17 | The `0.0004%` attention-sink quantization disaster (`0.9849 → 0.0004`) & trace-normalized rescue (`0.9885`) |
| **Lab G** | Ch. 18 | 17-weight 16-level equal-index paired codebook (`T=0.5, R4=3.2 → P=0.0, R4=0.0`, 9 bytes) |
| **Lab H** | Ch. 18 | Monotone $\sigma_{\min}(\mathcal{O}_T)$ yet finite optimal depth $T^\star(\sigma) \in \{20, 12, 7, 4\}$ |
| **Lab I** | Ch. 21 | Smooth `120 → 4` virtual-slot collapse (`err = 0.001461`) vs. tropical `32 → 8` needle wall (`0.8648`) |

---

## Appendix D — Evidence Badges & Honest Seams Table

### D.1 Fixed Evidence Vocabulary
- **`[PROVED]`** — Complete mathematical argument under explicit stated hypotheses.
- **`[FORMALIZED]`** — A specified mathematical step has a Lean declaration. See Appendix E for its hypotheses, the recorded checks and what remains on paper.
- **`[NUMERICALLY CHECKED]`** — Deterministic FP64 or exact integer test verified by automated script.
- **`[PREREGISTERED]`** — The study reports a plan fixed before evaluation. Check the linked plan, its date and any subsequent deviations. The badge records the study’s account of timing.
- **`[EMPIRICAL]`** — A measured outcome for a stated setup. A project result and a replication by another group carry different evidence.
- **`[COUNTEREXAMPLE]`** — Explicit construction refuting a tempting universal generalization.
- **`[FAILED GATE]`** — Prespecified success criterion NOT met — reported prominently alongside wins!
- **`[OPEN]`** — Unresolved mathematical or empirical question requiring future confirmation.

### D.2 Honest Cross-Domain Seams Table
| Property | Continuous Neural Approximation | Fault-Tolerant Coding | Randomized Structured Agreement |
|---|---|---|---|
| **State geometry** | Real vector spaces | Finite alphabets | Structured families over a specified field/domain |
| **Typical discrepancy** | Euclidean, KL, task margin | Hamming distance | Agreement or proximity event |
| **Failure mechanism** | Singular-value amplification / distortion | Intersecting corruption balls | Lack of a common structured explanation |
| **Recovery guarantee** | Usually approximate ($\varepsilon\lVert BA^\dagger\rVert_2$) | Exact ($d_T \ge 2t + s + 1$) | Probabilistic under explicit hypotheses |
| **What does NOT equate** | Singular values $\neq$ Hamming distance; small KL $\neq$ margin/coding cert; Hasse derivative $\neq$ Hessian; observable rank $\neq$ learned reasoning | — | — |

---

## Appendix E — What the Lean files establish

Use the declaration name to inspect its assumptions. A badge at a chapter opening means that at least one step in the chapter has a formal counterpart. The surrounding proof, data and implementation each need their own checks.

The book’s [Lean source](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/formal/ActivationStructure.lean) contains 26 theorem statements. The [recorded build log](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/formal/ActivationStructure_lean.log) reports axioms for 22 declarations. The counts answer different questions. The links below point to the reviewed versions. This index reports a source inspection and the existing build record. A fresh build of the whole companion archive remains outstanding.

### Recovery and measurement design

- **Chapter 1.** The general factorization and collision argument is on paper. [`Filtered.lean` · `first_detection`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/invisible-tensors/Filtered.lean#L83) treats the related case of a tensor filtration.
- **Chapter 5.** [`Signs.lean` · `decode`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean#L155) and `unique` concern a particular signed-query construction. [`Recovery.lean` · `deletion_iff_unique`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean#L299) and `four_iff_two` relate deletion and uniqueness for scalar recovery. The general distance argument and the Hasse derivative identity appear in the text.
- **Chapter 6.** [`Budget.lean` · `minimax`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Budget.lean#L425) and [`Price.lean` · `partition_price`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/legal-probes/Price.lean#L159) give combinatorial budget arguments. [`Superposition.lean` · `bank_erasure_cert_30`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Superposition.lean#L626) and the 34- and 44-row certificates concern erasure constraints. The Gaussian moment law and the 30/35/40-row experiment require separate arguments.

### Activations and learning

- **Chapters 7–11.** [`Kernels.lean` · `silu_kernel`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Kernels.lean#L119) and the sigmoid, tanh and gated results in the same file address particular families. The book file contains `silent_parity_decouple`, `origin_vanish_of_antipodal_sum`, `largest_dilation_eventually_nonzero`, `flat_dilation_contraction_zero`, `silent_gate_iff`, `pos_homog_ray_blind` and `three_point_identities`. The smoothness reduction, general ridge argument and Fourier analysis still require the written proofs.
- **Chapters 12–14.** The [pooling calculation](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/CorePool.lean) covers the multiplier step of Theorem 14.1. The learning dynamics, rank selection, cyclic error bound and intervention studies have separate evidence.

### Quantization, recurrence and attention

- **Chapters 15–17.** [`OperatorQuotientV2.lean` · `asymmetric_pa_kronecker_gptq_2d_exact_loss`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L199) addresses the quadratic identity. The same file gives a compensated risk bound, a **two-dimensional** orthogonal GMD construction and a ridge balancing identity. Global codebook behavior and end-to-end losses need empirical checks.
- **Chapter 18.** For the recurrent-depth and paired-codebook claims we rely on the printed arguments and Labs G–H. The reviewed public trees did not supply the cited recurrent-depth modules.
- **Chapters 19–21.** [`MomentMatchedAttention.lean` · `mma_virtual_slot_lower_bound`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/lean/MomentMatchedAttention.lean#L142) bounds the slot count. The subsequent simplex identities assume specified moment conditions. [`OperatorQuotientV2.lean` · `coupled_eb_gqa_elimination`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L917) treats a calibration step. The book file includes `tv_chord_bound`, `cubic_peak`, `calibration_nullspace_minimax` and `four_axis_error_composition`. Real-model outcomes remain empirical.
