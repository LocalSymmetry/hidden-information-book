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

<!-- FIG:fig01_fibers -->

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

<!-- FIG:fig02_sandwich -->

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

<!-- PROBLEM_START: 1.1 | ★ Computation | First-Loss Breakpoint & Exact Midpoint Floor -->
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

<!-- SOLUTION_START: Show Worked Solution (Problem 1.1) -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 1.2 | ★★ Whiteboard Proof | Transportation Cycles & Double-Centering Rank -->
Let $P_m := I_m - \frac{1}{m}\mathbf{1}_m\mathbf{1}_m^\top$ denote the centering projection on $\mathbb{R}^m$, and consider the two $3 \times 3$ query matrices
$$C_1 = \begin{pmatrix} 5 & 7 & 10 \\ 8 & 10 & 13 \\ 4 & 6 & 9 \end{pmatrix}, \qquad C_2 = \begin{pmatrix} 5 & 7 & 10 \\ 8 & 10 & 13 \\ 4 & 6 & 12 \end{pmatrix}.$$

**(a)** *(Whiteboard proof, $\le 6$ lines)* Prove that for any $I \times J$ matrix $C$, $P_I C P_J = 0$ **if and only if** $C$ is purely additive: $C_{ij} = \alpha_i + \beta_j$ for some $\alpha \in \mathbb{R}^I$ and $\beta \in \mathbb{R}^J$.  
**(b)** Compute $P_3 C_1 P_3$ and $P_3 C_2 P_3$ explicitly, and determine $\operatorname{rank}(P_3 C_1 P_3)$ and $\operatorname{rank}(P_3 C_2 P_3)$ (together with the nonzero singular value of $P_3 C_2 P_3$).  
**(c)** Exhibit an explicit $3 \times 3$ transportation cycle $\Delta \neq 0$ with zero row sums and zero column sums ($\Delta \mathbf{1} = 0$, $\Delta^\top \mathbf{1} = 0$) such that $\langle C_1, \Delta \rangle = 0$ while $\langle C_2, \Delta \rangle = 3 \neq 0$, demonstrating directly why marginal rollups determine $\langle C_1, W\rangle$ uniquely but fail on $\langle C_2, W\rangle$.

<!-- SOLUTION_START: Show Worked Solution (Problem 1.2) -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 1.3 | ★★★ Debugging Clinic | The Shift Paradox & Non-Gaussian Mean-Pooling Subtlety -->
A colleague claims two things: *(i) "Adding a feature that cuts clean MSE in half cannot hurt under shift as long as the feature stays positively correlated with the residual,"* and *(ii) "By Theorem 3.1, mean pooling always renders within-group differences statistically independent of the mean."* Refute **both** claims concretely:

**(a) Shifted Risk Degradation:** Suppose $Y = 2Z + \eta$ where $Z$ and $\eta$ are independent mean-zero variables with $\mathbb{E}[Z^2] = \mathbb{E}[\eta^2] = 1$. On clean training distribution $P$, we observe invariant feature $Z$ plus an extra feature $S = \eta + \xi$ ($\xi$ independent, $\mathbb{E}[\xi^2] = 1$).
1. Compute the clean MSE of the invariant predictor $f_0(Z) = 2Z$ and the full OLS predictor $f_1(Z, S) = 2Z + g(S)$.
2. Now evaluate **both** frozen predictors under a shifted test distribution $Q$ where $S = 0.2\,\eta + \xi_Q$ with $\mathbb{E}_Q[\xi_Q^2] = 1.96$ (note that $S$ is still *positively* correlated with $\eta$!). Using Theorem 3.2's exact criterion $\operatorname{MSE}_Q(f_1) - \operatorname{MSE}_Q(f_0) = \mathbb{E}_Q[g^2] - 2\mathbb{E}_Q[r_0 g]$, compute $\operatorname{MSE}_Q(f_1)$ and explain why $f_1$ loses to $f_0$.

**(b) Non-Gaussian Mean-Pooling Trap:** Let $X_1, X_2 \in \{0, 1\}$ be binary readings pooled to their mean $\bar X = (X_1 + X_2)/2$. Show that **Gaussian independence fails** ($\bar X$ deterministically reveals the magnitude $|X_1 - X_2|$!), yet prove that the signed order $T(X_1, X_2) = X_1 - X_2$ still suffers an exact fiber collision at $\bar X = \frac{1}{2}$.

<!-- SOLUTION_START: Show Worked Solution (Problem 1.3) -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 1.4 | ★★★★ Systems Challenge | Antisymmetric Temporal Binding $R_{\mathrm{ord}}$ & Typed `LEFT JOIN` Patch -->
Consider two 4-event transaction histories with identical unordered multisets of `(amount a_i, risk_flag b_i)`:

- **Sequence A** (timestamps $t = 1, 2, 3, 4$): `[(10, 0), (20, 1), (100, 0), (500, 1)]`
- **Sequence B** (exact time reversal): `[(500, 1), (100, 0), (20, 1), (10, 0)]`

Recall the antisymmetric temporal binding statistic $R_{\mathrm{ord}} := \sum_{t_i < t_j}(a_i b_j - a_j b_i)$.

**(a)** Compute $R_{\mathrm{ord}}(A)$ and $R_{\mathrm{ord}}(B)$ directly, and write the exact **$O(n)$ streaming prefix-sum algorithm** that computes $R_{\mathrm{ord}}$ in a single pass over timestamp-sorted events (verifying step-by-step that it gives the exact same value on Sequence A).  
**(b)** Prove in 3 lines that $R_{\mathrm{ord}}$ is strictly **invariant** to physical disk row order (nuisance $E_N$) while **negating** under exact time reversal ($t_i \mapsto -t_i$).  
**(c)** Suppose Sequence A's risk table is attached via a `LEFT JOIN` on `merchant_id`, where downstream analytics previously ran `COALESCE(risk_score, 0)`. Design a minimal **3-column typed projection** `(b_match, b_null_val, score_clean)` that makes all three distinct database states (`unmatched merchant`, `matched merchant with NULL score`, `matched merchant with score = 0`) mutually separable.

<!-- SOLUTION_START: Show Worked Solution (Problem 1.4) -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
