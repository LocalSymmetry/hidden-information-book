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

<!-- FIG:fig01_fibers -->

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

<!-- EXPLORE:cycles -->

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

<!-- FIG:fig02_sandwich -->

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

<!-- PROBLEM_START: 1.1 | ★ Computation | First-Loss Breakpoint & Exact Midpoint Floor -->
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

<!-- SOLUTION_START: Show Worked Solution (Problem 1.1) -->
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
For a nonnegative witness take $W$ to be the negative part of $\Delta$, so $W+\Delta$ is its positive part. Their margins agree and their query values differ by $3$. Scaling both tables scales the gap and the margins together.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 1.3 | ★★★ Debugging Clinic | The Shift Paradox & Non-Gaussian Mean-Pooling Subtlety -->
A colleague claims two things: *(i) "Adding a feature that cuts clean MSE in half cannot hurt under shift as long as the feature stays positively correlated with the residual,"* and *(ii) "By Theorem 3.1, mean pooling always renders within-group differences statistically independent of the mean."* Refute **both** claims concretely:

**(a) Shifted Risk Degradation:** Suppose $Y = 2Z + \eta$ where $Z$ and $\eta$ are independent mean-zero variables with $\mathbb{E}[Z^2] = \mathbb{E}[\eta^2] = 1$. On clean training distribution $P$, we observe invariant feature $Z$ plus an extra feature $S = \eta + \xi$ ($\xi$ centered and independent of $(Z,\eta)$, $\mathbb{E}[\xi^2] = 1$).
1. Compute the clean MSE of the invariant predictor $f_0(Z) = 2Z$ and the full OLS predictor $f_1(Z, S) = 2Z + g(S)$.
2. Now evaluate **both** frozen predictors under a shifted test distribution $Q$ preserving the joint law of $(Z,\eta)$, with $\xi_Q$ centered and independent of that pair, where $S = 0.2\,\eta + \xi_Q$ with $\mathbb{E}_Q[\xi_Q^2] = 1.96$ (note that $S$ is still *positively* correlated with $\eta$!). Using Theorem 3.2's exact criterion $\operatorname{MSE}_Q(f_1) - \operatorname{MSE}_Q(f_0) = \mathbb{E}_Q[g^2] - 2\mathbb{E}_Q[r_0 g]$, compute $\operatorname{MSE}_Q(f_1)$ and explain why $f_1$ loses to $f_0$.

**(b) Non-Gaussian Mean-Pooling Trap:** Let $X_1, X_2 \in \{0, 1\}$ be independent fair binary readings pooled to their mean $\bar X = (X_1 + X_2)/2$. Show that **Gaussian independence fails** ($\bar X$ deterministically reveals the magnitude $|X_1 - X_2|$!), yet prove that the signed order $T(X_1, X_2) = X_1 - X_2$ still suffers an exact fiber collision at $\bar X = \frac{1}{2}$.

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
**(c)** Suppose Sequence A's risk table is attached via a `LEFT JOIN` on `merchant_id`, where downstream analytics previously ran `COALESCE(risk_score, 0)`. Keeping a zero-filled numeric score and separate binary flags, design a minimal **3-column typed projection** `(b_match, b_null_val, score_clean)` that makes all three distinct database states (`unmatched merchant`, `matched merchant with NULL score`, `matched merchant with score = 0`) mutually separable.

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
