# Hidden Information
## What Data, Neural Networks, and Transformers Can and Cannot See

*LocalSymmetry · Gnomon Research Series · Second edition*

## Preface

### Why this book exists

It’s Tuesday afternoon. Your bank’s model missed an account it should have flagged. Do you change a line of SQL or retrain overnight?

Compare two accounts that need opposite decisions. If the model sees identical inputs, fix the query. Training alone can’t separate them.

We wrote this book to help you tell what a model *can’t see* from what it *hasn’t learned yet*.

## Four reading tracks

Pick the problem closest to yours. Try the example first, then read the chapters that explain it.

| Your work | A first check | Chapters |
|---|---|---|
| **Data pipelines** | [Swap two purchase amounts](#figure-fig01_fibers). Can the decision change while the SQL report stays the same? | [1–6](#chapter-1), then [13–14](#chapter-13) |
| **Neural networks** | [Advance the training clock](#figure-learning_modes). Which error shrinks slowly? Which one never moves? | [1](#chapter-1), [4](#chapter-4), then [6–14](#chapter-6) |
| **Model compression** | [Compare two ways to compress a model](#figure-fig06_attention_sink). How many right answers turned into wrong ones? | [1](#chapter-1), [6](#chapter-6), [10](#chapter-10), then [14–18](#chapter-14) |
| **Transformer memory** | [Swap two stored values](#figure-cache_swap). Which query reveals the swap? | [19–21](#chapter-19), with [1](#chapter-1), [6](#chapter-6) and [15](#chapter-15) for background |

## How to use this book

**At work**, start with a chapter’s opening example. Predict what will change in the figure, then try the test on two cases of your own. Read the proof to see which assumptions matter.

**For a course**, start with [Chapter 1](#chapter-1) and work with a pencil. Each chapter has an [illustrated guide](../docs/glossary.html) with a question and a worked answer. Each part ends with four problems and their solutions.

**What you’ll need.** If you work in data science, applied statistics or machine learning, you probably use the math already. Matrix products, derivatives, means and variances are enough to start. [Appendix A](#section-appendix-a-four-calculations-used-throughout-the-book) reviews four calculations. [Appendix C](#section-appendix-c-nine-python-labs) lists the nine Python labs.

**Check the evidence.** A [theorem](#theorems) gives a guarantee under stated assumptions. An [experiment](#measurements) reports what happened in a particular test. See the [failed predictions](#failed-predictions), [source notes](#sources) and [related books](#section-books-to-read-alongside-this-one).

### Who made this book

Two AI models, **Astra** and **Gemini Neon**, did the bulk of the work. They worked through **Gnomon**, an AI mathematics system derived from [Lofn](https://lofn.ai/), an AI composer and visual artist. One person, a PhD mathematician and director of data science, developed Gnomon, supplied the intuition and reviewed the results. In these pages “we” means that person and the two models.

**Claude**, a third AI model, read the chapters of the second edition as an editor and tested four of the theorems numerically.

Responsibility for any errors rests with the human. No one outside the project has refereed the proofs yet.

## What can you afford to forget?

A data scientist summarizes a million purchases. An engineer compresses a Transformer’s memory to fit on a GPU. What each can safely discard depends on the next question.

A river gauge records the depth in feet at noon and at dusk. Your database keeps the daily mean. A colleague asks for a list of days when the river rose.

Read one column at a time, starting on the left. When can you answer?

| Day | Mean | Rose? | Noon to dusk |
|---|---:|---|---|
| Monday | 4 | Yes | 2 to 6 |
| Tuesday | 4 | No | 6 to 2 |

Both means are four feet. **One extra bit** settles the question. Record *yes* if the water was higher at dusk and *no* otherwise.

Now your colleague asks *how far* the river rose. You’ll need the change in feet. Subtract noon from dusk to get +4 on Monday and −4 on Tuesday.

The mean and the change let you recover both readings. On Monday, add half the change to the mean to get 6 feet at dusk. Subtract it to get 2 feet at noon. Try it for Tuesday.

[Chapter 1](#figure-river_table) compares six reports. In [Chapter 20](#figure-cache_swap) a Transformer stores 2 and 6. What if a query gives the second number three times the weight of the first?

## Five questions to take back to work

1. **What answer do you need?** Can you get it from the original records?
2. **Where is the difference lost?** When do cases that need different answers first look alike?
3. **How much error can you tolerate?** Round the inputs. Can you still tell the cases apart?
4. **Does the model use the difference?** Change just that detail and watch the decision.
5. **How little can you keep?** List the questions a smaller report must still answer.

One pair with identical inputs and different required answers rules out exact recovery. Finding no such pair in a sample leaves the question open.

## Table of Contents

### Part I · When Your Data Contains an Answer Your Model Cannot See

- [1. Where Information First Disappears](#chapter-1)
- [2. When Tables Lie Without Containing a Single Wrong Number](#chapter-2)
- [3. Why Timing Is Information](#chapter-3)
- [Practice problems and worked solutions](#practice-i)

### Part II · Enough Information Is Not the Same as Reliable Information

- [4. Bits, Surprise, and Invisible Interactions](#chapter-4)
- [5. Can You Trust Your Measurements?](#chapter-5)
- [6. Why Some Recoverable Answers Are Practically Unrecoverable](#chapter-6)
- [Practice problems and worked solutions](#practice-ii)

### Part III · Why Neural Activations See Different Shapes

- [7. ReLU, Sigmoid, and the Shapes They Can Detect](#chapter-7)
- [8. A General Theory of What an Activation Can See](#chapter-8)
- [9. What Biases and Gates Change](#chapter-9)
- [10. Why a Tiny Direction Can Dominate a Network](#chapter-10)
- [11. Curvature, Frequencies, and Hidden Interactions](#chapter-11)
- [Practice problems and worked solutions](#practice-iii)

### Part IV · How Neural Networks Learn Hidden Information

- [12. What Neural Networks Learn First](#chapter-12)
- [13. When Learning One Pattern Prevents Learning Another](#chapter-13)
- [14. How to Know Whether a Hidden Signal Is Real](#chapter-14)
- [Practice problems and worked solutions](#practice-iv)

### Part V · How to Change a Neural Network Without Losing What Matters

- [15. Different Parameters, the Same Computation](#chapter-15)
- [16. Quantization Is a Discrete Decision Problem](#chapter-16)
- [17. The Token That Was Almost Invisible](#chapter-17)
- [18. When a Transformer Thinks Twice](#chapter-18)
- [Practice problems and worked solutions](#practice-v)

### Part VI · Why Transformer KV Caches Can Be Much Smaller

- [19. Attention Is a Reverse Measurement System](#chapter-19)
- [20. What a Transformer Actually Needs to Remember](#chapter-20)
- [21. The Limit: What No Compression Method Can Remove](#chapter-21)
- [Practice problems and worked solutions](#practice-vi)

### Reference

- [Appendix](#appendix)
- [Sources and contributions](#sources)
- [Theorems and proof checks](#theorems)
- [Experiments and measurements](#measurements)
- [Failed predictions and counterexamples](#failed-predictions)

---

# Part I · When Your Data Contains an Answer Your Model Cannot See

A bank keeps the amount of each purchase and the risk rating of each merchant. It can lose the link between them in one line of SQL. Which questions can the bank still answer, and how much must it keep to answer the rest?

---

<a id="chapter-1"></a>

## Chapter 1 · Where Information First Disappears
### *Fibers, exact recovery and the first-loss breakpoint*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-1)

A customer made two purchases this week, spent \$1,010 in all and paid a high-risk merchant once. The bank reviews any account with at least \$500 in high-risk spending. Should it review this one?

Try to write down two histories that fit the report and give opposite answers.

<a id="figure-fig01_fibers"></a>

**[Figure 1.1 · Which purchase went to the high-risk merchant?](../docs/ch01.html#fig-fig01_fibers)**

![Which purchase went to the high-risk merchant?](figures/fig01_fibers.png)

Both banks report one high-risk purchase out of two and \$1,010 in all. Sum high-risk spending during the rollup and the records separate again. Bank A gives \$1,000 and Bank B gives \$10.

Bank A recorded \$1,000 at the high-risk merchant and \$10 at the grocery store. Bank B recorded the same prices with the merchants exchanged. Only A flags its customer for review. Whether either purchase was fraudulent is a different question.

Both banks use this query on one week of transactions with known amounts and merchant tiers.

```sql
SELECT customer_id,
       COUNT(*) AS n_txns,
       SUM(amount) AS total_amount,
       SUM(CASE WHEN merchant_tier = 'high_risk' THEN 1 ELSE 0 END) AS n_high_risk
FROM transactions
GROUP BY customer_id;
```

The customer ID locates the account. The classifier receives just the three numbers `(2, 1010, 1)`. A fixed rule must make the same decision twice. If the examples are equally likely, its accuracy is 50%. If A occurs nine times as often as B, always flagging gives 90% accuracy. In either population the report still leaves a question unanswered.

#### Which questions does a total settle?

Write $h$ for the amount spent at the high-risk merchant and $s$ for the other amount. Hold the two counts fixed. The measurement $M(h,s)=h+s$ places both accounts on the line $h+s=1010$. You can move along that line by adding a dollar to $h$ and subtracting a dollar from $s$.

| Question | Bank A | Bank B | Can we tell from the report? |
|---|---:|---:|---|
| How much per purchase on average? | 505 | 505 | Yes, divide the total by two. |
| Did high-risk spending reach 500? | Yes | No | No, the line crosses $h=500$. |
| How much was the larger purchase? | 1,000 | 1,000 | No, try $(505,505)$. |

The last row shows why agreement on two examples can mislead us. One conflicting pair proves failure. To establish recovery we must account for *every* pair that could have produced the same report.

<a id="section-fibers-and-determinacy"></a>

#### Fibers and determinacy

Let $\mathcal A$ be the set of admissible states. A state might be the two amounts above or an entire transaction history. The measurement $M:\mathcal A\to\mathcal Y$ produces a report. The target $T:\mathcal A\to\mathcal Z$ gives the answer we want.

The **fiber** over report $y$ consists of all states that could have produced it.
$$M^{-1}(y)=\{x\in\mathcal A:M(x)=y\}.$$
If purchases must be positive whole numbers of dollars, our fiber consists of 1,009 points on the line, one for each $h=1,\ldots,1009$. A constraint on the purchases can shorten that list.

**How many bits would you add?** For this report, an auditor who wants the exact value of $h$ needs to distinguish all 1,009 possibilities. A fixed-width field takes at least ten bits since $2^9<1009\le 2^{10}$. Storing $h$ in binary works. If the bank only asks whether $h\ge 500$, a single bit works. We need that bit because both answers occur on the line.

Write $E_M$ for the set of pairs $(x,x')$ with equal measurements and $E_T$ for the pairs with equal targets. Treating the members of each nonempty fiber as one object gives the **quotient** $\mathcal A/E_M$. There is one such object per report that can actually occur. The question of **determinacy** is whether each of these objects has a single answer.

<a id="theorem-1-1"></a>

> **Theorem 1.1 (Exact recovery and an error bound, `U.1-R` and `U.2-R`).** Suppose $\mathcal Z$ is nonempty.
>
> **(1)** A decoder $D:\mathcal Y\to\mathcal Z$ with $D(M(x))=T(x)$ for all $x\in\mathcal A$ exists exactly when
> $$M(x)=M(x')\ \Longrightarrow\ T(x)=T(x').$$
> In terms of the two relations, $E_M\subseteq E_T$.
>
> **(2)** Let $\mathcal B(x)$ be the set of possible readings from $x$, and let $d$ be a metric on the answers. Write $e(x,z)=d(D(z),T(x))$ for the error at reading $z$. Suppose $x,x'$ have answers a distance $\Delta=d(T(x),T(x'))$ apart. If $z\in\mathcal B(x)\cap\mathcal B(x')$, every decoder satisfies
> $$\max\{e(x,z),e(x',z)\}\ \ge\ \Delta/2.$$
> The same lower bound applies to the worst error over all states and their possible readings.

*Proof.* Equal reports give equal decoder outputs. Conversely, when the target is constant on every fiber, assign each attainable report its fiber’s common answer. Assign any answer to the unused reports. This defines $D$ and proves the first statement.

For the second statement, the triangle inequality gives $e(x,z)+e(x',z)\ge\Delta$. The larger error is at least half the distance between the answers. $\square$

When $\mathcal B(x)=\{M(x)\}$, a shared reading is an ordinary collision. Noise can make even two distinct reports overlap. Suppose two amounts, 498 and 502, can each be reported with an error of up to 2. At a reading of 500, any estimate of the amount misses by at least 2 in one case. The midpoint attains that bound. A yes-or-no decision about the 500 threshold must be wrong in one case. With distance 1 between the two decisions, the theorem gives a valid but weaker bound of $1/2$.

**Can a third answer raise the minimum error?** Suppose three states give the same report. Their targets are the vertices of an equilateral triangle on the unit circle. Each pair is $\sqrt3$ apart. Can one prediction in the plane come within $\sqrt3/2$ of all three?

<details>
<summary><strong>Find the best point in the plane</strong></summary>

Let $v_1,v_2,v_3$ be the three vertices. Their sum is zero and each has length one. Expand the squared distances from a prediction $u$ and average them. The three cross terms cancel.
$$\tfrac13\sum_{i=1}^3\|u-v_i\|^2=1+\|u\|^2.$$
At least one squared distance is at least 1. Predicting the center makes all three distances 1. The best worst-case error is therefore $1$, larger than the bound from any pair. The same triangle appears in [Figure 7.3](#figure-geometry).

</details>

**What if two reports are merely close?** Suppose the reports are $\delta$ apart and the answers are $\Delta$ apart. If a decoder is $K$-Lipschitz, its two predictions are at most $K\delta$ apart. By the triangle inequality the errors at the two ends must cover the remaining distance. The larger error is at least
$$\tfrac12\max\{0,\Delta-K\delta\}.$$
With exact readings and no restriction on the decoder, even a tiny nonzero gap can be enough. [Theorem 6.1](#theorem-6-1) (`U.2-L`) works out the price of measurement error in a linear model.

#### What should the river gauge keep?

Return to the gauge in the preface. Put the noon reading $x$ on the horizontal axis and the dusk reading $y$ on the vertical axis. Both can take any value from 0 to 8 feet. Monday is the point $(2,6)$.

Suppose the gauge keeps the mean $m=(x+y)/2$. Sketch the days with the same report as Monday. Now imagine it also records whether the water rose. How much of your sketch can you erase?

In the table, **change** means $y-x$ and **high** means the maximum of the two readings. The last row keeps $m$ and the weighted mean $w=(x+3y)/4$.

<a id="figure-river_table"></a>

**[Figure 1.2 · Which questions can the gauge answer?](../docs/ch01.html#fig-river_table)**

![Monday has noon and dusk readings (2, 6). Each drawing shows all days matching one report, with noon on the horizontal axis and dusk on the vertical axis. A check means that this question has an answer for every possible report.](figures/river_table.png)

The mean keeps a whole line of possible days. Adding one bit can cut it in half. A second average with different weights picks out a single point.

<details>
<summary>Read the table as text</summary>

Monday has noon and dusk readings (2, 6). Each drawing shows all days matching one report, with noon on the horizontal axis and dusk on the vertical axis. A check means that this question has an answer for every possible report.

| Report | Mean | Rise? | Size | High | Dusk |
|---|---:|---:|---:|---:|---:|
| Mean | Yes | No | No | No | No |
| Change | No | Yes | Yes | No | No |
| High | No | No | No | Yes | No |
| Low, high | Yes | No | Yes | Yes | No |
| Mean, rise? | Yes | Yes | No | No | No |
| Two means | Yes | Yes | Yes | Yes | Yes |

- **Mean of the readings.** The days that match Monday form a descending line segment.
- **Signed change.** The days that match Monday form a rising line segment.
- **Higher reading.** The days that match Monday form two segments meeting at (6, 6).
- **Both readings in increasing order.** The days that match Monday form two points reflected across the diagonal.
- **Mean and whether the water rose.** The days that match Monday form the upper half of a segment, excluding (4, 4).
- **Ordinary and weighted means.** The days that match Monday form the intersection of the two lines.

</details>

The two lines in the last row meet at one point. Given $m$ and $w$, how do you find the coordinates of that point?

<details>
<summary><strong>Recover the readings and check the other five rows</strong></summary>

Subtract the two equations to get $w-m=(y-x)/4$. The dusk reading is the mean plus half the change. The noon reading is the mean minus half the change. Thus
$$x=3m-2w,\qquad y=2w-m.$$
For Monday, $m=4$ and $w=5$ give $(2,6)$.

Each pair below rules out one or more recoveries. In every row the first day is Monday.

| What the gauge kept | Another day that fits | What changed? |
|---|---|---|
| Mean | $(6,2)$ or $(4,4)$ | The reversal changes the direction and dusk reading. The flat day changes the size and high reading. |
| Change | $(1,5)$ | The mean, high and dusk readings all fall by one. |
| High | $(6,4)$ | The mean rises, the direction reverses, the size shrinks and the dusk reading falls. |
| Low and high | $(6,2)$ | Only the order changes. That decides the rise and the dusk reading. |
| Mean and whether the water rose | $(3,5)$ | Size, high and dusk all change. |

For the positive entries, the signed change gives its sign and absolute value. From the low and high readings, take the average for the mean and subtract low from high for the size. For the remaining checks you can read the answer directly from the report.

</details>

The open circle at $(4,4)$ matters. That day has the right mean, but the two readings were equal. What if the extra bit recorded whether the dusk reading was *at least* as high as the noon reading? Which row of the drawing would you change?

<details>
<summary><strong>Move one endpoint</strong></summary>

Include $(4,4)$ in the upper half of the line $x+y=8$ when the extra bit records $y\ge x$. With the original bit, that point belongs to the same group as $(6,2)$. The new question has opposite answers on those two days.

</details>

#### A test using the nullspace

For linear measurements $M(x)=Ax$ and linear targets $T(x)=Bx$, subtract one state from the other. Equal reports mean $A(x-x')=0$. Recovery requires $B(x-x')=0$ for all such differences. With $\mathcal A-\mathcal A=\{x-x':x,x'\in\mathcal A\}$ the test is
$$(\mathcal A-\mathcal A)\cap\ker A\ \subseteq\ \ker B.$$
On the full vector space this reduces to $\ker A\subseteq\ker B$. For the bank, $A=(1,1)$ misses every multiple of $(1,-1)^\top$. The average $B=(1/2,1/2)$ also vanishes on that direction. High-risk spending $B=(1,0)$ changes along it.

What if a contract requires $s=10$ for every admissible transaction pair? Does the total now determine $h$? What happened to the nullspace?

<details>
<summary><strong>Check the allowed differences</strong></summary>

The decoder is $h=M(h,s)-10$. The matrix $A$ still has the same nullspace. Every admissible difference now has the form $(u,0)$ and the only such vector in $\ker A$ is zero. Checking $\ker A$ alone would have ruled out a valid decoder.

</details>

#### At what stage did the answer disappear?

A pipeline applies a sequence of operations $M_1,\ldots,M_L$. Let $F_i=M_i\circ\cdots\circ M_1$ be the full computation up to stage $i$ and let $F_0$ be the identity. If each operation receives only the preceding output, then
$$E_{F_0}\subseteq E_{F_1}\subseteq\cdots\subseteq E_{F_L}.$$
Each inclusion follows by applying the same deterministic operation to equal inputs.

<a id="theorem-1-2"></a>

> **Theorem 1.2 (First-loss breakpoint).** If the raw data determine $T$ and the final report does not, there is a first stage
> $$i_*=\min\{i:E_{F_i}\nsubseteq E_T\}.$$
> At that stage, $M_{i_*}$ merges two reachable inputs $U,U'$ that previously determined different answers.

*Proof.* Take a conflicting pair $x,x'$ for $F_{i_*}$. The previous report still determines $T$, so $U=F_{i_*-1}(x)$ and $U'=F_{i_*-1}(x')$ are distinct. Their outputs under $M_{i_*}$ agree by construction. $\square$

To find the first-loss breakpoint on a finite dataset, group records by the **entire** output at each stage. Look for a group with two different targets. Tracing just one conflicting pair backward gives the first merger of that pair. A different pair may have merged earlier. A later step that looks up the original transactions has another input, so the chain of inclusions need no longer hold.

#### Repair the report and test it

Add this expression to the `SELECT` list while each purchase still carries its merchant tier.

```sql
SUM(CASE WHEN merchant_tier = 'high_risk' THEN amount ELSE 0 END) AS high_risk_amount
```

The review rule now compares the new column with 500. Putting `MAX(amount)` in its place would give 1,000 in both cases. Try that substitution in the last assertion below.

<a id="lab-a"></a>

```python
from collections import defaultdict

# Each pair gives the amount and a flag for a high-risk merchant.
accounts = {
    "A": [(1000, 1), (10, 0)],
    "B": [(10, 1), (1000, 0)],
}

def collisions(extra):
    answers = defaultdict(set)
    for rows in accounts.values():
        total = sum(a for a, risk in rows)
        count = sum(risk for a, risk in rows)
        risky = sum(a for a, risk in rows if risk)
        report = (len(rows), total, count) + extra(rows)
        answers[report].add(int(risky >= 500))
    return {k: sorted(v) for k, v in answers.items() if len(v) > 1}

before = collisions(lambda rows: ())
print("Impure feature buckets:", before)
assert before == {(2, 1010, 1): [0, 1]}
assert collisions(lambda rows: (sum(a * risk for a, risk in rows),)) == {}
```

The program finds `{(2, 1010, 1): [0, 1]}` before the repair. The last assertion checks two histories. The SQL expression explains why the repair works for any number of purchases in a group. It computes exactly the quantity the bank compares with 500.

Two cautions matter on a real dataset. Conflicting labels may reflect mistakes in the labels themselves. And a continuous feature vector may happen to be unique on every sampled row. In that case try constructing a pair by hand, as we did by exchanging the two merchant tiers. Chapter 2 shows how to make such swaps while preserving every total in a table.

<a id="section-sources-and-contributions-for-chapter-1"></a>

#### Sources and contributions for Chapter 1

**What we contribute.** We trace the bank’s conflicting summaries to one operation and show how to repair the report for every history covered by the review rule.

##### Earlier and related work

- [Cornell Math 4330, Universal Mapping Properties](https://pi.math.cornell.edu/~kassabov/math4330.fall19/cornell-only/Universal.pdf#page=2) (course access). Theorem 1 gives the quotient property behind Theorem 1.1(1). The [Lean Language Reference on quotients](https://lean-lang.org/doc/reference/latest/The-Type-System/Quotients/#Quotient___lift) states the same construction in terms of functions that respect an equivalence relation. Here the quotient corresponds to the attainable reports. The decoder is unique on those reports.
- [Traub and Woźniakowski (1992), Perspectives on Information-Based Complexity](https://arxiv.org/html/math/9201269v1#C0.Sx3). Section 3 takes the radius of the set of possible answers after a measurement. Two answers a distance $\Delta$ apart force that radius to be at least $\Delta/2$, as in Theorem 1.1(2).
- [Bsmpx (2026), What Information Must Be Kept?](https://zenodo.org/records/23933793). Equations (8) and (9) count the extra symbols needed to reconstruct every state on a finite support. Our ten-bit field distinguishes all states on one line. The review flag only distinguishes the two decisions.
- [Stéphane Grumbach and Leonardo Tininini (2003), On the Content of Materialized Aggregate Views](https://www.sciencedirect.com/science/article/pii/S0022000002000338). Their notion of subsumption asks whether materialized views contain enough information to answer a query. The bank rollup is a counterexample to subsumption.
- [Alan Nash, Luc Segoufin and Victor Vianu (2010), Views and Queries: Determinacy and Rewriting](https://www.di.ens.fr/~segoufin/Papers/Mypapers/views.pdf). Section 1 states the same equal-views-imply-equal-answers criterion as U.1-R for databases. Expressibility of a rewriting in a particular language is a further question.
- [David N. C. Tse, Munther A. Dahleh and John N. Tsitsiklis (1993), Optimal Asymptotic Identification Under Bounded Disturbances](https://www.mit.edu/~jnt/Papers/J043-93-tse-ident.pdf#page=4). Section III uses the classical radius-of-information bound by half the diameter under bounded disturbances. Theorem 1.1(2) applies its two-point triangle-inequality argument to overlapping observation sets. Problem 1.1 attains the bound on the real line.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L47-L56). Section 1.1 already names the First-Loss Breakpoint and gives its reachable-state witness. This is a source within the project.

---

<a id="chapter-2"></a>

## Chapter 2 · When Tables Lie Without Containing a Single Wrong Number
### *Join fanout, missing values and transportation cycles*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-2)

Customer 107 placed three orders of \$100 each and filed four support tickets. Before running the query, predict the revenue and ticket count it will report. Assume one row per order, one row per ticket and a non-null ID for each ticket.

```sql
SELECT o.customer_id, SUM(o.revenue) AS rev, COUNT(t.ticket_id) AS tickets
FROM orders o
LEFT JOIN support_tickets t ON o.customer_id = t.customer_id
GROUP BY o.customer_id;
```

The join pairs each order with all four tickets. That makes 12 rows, so the query reports \$1,200 and 12 tickets. This repetition of rows is **join fanout**. A customer ID identifies a customer. It can occur many times on both sides of this join.

#### What should one row represent?

If we need a row per purchasing customer, first make each side return at most one row per customer.

```sql
WITH sales AS (
    SELECT customer_id, SUM(revenue) AS rev
    FROM orders
    GROUP BY customer_id
), tickets AS (
    SELECT customer_id, COUNT(*) AS n
    FROM support_tickets
    GROUP BY customer_id
)
SELECT s.customer_id, s.rev, COALESCE(t.n, 0) AS tickets
FROM sales s
LEFT JOIN tickets t ON s.customer_id = t.customer_id;
```

Now customer 107 contributes \$300 and four tickets. The sales table determines which customers appear. To include customers with no orders, start from a table of customers and join both summaries to it.

| Calculation for customer 107 | Revenue | Why |
|---|---:|---|
| Sum after joining | \$1,200 | Each order appears four times. |
| `SUM(DISTINCT o.revenue)` | \$100 | All three orders cost the same. |
| Sum orders before joining | \$300 | Each order appears once. |

In this query a missing row in the ticket summary means there are no tickets, assuming the table is complete and customer IDs are present. `COUNT(*)` always returns a number for an existing group. That is why replacing the missing count with zero works here.

#### When does a zero mean three things?

Suppose instead that we look up a merchant’s risk score. An unmatched purchase, a merchant with an unknown score and a merchant with score zero all produce zero under [`COALESCE(score, 0)`](https://www.postgresql.org/docs/18/functions-conditional.html#FUNCTIONS-COALESCE-NVL-IFNULL). Before filling in the zeros, use a non-null key from the merchant table to flag a match. Set a second flag only when a matched merchant has an unknown score.

| Row | Score | Match | Missing | Filled |
|---|---|---:|---:|---:|
| Absent | `NULL` | 0 | 0 | 0 |
| Present | `NULL` | 1 | 1 | 0 |
| Present | 0 | 1 | 0 | 0 |

The first flag separates the first two cases. The second separates the last two. A single binary flag cannot distinguish all three when the filled score agrees. Two bits suffice, or use a single category with three values. Problem 1.4 asks for the SQL expressions.

#### Which links disappeared?

Summing each side separately worked for customer revenue and ticket counts. For a question about *which order led to which ticket*, even correct totals may be insufficient. In Chapter 1 the bank faced the same problem with prices and merchant tiers.

Take two prices as rows and two tiers as columns. Write $X_{ij}$ for the number of purchases at price $i$ from tier $j$. The row and column totals are the **margins**. Suppose each price and each tier occurs once. Then either table fits.
$$X_1=\begin{pmatrix}1&0\\0&1\end{pmatrix},\qquad X_2=\begin{pmatrix}0&1\\1&0\end{pmatrix}.$$
For prices $a=(1000,10)^\top$ and high-risk indicators $b=(1,0)^\top$, spending at high-risk merchants is
$$a^\top Xb=\sum_{i,j}a_i b_j X_{ij}.$$
It equals 1,000 in $X_1$ and 10 in $X_2$. Subtract the tables to see the change the margins miss.
$$Z=X_1-X_2=\begin{pmatrix}+1&-1\\-1&+1\end{pmatrix}.$$
The plus and minus signs alternate around a rectangle. Each row and column gains one and loses one, so this **transportation cycle** leaves all four margins fixed.

Collecting terms shows why the swap matters only when both weights vary.
$$a^\top Z b=(a_1-a_2)(b_1-b_2).$$
Now give both sides the weights $(100,1)^\top$. Moving from $X_2$ to $X_1$ changes the product sum from 200 to 10,001. How much will the sum of $a_i+b_j$ over all links change? Try a table with ten links in each row and ten in each column.

<a id="figure-cycles"></a>

**[Figure 2.1 · Which query survives the rollup?](../docs/ch02.html#fig-cycles)**

![Which query survives the rollup?](figures/cycles.png)

Start with a 2 × 2 table with 10 in each off-diagonal cell and 0 elsewhere. The weights on each axis are 100 and 1. Move one count from each off-diagonal cell to the diagonal cell in its row. Every row and column still sums to 10. The additive query stays at 2,020, while the product rises from 2,000 to 11,801. Repeat the move nine more times and the product reaches 100,010.

The additive sum counts each row weight ten times and each column weight ten times. It must be $10(100+1)+10(100+1)=2020$, however the links are paired.

#### Which queries can we answer from the margins?

A linear query on an $I\times J$ table assigns a weight $C_{ij}$ to every cell and returns $\langle C,X\rangle=\sum_{i,j}C_{ij}X_{ij}$. Let $r_i$ and $c_j$ be the row and column sums. When $C_{ij}=\alpha_i+\beta_j$ the answer follows directly.
$$\langle C,X\rangle=\sum_i\alpha_i r_i+\sum_j\beta_j c_j.$$

For a general weight matrix there are two questions. Is the answer already determined on the allowed tables? If we can save extra weighted sums of the form $a^\top Xb$ before discarding the table, how many do we need? The answer to the second question depends on which tables are possible.

We will use a matrix that subtracts the mean of a vector from each of its entries. With $I_m$ the identity and $\mathbf1_m$ the vector of $m$ ones, this centering matrix is
$$P_m=I_m-\tfrac1m\mathbf1_m\mathbf1_m^\top.$$

<a id="theorem-2-1"></a>

> **Theorem 2.1 (Transportation cycles and minimum binding rank).** Fix the margins of an integer table subject only to interval bounds on individual cells. Call an alternating cycle feasible if adding and subtracting one around it takes some allowed table to another allowed table. The margins determine $\langle C,X\rangle$ exactly when $\langle C,Z\rangle=0$ for every feasible cycle $Z$. If a switch on every rectangle is feasible, this is equivalent to $C_{ij}=\alpha_i+\beta_j$.
>
> On the separate domain of unrestricted real tables, suppose we retain the margins and may choose fixed additional measurements $a^\top Xb$. The minimum number needed to determine the same query is
> $$r_{\min}=\operatorname{rank}(P_I C P_J).$$

*Proof for counts.* A feasible move that changes the query gives two tables in one fiber with different answers. For the converse take any two feasible tables $X$ and $X'$ with the same margins. How can we get from $X$ to $X'$?

Give each row and column a vertex. For each unit we must add to cell $(i,j)$, draw an arrow from row $i$ to column $j$. For each unit we must remove, draw the reverse arrow. Every vertex has as many arrows entering as leaving because the margins agree. Follow arrows until a vertex repeats. The closed section gives an alternating cycle. Remove its arrows and continue until none remain.

Each move changes entries toward their final values, so they stay within bounds. If the query stays constant on each move, it agrees at the endpoints. Finally, when every rectangle can be tested, use the rectangle with rows $1,i$ and columns $1,j$. The zero-change condition gives
$$C_{ij}=C_{i1}+C_{1j}-C_{11},$$
which has the required additive form. $\square$

**Can a rectangle test miss a change?** Suppose diagonal cells of a $3\times3$ count table are forbidden and all six margins equal one. Is $X_{12}$ determined?

<details>
<summary><strong>Find the longer cycle</strong></summary>

Any two rows have just one allowed column in common. There are no allowed rectangles. Yet we can place the three ones at $(1,2),(2,3),(3,1)$ or at $(1,3),(2,1),(3,2)$. Their difference has six alternating entries and changes $X_{12}$ by one. Testing only rectangles would miss this pair.

</details>

#### Counting extra measurements by double centering

For each cell of $C$, subtract its row mean and its column mean, then add the grand mean once. In matrix form this **double centering** gives $C_0=P_I C P_J$. The weights we removed have the form $\alpha_i+\beta_j$, so the margins give their contribution. For the product query $C=ab^\top$ the remaining weights are
$$C_0=(P_Ia)(P_Jb)^\top.$$
The rank is one if both weight vectors vary, zero if either is constant.

*Proof of the real-table claim.* A rank-$r$ matrix is a sum of $r$ outer products. Factor $C_0=\sum_{k=1}^r a_k b_k^\top$. Measure each $a_k^\top X b_k$, add the results and include the known additive part. This proves sufficiency.

For necessity, list the entries of $X$ as a vector. Each retained measurement, including each margin, is one row of a linear map. By Theorem 1.1, the vector of query weights must be perpendicular to the nullspace of that map. It therefore lies in the row space, even if the decoder may be nonlinear. Write the rows as matrices again. Double centering sends all margin weights to zero and each extra weight $ab^\top$ to a matrix of rank at most one. A sum of $k$ such matrices has rank at most $k$. Thus $k\ge r$. $\square$

#### What changes on a finite set?

Take $C=I_3$. The query is the diagonal sum, and $P_3 I_3 P_3=P_3$ has rank two. For unrestricted real tables we need two additional measurements. Now restrict $X$ to the six permutation matrices, with one 1 in each row and column and all other entries zero. One measurement can identify the *whole* table.
$$s=(1,3,9)\,X\,(0,1,2)^\top.$$
Each row selects a digit, and the three digits of $s$ in base three tell us which column each row selected. For example, $s=7=1+3\cdot2+9\cdot0$ places the ones in columns 2, 3 and 1, respectively. The diagonal sum is zero. The margins alone cannot distinguish this table from the identity, whose diagonal sum is three. The one-measurement solution uses discrete inputs and enough precision to read each digit.

A schema constraint can even make an extra measurement unnecessary. Suppose two named rows have nonnegative integer values $y_1,y_2$ with sum 2. A **functional dependency** from group ID to value forces $y_1=y_2$ within the group. Of $(0,2),(1,1),(2,0)$, only $(1,1)$ remains. We still needed the total to learn the common value.

#### How much can we read from a numerical rank?

Compute the centered rank for a sum and a product of the same two attributes.

<a id="lab-b"></a>

```python
import numpy as np

a = np.array([100.0, 1.0, 20.0])
b = np.array([100.0, 1.0, 5.0])
C_prod = np.outer(a, b)
C_add = a[:, None] + b[None, :]

P = np.eye(3) - np.ones((3, 3)) / 3.0
for name, C, expected in [("Sum", C_add, 0), ("Product", C_prod, 1)]:
    centered = P @ C @ P
    rank = np.linalg.matrix_rank(centered, tol=1e-10)
    print(name, "norm", f"{np.linalg.norm(centered):.2e}", "rank", rank)
    assert rank == expected
```

The sum gives rank 0. Its computed norm can be around $10^{-14}$ because one third rounds in binary arithmetic. The product gives rank 1 and a norm of about $5.89\times10^3$. The tolerance $10^{-10}$ separates roundoff from the interaction at this scale. Rescaling the entries may require a different tolerance. Problem 1.2 gives a calculation with fractions that avoids this choice.

<a id="section-can-one-bias-per-key-work-for-every-query"></a>

#### Can one bias per key work for every query?

The same four-cell test has an application to [attention in Chapter 19](#chapter-19). Put queries in rows and keys in columns. Suppose we want to change the scores in each row by the amounts in a matrix $D$. Can we get the desired attention weights by storing just one adjustment per column? Compare
$$D=\begin{pmatrix}1&2\\3&4\end{pmatrix},\qquad D'=\begin{pmatrix}1&2\\3&8\end{pmatrix}.$$
The row differences between columns are 1 and 1 in the first table, 1 and 5 in the second.

<details>
<summary><strong>Check the ratios of attention weights</strong></summary>

Assume every query sees every key and the scores $S_{ij}$ are finite. The softmax rule assigns each key a positive weight proportional to the exponential of its score. In row $i$ the ratio of weights for keys $j,k$ after the desired change is
$$\frac{p_{ij}}{p_{ik}}=\exp(S_{ij}-S_{ik}+D_{ij}-D_{ik}).$$
With fixed column adjustments $\beta_j$ the last difference becomes $\beta_j-\beta_k$. Equality of all the ratios determines the weights because each row sums to one. For each $i$, $D_{ij}-\beta_j$ must be constant in $j$. Call this constant $\alpha_i$. We get $D_{ij}=\alpha_i+\beta_j$, or equivalently $P_I D P_J=0$ by Problem 1.2.

For $D$ use column adjustments $(0,1)$. The unused row constants 1 and 3 cancel in the normalization. For $D'$ the second key would need a relative adjustment of 1 in one row and 5 in the other. A single bias cannot supply both. This test asks for equality of the weights. Different weights can still produce the same weighted average if, for instance, all the values are equal.

</details>

#### Do the reported margins even fit together?

In the restaurant example in the [glossary](../docs/guide02.html#margin) there are several ways to assign payments to meals. In other problems there may be none. Suppose three reports on fair binary variables say that $A=B$, $B=C$ and $C\ne A$ each hold with probability one. Every report gives the same fair marginal for each variable it shares with another. The first two equalities force $A=C$, contradicting the third. This is the extension problem studied by Vorob’ev.

Even a complete table of who bought what may omit *when* each purchase occurred. Moving a withdrawal from Tuesday to Monday can change a customer’s balance at the end of Monday and leave every weekly total intact.

<a id="section-sources-and-contributions-for-chapter-2"></a>

#### Sources and contributions for Chapter 2

**What we contribute.** The chapter connects a target query’s interaction matrix to a warehouse design choice. With unrestricted real variation and fixed rank-one measurements, the centered rank counts how many extra sums must survive the rollup. The cycle witness and NumPy example make that count testable.

##### Earlier and related work

- [Persi Diaconis and Bernd Sturmfels (1998), Algebraic Algorithms for Sampling from Conditional Distributions](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Diaconis/Diaconis8.pdf#page=16). Remark 3.4 describes rectangular moves, alternating bipartite cycles and forced zeros in two-way tables. Theorem 2.1 tests the query on these moves.
- [Fabio Rapallo and Ruriko Yoshida (2010), Markov Bases and Subbases for Bounded Contingency Tables](https://www.ism.ac.jp/editsec/aism/62/0785.pdf). For two-way tables with positive cell bounds, basic moves connect the fixed-margin tables. Structural zeros can require larger moves.
- [Harry F. Gollob (1968), A Statistical Model Which Combines Features of Factor Analytic and Analysis of Variance Techniques](https://hdl.handle.net/2027.42/45727). Additive row and column effects plus a factorized interaction provide the statistical precedent. Theorem 2.1 interprets the rank of the centered interaction as a minimum measurement count.
- [William W. Armstrong (1974), Dependency Structures of Data Base Relationships](https://apollo.inf.upol.cz/~urbanec/teaching/2021/data2/files/armstrong.pdf). Functional dependence fixes the dependent attributes within a group. The two-row example uses the observed sum to solve for that common value.
- [PostgreSQL Global Development Group, PostgreSQL 18, Table Expressions](https://www.postgresql.org/docs/18/queries-table-expressions.html). Section 7.2.1.1 explains join multiplicity and null padding of unmatched rows. [Section 9.18.2](https://www.postgresql.org/docs/18/functions-conditional.html#FUNCTIONS-COALESCE-NVL-IFNULL) describes the first-non-null rule used in Problem 1.4.
- [N. N. Vorob’ev (1962), Consistent Families of Measures and Their Extensions](https://www.mathnet.ru/php/archive.phtml?jrnid=tvp&option_lang=eng&paperid=4710&wshow=paper). The three binary variables illustrate the extension problem for consistent marginals. Existence of a joint distribution is a separate question from uniqueness or constancy of a query across feasible tables.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L58-L71). Sections 1.2–1.3 state the project’s rank interpretation, its domain restriction and the database examples, including the base-three encoding of the six permutation matrices.

---

<a id="chapter-3"></a>

## Chapter 3 · Why Timing Is Information
### *Order, pooling and prediction under a shift*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-3)

An account starts at zero. A customer deposits \$5,000 on Monday and withdraws \$4,500 on Tuesday. Reverse the dates and the customer overdraws the account. Reverse the order of the rows in the file, leaving the dates attached, and nothing changes.

Which changes should a model notice? On a bank statement the date can decide the answer. In a question like “Where is Lima?” the first word is a clue to the kind of answer we need. If a user begins with “please,” we would still like the model to recognize a question about a place.

#### How much does one extra word matter?

We compared two classifiers trained on the same 2,048 examples from [Li and Roth’s TREC question classification task](https://aclanthology.org/C02-1150/). One used a *bag of words*, counting occurrences of each known word. The other kept separate counts for the first, second and third positions, then pooled all later positions in a fourth bin. We divided the counts by the square root of the question length and fitted a ridge classifier in each case. Adding “please” shifts the positions and changes the length. It can also add a word to the counts.

On the 500 original questions, the position model alone was right 23 times and the bag of words alone was right 20 times. That gives the position model three extra correct answers, 424 against 421. What would you expect if we added “please” to every test question and kept both classifiers fixed?

<a id="figure-fig02_sandwich"></a>

**[Figure 3.1 · What changed when we added “please”?](../docs/ch03.html#fig-fig02_sandwich)**

![What changed when we added “please”?](figures/fig02_sandwich.png)

On the same 500 TREC questions, the position model lost 202 correct answers on balance. Bag of words lost two. Even that small change rules out exact invariance.

The position model’s accuracy fell from 84.8% to 44.4%. The bag of words fell from 84.2% to 83.8%. Even the smaller change rules out exact invariance. The experiment measures the effect of the entire edit. It cannot tell us how much of the loss came from the change of position alone.

We tried related comparisons on two other datasets. For each choice of features, the table counts correct predictions on the same examples before and after the edit.

| Test | Edit | Simpler | More detailed |
|---|---|---:|---:|
| TREC, 500 questions | Add “please” | 421 → 419 | 424 → 222 |
| [Banking77](https://aclanthology.org/2020.nlp4convai-1.5/), 3,080 requests | Add “please” | 2,296 → 2,289 | 2,150 → 2,058 |
| [MNIST](https://doi.org/10.1109/5.726791), 1,000 digits | Shift right one pixel | 927 → 926 | 934 → 925 |

For Banking77 the first 2,048 training examples covered only 17 of 77 intents. The table uses a separate balanced sample of 2,048 with all intents represented. On the original test requests, the position model alone was correct 111 times and the bag of words alone 257 times. The position model thus started $100(257-111)/3080\approx4.74$ percentage points behind.

<details>
<summary><strong>How do we compare two classifiers on the same questions?</strong></summary>

Count only questions on which one classifier was right and the other wrong. On the original TREC questions there were $23+20=43$ such cases. If the wins are independent and each classifier has an equal chance of winning, the win count $B$ for the position model has a binomial distribution with parameters 43 and $1/2$. A split at least this uneven requires 20 or fewer wins or 23 or more. By symmetry its probability is
$$2\Pr\{B\le20\}\approx0.76.$$
Using 368 cases and the smaller count 111 gives $p=1.85\times10^{-14}$ for the balanced Banking77 run. These two-sided tests compare the classifiers on the original questions. They do not measure the effect of adding “please.” The test splits had been used before, and the comparisons are descriptive and unadjusted.

</details>

For MNIST the features describe patches of two rows by three columns of pixels. Thresholding each pixel gives $2^6=64$ patterns. Within each region of the image the simpler model uses 38 measurements and the full model recovers all 64 pattern frequencies. The edit shifts each image right and fills the new column with zeros. The two models finished just one correct answer apart on that subset.

#### Draw the account as a path

Return to the account. Mark cumulative deposits $D$ on the horizontal axis and cumulative withdrawals $W$ on the vertical axis. Use thousands of dollars. Both histories end at $(5,4.5)$. After a transaction the account is overdrawn if its point lies above the line $W=D$.

Close each path by drawing a straight segment from its endpoint back to the origin. Here the closing segment lies just below the zero-balance line since $4.5<5$. Count counterclockwise area as positive and clockwise area as negative. What changes if both events have the same timestamp and the bank settles them together?

<a id="figure-order_area"></a>

**[Figure 3.2 · Which path did the account take?](../docs/ch03.html#fig-order_area)**

![In thousands, a deposit of 5 runs to the right and a withdrawal of 4.5 runs up. Close each path along the diagonal to the origin. Twice the signed area is +22.5 for a deposit first, −22.5 for a withdrawal first and 0 for a tie.](figures/order_area.png)

All three paths end at the same point. Reversing the two transactions reverses the sign of the area. Treating them as simultaneous gives zero.

Each triangle has area $\tfrac12(5)(4.5)=11.25$ in squared thousands of dollars. The two paths give opposite signs. When both events settle together, the path follows the closing segment in reverse and the area is zero.

The same construction works with any number of timestamps. Sum deposits and withdrawals separately at each distinct time, then sort by time. Write $(a_j,b_j)$ for the two amounts at time $j$ and $(D,W)$ for the cumulative totals just before it. Step $j$ goes from $(D,W)$ to $(D+a_j,W+b_j)$. The triangle formed by these points and the origin has twice its signed area given by
$$\begin{vmatrix} D&W\\ D+a_j&W+b_j \end{vmatrix}=D b_j-W a_j.$$
Adding the triangles cancels their shared edges, with overlapping areas counted by sign. Keep three running numbers, $D,W,R_{\mathrm{ord}}$, initially zero. Add $D b_j-W a_j$ to $R_{\mathrm{ord}}$ *before* adding $a_j$ and $b_j$ to their respective totals. In the opening example a deposit first gives $5\cdot4.5-0\cdot0=22.5$. A withdrawal first gives $-22.5$.

Since $D=\sum_{i<j}a_i$ and $W=\sum_{i<j}b_i$ just before step $j$, expanding each update gives a sum over ordered pairs of times.
$$R_{\mathrm{ord}}=\sum_{i<j}(a_i b_j-b_i a_j).$$
This statistic is an **antisymmetric temporal binding**. It records how much more deposits precede withdrawals than withdrawals precede deposits, weighting each pair by the product of its amounts. Reversing time negates the result because every ordered pair trades places. Shuffling the file preserves it because the timestamps stay attached to their events.

**Does the area settle the overdraft question?** Use unit deposits `D` and unit withdrawals `W` on five distinct dates, starting at zero. Compare `D W D W D` with `W D D D W`. Compute the ending balance, $R_{\mathrm{ord}}$ and the lowest balance for each before reading on.

<details>
<summary><strong>Compare the two paths</strong></summary>

Each history ends at $(3,2)$ and leaves a balance of 1. Both read the same backward as forward, so each statistic must equal its own negative. Hence both have $R_{\mathrm{ord}}=0$. The balances after each event are $(1,0,1,0,1)$ and $(-1,0,1,2,1)$. Only the second account was overdrawn. To recover that answer for every history, keep the smallest balance reached so far as you process the timestamps.

</details>

#### Can a model recover the order after pooling?

**Pooling** combines the readings into one summary. A sum of event features $\sum_i\phi(z_i)$ stays fixed under any permutation of the events. Even adding a position vector $p_i$ to each event feature before summing leaves the same problem.
$$\sum_i\big(\phi(z_i)+p_i\big)=\sum_i\phi(z_i)+\sum_i p_i.$$
A positional binding such as $\sum_i i\,\phi(z_i)$ *can* distinguish a swap. With scalar values 2 and 5, the two orders give $2+2\cdot5=12$ and $5+2\cdot2=9$. The multiplication must happen while the position and its value are still paired.

A summary can discard order without losing evidence about a particular parameter. Consider $n$ independent flips of a coin with unknown head probability $p$. Each sequence with $k$ heads has probability $p^k(1-p)^{n-k}$. Given the count, all those sequences are equally likely for every $p$ for which the count is possible. The count is a **sufficient statistic** for $p$. When $0<k<n$ the count leaves the outcome of the first flip uncertain.

#### How much can a mean tell us about deviations?

Consider measurements such as the spread of the readings within an account or the correlation between successive deviations from the mean. How well can a nonlinear predictor estimate a target built from these deviations if we give it only the mean and the number of readings?

<a id="theorem-3-1"></a>

> **Theorem 3.1 (Prediction after mean pooling).** Given the length $L\ge1$, suppose the rows of $Z$ are independent $\mathcal N(0,I_d)$ vectors. Write $\bar z$ for the row mean and $H_L=I_L-\mathbf1\mathbf1^\top/L$, so $H_LZ$ subtracts the mean from each row. Let $Y=g(H_L Z)+\varepsilon$ be square-integrable with $\mathbb E[\varepsilon\mid Z,L]=0$. Then
> $$\mathbb E[Y\mid L,\bar z]=\mathbb E[Y\mid L].$$
> The smallest mean squared error achievable from $(L,\bar z)$ is $\mathbb E[\operatorname{Var}(Y\mid L)]$. For fixed length, or when the conditional mean is constant across lengths, this equals $\operatorname{Var}(Y)$.

For two independent standard normal readings, draw axes along the sum and difference directions. The joint density has circular contours. The two coordinates $(z_1+z_2)/\sqrt2$ and $(z_1-z_2)/\sqrt2$ are again independent standard normals. Knowing the sum tells us nothing about the difference, even its magnitude. For binary readings the mean can determine the magnitude exactly, as Problem 1.3 shows.

*Proof.* Fix $L$. The covariance of the mean with each centered row is
$$\operatorname{Cov}(\bar z,z_i-\bar z)=I_d/L-I_d/L=0.$$
The mean and the centered rows are jointly Gaussian, so zero cross-covariance gives independence. Taking conditional expectations and using the noise assumption gives the first identity. Set $m=m(L)=\mathbb E[Y\mid L]$. For every predictor $f=f(L,\bar z)$ with finite squared risk,
$$\begin{aligned}\mathbb E[(Y-f)^2]&=\mathbb E[(Y-m)^2]\\&\quad+\mathbb E[(m-f)^2].\end{aligned}$$
The cross term vanishes because $Y-m$ has conditional mean zero given $(L,\bar z)$. The first term is $\mathbb E[\operatorname{Var}(Y\mid L)]$. Take $f=m$ to make the second term zero. $\square$

For example, take $Y=z_1-z_2$ in the two-reading case. The best predictor from the mean returns zero, with mean squared error $1+1=2$. Computing the difference before pooling makes zero error possible.

In our `REL-NEURAL-05` experiment the distribution of sequence lengths changed between training and testing. The model fitted after pooling reported mean squared error 2.04254 against the noisy response, near the recorded theoretical minimum of 2.01. The model operating before pooling reported 0.000192 against the clean signal. Both optimizers reached their iteration limits. A direct comparison of the two errors would require the same target.

#### Which changes should a representation ignore?

Call a change a *nuisance* if we require the answer to stay fixed under that change. Let $E_N$ contain pairs connected by any sequence of nuisance changes, traversed in either direction. This is the equivalence relation generated by those changes. Even when a change cannot be undone, equality of two outputs works in both directions.

Recall that $E_M$ means equal measurements and $E_T$ means equal targets. For the bank, suppose the target is whether an account was ever overdrawn and the only nuisance is the order of the stored rows.

| Pair of histories | Should the reports agree? | Reason |
|---|---|---|
| Same events and dates, rows shuffled | Yes | File order is a nuisance. |
| Opening deposit and withdrawal, dates exchanged | No | The target changes. |
| Two histories that stay solvent but have different final balances | Either | Both answers agree and shuffling cannot turn one into the other. |

A pair in $\mathcal B(M,T)=E_M\setminus E_T$ witnesses **blindness**. A pair in $\mathcal L(M,\mathcal N)=E_N\setminus E_M$ witnesses **nuisance leakage**, where $\mathcal N$ denotes the allowed nuisance changes. If $E_N$ itself contains a pair with distinct targets, we must reconsider which transformations we permit.

<a id="theorem-3-2"></a>

> **Theorem 3.2 (Two fiber inclusions and the cost of a shift).** A representation ignores every designated nuisance and permits exact recovery of the target precisely when
> $$E_N\subseteq E_M\subseteq E_T.$$
> For two fixed predictors $h_0$ and $h_1=h_0+g$ with finite squared risk on a deployment distribution $Q$, let $r_0=Y-h_0$. Then $h_1$ has higher mean squared error exactly when
> $$2\mathbb E_Q[r_0g]<\mathbb E_Q[g^2].$$

*Proof.* The first inclusion expresses invariance. The second is Theorem 1.1. For the risk test, subtract the two squared errors.
$$(r_0-g)^2-r_0^2=g^2-2r_0g.$$
Taking expectations under $Q$ gives the stated condition for the difference to be positive. $\square$

A fitted classifier may ignore changes in its inputs, so a change in the representation alone does not establish a change in the decision. Conversely, adding features to a predictor class that can ignore them cannot worsen its best achievable risk. The comparison above concerns two particular predictors. Problem 1.3 shows how a correction that halves the training-distribution error can raise the error on new data even while it remains positively correlated with the residual. The TREC experiment measures classification accuracy, so the squared-error formula does not quantify that loss.

In the five-event example, the totals and the signed area leave both answers possible. To say how surprising an overdraft would be, we also need the probabilities of those answers. Chapter 4 compares counting alternatives with measuring surprise.

<a id="section-sources-and-contributions-for-chapter-3"></a>

#### Sources and contributions for Chapter 3

**What we contribute.** The chapter pairs a one-pass order statistic with a test for information erased by pooling. It reports the project’s particular length-shift and classification experiments and gives a worked example in which a positively correlated feature raises deployed squared error.

##### Earlier and related work

- [Joscha Diehl, Kurusch Ebrahimi-Fard and Nikolas Tapia (2019), Time-Warping Invariants of Multidimensional Time Series](https://www.wias-berlin.de/preprint/2603/wias_preprints_2603.pdf#page=12). Definition 3.1 gives the iterated-sums signature. Treat the events as increments of a cumulative two-channel path. Subtracting the level-two coordinate for channel order 21 from coordinate 12 gives exactly the chapter’s temporal statistic, including the prefix-sum computation in Problem 1.4.
- [MIT 18.443 (2006), Statistics for Applications, Lecture 5](https://ocw.mit.edu/courses/18-443-statistics-for-applications-fall-2006/feeae6a2dbc7f6b055f4ff2216f7f96c_lecture5.pdf#page=3). Equations (5.0.1)–(5.0.2) split a Gaussian sample into independent mean and orthogonal coordinates. Apply that argument in every event channel and use optimality of the conditional mean under squared loss to obtain Theorem 3.1.
- [Yann Dubois, Benjamin Bloem-Reddy, Karen Ullrich and Chris J. Maddison (2021), Lossy Compression for Lossless Prediction](https://arxiv.org/abs/2106.10800). An antecedent for preserving predictive information under invariances. Their objective covers a family of invariant tasks. Theorem 3.2 fixes one deterministic target and checks two inclusions.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L89-L111). Sections 2.1–2.2 give the project’s nuisance and target conditions and the squared-risk comparison. The latter follows by expanding the square for two fixed predictors.
- [LocalSymmetry / Gnomon (2026), Neural discovery lab results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2520-L2545). REL-NEURAL-05, shifted lengths. The post-pooling error uses the noisy response. The pre-pooling error uses the clean signal. The run records iteration limits for the optimizers.
- [LocalSymmetry / Gnomon (2026), IWSP field design](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/PREREGISTRATION.md). The predictive tests specify the four position bins, length normalization, ridge fit, image features and edits. The authors disclose earlier use of the test splits.
- [LocalSymmetry / Gnomon (2026), IWSP field results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/results.json). The rows mnist_64, trec and banking77_balanced report the counts for this project’s classifiers and perturbations. The paired tests on text compare clean predictions.
- [LocalSymmetry / Gnomon (2026), Coverage Fix and Finite-Count Test](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/ADDENDUM.md). The primary Banking77 training prefix covered 17 of 77 labels. The authors specified a balanced secondary sample before fitting or scoring Banking77.

---

<a id="practice-i"></a>

## Part I Practice Problems & Worked Solutions
### *Reports, cycles, prediction under a shift and temporal order*

The four problems use the methods of [Chapter 1](#section-sources-and-contributions-for-chapter-1), [Chapter 2](#section-sources-and-contributions-for-chapter-2) and [Chapter 3](#section-sources-and-contributions-for-chapter-3). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-1-1"></a>

#### Problem 1.1 (★ Computation) · One report, two risk scores

A fraud screening system assigns a risk score to each account. For this exercise the two possible histories and their scores are given below.

| History | High risk | Low risk | Score |
|---|---:|---:|---:|
| $x_A$ | \$1,200 | \$200 | 80 |
| $x_B$ | \$200 | \$1,200 | 20 |

Stage $M_1$ groups purchases by customer and passes only `(n_txns, sum_amount, n_high_risk)` to a fixed standardization step $M_2$. Each scale is positive. A fitted model $M_3$ predicts a score from the standardized features.

**(a)** Compute the reports. Which stage is the first-loss breakpoint?

**(b)** Find the smallest possible worst-case absolute error on these two histories for any decoder. Which prediction attains it?

**(c)** Add one SQL expression to the rollup, using columns `amount` and `risk_tier`. Show how to recover both scores from the revised reports.

<details>
<summary><strong>Worked solution to Problem 1.1</strong></summary>

**(a)** Both reports are $(2,1400,1)$. Since the raw histories have different scores, $i_*=1$. The fixed scaler and model each receive identical inputs in the two cases.

**(b)** Any decoder must return the same $\hat z$ in both cases. The scores are 60 apart, so Theorem 1.1 gives
$$\max\{|\hat z-80|,|\hat z-20|\}\ge30.$$
A prediction within 30 of both scores must belong to $[50,110]\cap[-10,50]=\{50\}$. The unique choice is 50 and it attains the bound.

**(c)** Compute the amount spent at high-risk merchants.

```sql
SUM(CASE WHEN risk_tier = 'high_risk' THEN amount ELSE 0 END) AS high_risk_amount
```

Return 80 when the new column is 1,200 and 20 when it is 200. This gives zero error on the specified histories. For a larger set of accounts we would need to know how their scores are assigned.

</details>


<a id="problem-1-2"></a>

#### Problem 1.2 (★★ Proof) · The price of changing one cell

Let $P_m=I_m-\mathbf1_m\mathbf1_m^\top/m$. Consider the weight matrix
$$C_1=\begin{pmatrix}5&7&10\\8&10&13\\4&6&9\end{pmatrix}.$$
Form $C_2$ by replacing the 9 in the bottom right with 12.

**(a)** For any $I\times J$ matrix $C$, prove $P_I C P_J=0$ if and only if $C_{ij}=\alpha_i+\beta_j$ for some $\alpha,\beta$.

**(b)** Double center $C_1$ and $C_2$. Find the ranks of the resulting matrices and the nonzero singular value of the second one.

**(c)** Give a transportation cycle $\Delta$ with $\langle C_1,\Delta\rangle=0$ and $\langle C_2,\Delta\rangle=3$. Construct two nonnegative count tables with equal margins that illustrate the difference. What one extra measurement would suffice for $C_2$?

<details>
<summary><strong>Worked solution to Problem 1.2</strong></summary>

**(a)** Suppose $C=\alpha\mathbf1_J^\top+\mathbf1_I\beta^\top$. Multiplication by $P_J$ on the right kills the first term and multiplication by $P_I$ on the left kills the second.

Conversely, write $\bar c_{i\cdot}$ for a row mean, $\bar c_{\cdot j}$ for a column mean and $\bar c_{\cdot\cdot}$ for the grand mean. When $P_I C P_J=0$, expanding its $(i,j)$ entry gives
$$0=C_{ij}-\bar c_{i\cdot}-\bar c_{\cdot j}+\bar c_{\cdot\cdot}.$$
Take $\alpha_i=\bar c_{i\cdot}-\bar c_{\cdot\cdot}$ and $\beta_j=\bar c_{\cdot j}$.

**(b)** For $C_1$ take $\alpha=(5,8,4)^\top$ and $\beta=(0,2,5)^\top$. It follows that $P_3 C_1 P_3=0$ and its rank is zero.

Write $e_3=(0,0,1)^\top$. Then $C_2=C_1+3e_3e_3^\top$. With $u=P_3e_3=(-1,-1,2)^\top/3$ the centered matrix is
$$3uu^\top=\tfrac13\begin{pmatrix}1&1&-2\\1&1&-2\\-2&-2&4\end{pmatrix}.$$
The matrix sends $u$ to $3\|u\|^2u$ and sends every vector perpendicular to $u$ to zero. Its rank is one and its only nonzero singular value is $3(1+1+4)/9=2$.

**(c)** Exchange the two links in the outer corners.
$$\Delta=\begin{pmatrix}1&0&-1\\0&0&0\\-1&0&1\end{pmatrix}.$$
Every margin of $\Delta$ vanishes. The two changes are
$$\begin{aligned}\langle C_1,\Delta\rangle&=5-10-4+9=0,\\\langle C_2,\Delta\rangle&=5-10-4+12=3.\end{aligned}$$
One table has a single count at each of $(1,3),(3,1)$, the other at $(1,1),(3,3)$, with zeros elsewhere. Both give 14 for $C_1$. They give 14 and 17 for $C_2$. Retain the single count $X_{33}=e_3^\top X e_3$ and add $3X_{33}$ to the $C_1$ answer obtained from the margins.

</details>


<a id="problem-1-3"></a>

#### Problem 1.3 (★★★ Counterexamples) · When a useful correction becomes too large

Let $Y=2Z+\eta$, where $Z$ and $\eta$ are independent with mean zero and variance one. On the training distribution $P$ an extra feature is $S=\eta+\xi$, with $\xi$ independent of $(Z,\eta)$ and also centered with variance one.

**(a)** Compare $f_0(Z)=2Z$ with the population least-squares fit $f_1(Z,S)=2Z+\beta S$. Find $\beta$ and both mean squared errors on $P$.

Now keep the fitted coefficients fixed. On the new distribution $Q$, the joint law of $(Z,\eta)$ stays the same but $S=0.2\,\eta+\xi_Q$. Here $\xi_Q$ is centered, independent of $(Z,\eta)$ and has variance 1.96. Compute both errors on $Q$. How can the extra feature hurt if it still correlates positively with $\eta$?

**(b)** A colleague reads Theorem 3.1 and concludes that the sample mean can never reveal anything about deviations from the mean. Test this with independent fair bits $X_1,X_2$. What does their mean tell you about $|X_1-X_2|$? About $X_1-X_2$?

<details>
<summary><strong>Worked solution to Problem 1.3</strong></summary>

**(a)** The baseline residual is $\eta$ under both distributions, giving mean squared error 1. Under $P$ the correction has to predict $\eta$ from $S$. Its squared risk is
$$\mathbb E_P[(\eta-\beta S)^2]=1-2\beta+2\beta^2.$$
The derivative vanishes at $\beta=1/2$, giving minimum error $1/2$.

On $Q$, $\mathbb E_Q[S^2]=0.2^2+1.96=2$ as before, but $\mathbb E_Q[\eta S]=0.2$. With $g=S/2$, Theorem 3.2 gives
$$\mathbb E_Q[g^2]=0.5,\qquad 2\mathbb E_Q[\eta g]=0.2.$$
The corrected error is $1+0.5-0.2=1.3$. A fresh least-squares fit would use coefficient $0.2/2=0.1$. The frozen correction is five times that size.

**(b)** Write $d=X_1-X_2$ and list the four outcomes.

| $(X_1,X_2)$ | Mean | $\lvert d\rvert$ | $d$ |
|---|---:|---:|---:|
| $(0,0)$ | 0 | 0 | 0 |
| $(0,1)$ | 1/2 | 1 | −1 |
| $(1,0)$ | 1/2 | 1 | 1 |
| $(1,1)$ | 1 | 0 | 0 |

The mean determines the absolute difference, which equals twice the magnitude of either deviation from the mean. So the centered pair depends on the mean. At mean $1/2$ the signed difference could be $-1$ or $1$. The best worst-case absolute error is 1, attained by predicting zero.

</details>


<a id="problem-1-4"></a>

#### Problem 1.4 (★★★★ Design) · Recovering order and missing scores

This time the two channels are purchase amount $a_i$ and a binary risk flag $b_i$. The following events are listed from earliest to latest at four distinct timestamps.

| Time | History A | History B |
|---|---|---|
| $t_1$ | $(10,0)$ | $(500,1)$ |
| $t_2$ | $(20,1)$ | $(100,0)$ |
| $t_3$ | $(100,0)$ | $(20,1)$ |
| $t_4$ | $(500,1)$ | $(10,0)$ |

**(a)** Compute $R_{\mathrm{ord}}=\sum_{t_i<t_j}(a_i b_j-a_j b_i)$ for both histories by adding pair contributions. Give a one-pass algorithm for sorted timestamps and trace it on A.

**(b)** Prove that shuffling the stored rows preserves $R_{\mathrm{ord}}$ and that reversing time negates it. How should the algorithm handle ties?

**(c)** A `LEFT JOIN` attaches scores from a merchant table `r` with primary key `merchant_id`. Keep a numeric score with missing values filled by zero. Use as few additional binary flags as possible to distinguish an unmatched purchase, a matched merchant with `NULL` score and a matched merchant with score zero.

<details>
<summary><strong>Worked solution to Problem 1.4</strong></summary>

**(a)** For the first pair in A, $a_1b_2-a_2b_1=10\cdot1-20\cdot0=10$. Complete the sum one pair at a time.

| Pair $(i,j)$ | History A | History B |
|---|---:|---:|
| $(1,2)$ | 10 | −100 |
| $(1,3)$ | 0 | 480 |
| $(1,4)$ | 10 | −10 |
| $(2,3)$ | −100 | 100 |
| $(2,4)$ | −480 | 0 |
| $(3,4)$ | 100 | −10 |
| Total | −460 | 460 |

Start $S_a,S_b,R$ at zero. At each step add $S_a b_j-S_b a_j$ to $R$, then add $a_j,b_j$ to the two sums. Grouping all terms with later index $j$ gives exactly this update.

| $(a_j,b_j)$ | Prior sums | Change | $R$ after |
|---|---|---:|---:|
| $(10,0)$ | $(0,0)$ | 0 | 0 |
| $(20,1)$ | $(10,0)$ | $10-0$ | 10 |
| $(100,0)$ | $(30,1)$ | $0-100$ | −90 |
| $(500,1)$ | $(130,1)$ | $130-500$ | −460 |

This takes $O(n)$ time and $O(1)$ extra storage for $n$ sorted events.

**(b)** A permutation of stored rows leaves each timestamp attached to its event, so the same pairs contribute in the same time order. Replacing $t_i$ by $-t_i$ reverses every strict comparison. Each contribution becomes $a_j b_i-a_i b_j$, its negative. Tied events contribute nothing to one another. Sum both channels within a timestamp before processing that group. Distributivity preserves every contribution involving another timestamp.

**(c)** The filled score is zero in all three cases. One binary flag can separate only two classes, so we need at least two. Use these three expressions in the `SELECT` list.

```sql
CASE WHEN r.merchant_id IS NOT NULL THEN 1 ELSE 0 END AS b_match,
CASE WHEN r.merchant_id IS NOT NULL AND r.risk_score IS NULL
     THEN 1 ELSE 0 END AS b_null_val,
COALESCE(r.risk_score, 0) AS score_clean
```

They give $(0,0,0)$ for no match, $(1,1,0)$ for a match with unknown score and $(1,0,0)$ for a recorded zero.

</details>


---

# Part II · Enough Information Is Not the Same as Reliable Information

A pair of readings can determine the answer exactly and still give a poor prediction. A linear fit may miss an interaction. A faulty sensor may report a different valid pair. Even a small rounding error can matter if the calculation subtracts two nearly equal numbers. Each failure suggests a different change to the measurements.

---

<a id="chapter-4"></a>

## Chapter 4 · Bits, Surprise, and Invisible Interactions
### *What a regression misses and what a missing column costs*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-4)

Two switches independently take the values $-1$ and $+1$ with equal probability. A light comes on when the switches agree. Write $Y=+1$ for on and $Y=-1$ for off. Then $Y=X_1X_2$. In bit notation, XOR returns 1 for disagreement and 0 for agreement. Encoding each bit $b$ as $(-1)^b$ turns XOR into this product.

Suppose the log keeps only the sum $Z=X_1+X_2$. Can you tell whether the light was on? Could a least-squares line predict $Y$ from $Z$?

Group the four switch settings by the value in the log. If both answers occur equally often in a group, one bit of uncertainty remains. If the group has just one answer, none remains. The average over the four settings is the **conditional entropy** of the answer given the log. Compare it with $R^2$, the fraction of the variance explained by a least-squares fit with an intercept.

<a id="figure-parity_readers"></a>

**[Figure 4.1 · Can a sum reveal a product?](../docs/ch04.html#fig-parity_readers)**

![Take two independent fair signs. Each alone leaves one bit of uncertainty about their product. The pair, the sum and the product each leave zero bits. Only the product gives a nonzero linear R², which is 1.](figures/parity_readers.png)

A sum of zero tells you the signs disagree. Either extreme tells you they agree. The rule Y = (X₁ + X₂)²/2 − 1 recovers the product, but a straight line cannot fit it.

To see why the sum suffices, use $X_1^2=X_2^2=1$ to obtain
$$Z^2=X_1^2+2X_1X_2+X_2^2=2+2Y,\qquad Y=Z^2/2-1.$$
A line would have to pass through $(-2,1)$, $(0,-1)$ and $(2,1)$. In fact its best slope is zero. Since $Y$ has mean zero, the two covariances are
$$\mathbb E[X_1Y]=\mathbb E[X_2]=0,\qquad \mathbb E[X_2Y]=\mathbb E[X_1]=0.$$
Adding the two columns, or taking any other linear combination, gives zero covariance with $Y$. Even a least-squares fit to both original columns predicts zero on all four rows. A logistic regression on either switch alone also gives every setting the same score. Compare a randomly chosen setting with the light on and one with the light off. The area under the ROC curve measures how often the first scores higher, with half credit for ties. Here every pair ties, giving $1/2$.

#### Which column would improve the fit?

Write down a column for every product of distinct switches. Include the empty product, which equals 1.

| Setting | $1$ | $X_1$ | $X_2$ | $X_1X_2$ |
|---:|---:|---:|---:|---:|
| 1 | $+1$ | $-1$ | $-1$ | $+1$ |
| 2 | $+1$ | $-1$ | $+1$ | $-1$ |
| 3 | $+1$ | $+1$ | $-1$ | $-1$ |
| 4 | $+1$ | $+1$ | $+1$ | $+1$ |

Multiply any two of the four product columns row by row. Two entries are positive and two negative, so the average is zero. Each product column has mean square 1. These four columns form the **Walsh basis** for functions on two signs, with inner product $\langle f,g\rangle=\mathbb E[fg]$. The last column alone explains the entire response. Its product with $Y$ is 1 in every row.

For $d$ independent fair signs, put $\chi_S(X)=\prod_{i\in S}X_i$ for each subset of positions. In $\chi_S\chi_T$, the repeated factors square to 1. If $S\ne T$, at least one independent sign remains to make the expectation zero. There are $2^d$ orthonormal columns and $2^d$ possible inputs, so the columns span every real-valued response on the cube. Its coefficients and expansion are
$$\widehat g(S)=\mathbb E[g(X)\chi_S(X)],\qquad g(X)=\sum_S\widehat g(S)\chi_S(X).$$
By orthogonality, dropping columns from this sum costs the sum of their squared coefficients in mean squared error. This is a useful way to measure a missing interaction. Problem 2.1 does it for a light that requires both switches to be up.

A change in the sampling law can change the conclusion. Keep $X_1$ fair and independent, but let $X_2=+1$ three times out of four. What slope would the regression on $X_1$ alone give now?

<details>
<summary><strong>Work out the slope</strong></summary>

The slope is $\mathbb E[X_1Y]/\mathbb E[X_1^2]=\mathbb E[X_2]=1/2$. The wiring did not change. The extra weight on $X_2=+1$ makes the light follow the first switch more often.

In fact the original products can be mutually orthogonal only under the uniform law. If they are orthogonal, every nonconstant product has zero mean because the constant is one of the columns. For any fixed setting $y$, the product below is 1 at $X=y$ and 0 elsewhere. Expanding it leaves only the constant term after averaging,
$$\Pr(X=y)=\mathbb E\!\left[\prod_{i=1}^d\frac{1+y_iX_i}{2}\right]=2^{-d}.$$
For independent, nonconstant biased signs, centering each sign and dividing by its standard deviation before forming the products restores orthonormality. Dependence can require a different basis.

</details>

Listing all $2^d$ products soon becomes expensive. Sometimes a single symmetry rules out a whole class of measurements. Reverse every sign. Then
$$\chi_S(-X)=(-1)^{|S|}\chi_S(X).$$
On the uniform cube, $X_1X_2X_3$ changes sign while an even function of $w^\top X$ stays fixed, so their products cancel in pairs. A linear function of $X$ also has zero inner product with this triple by the Walsh calculation. Thus every feature $\phi(w^\top X)$ with $\phi(t)=at+g(t)$ and $g$ even misses the triple in a linear fit. Chapter 7 shows why that includes a single hidden layer of ReLU, SiLU or GELU units with zero bias.

#### How much information does a lost switch cost?

The sum kept enough information for the light but lost the distinction between $(-1,+1)$ and $(+1,-1)$. Now suppose the goal is to reconstruct the entire record. Put three equally likely records in a file, `00`, `10` and `01`. Hide the first column. If the second column says `1`, there is just one possibility. If it says `0`, the two remaining possibilities are equally likely.

How many yes-or-no questions could identify one of $N$ possibilities? With $b$ questions there are at most $2^b$ answer sequences, even when an answer determines the next question. Thus $b\ge\log_2 N$. For unrestricted questions we can attain $\lceil\log_2 N\rceil$ by numbering the possibilities and asking for one binary digit at a time. If the allowed questions are fixed in advance, can we still attain that bound? [Figure 8.3](#figure-activation_atlas) gives you five questions to choose from.

Hartley information counts possibilities on a logarithmic scale. The worst surviving reading here leaves $\log_2 2=1$ bit of uncertainty. Shannon entropy weights readings by how often they occur. The ambiguous reading occurs two times out of three, so the average uncertainty is $2/3$ bit.

To allow unequal probabilities, define the surprisal of an event of probability $p>0$ as $-\log_2p$ bits. Halving $p$ adds one bit. Given a reading $W=w$, average these surprises under the conditional distribution of $X$. Averaging again over the readings gives the conditional Shannon entropy
$$H_{\mathrm{Sh}}(X\mid W)=-\sum_{x,w}P(x,w)\log_2 P(x\mid w),$$
where the sum uses only pairs of positive probability. For a uniform conditional distribution on $N$ possibilities, every surprise in that group equals $\log_2 N$.

Let $X$ have finite support $\mathcal A$ and let $M_1,\ldots,M_k$ be deterministic sensors of $X$. Write $M_{-T}$ for the readings left after losing sensors in $T$. Two measures of the private bits of that group are
$$c_{\mathrm{disc}}(T)=\log_2\max_w\bigl|\{x\in\mathcal A:M_{-T}(x)=w\}\bigr|,\qquad c_H(T)=H_{\mathrm{Sh}}(X\mid M_{-T}).$$
Both quantities measure **remaining uncertainty**. To measure just the increase caused by the loss, subtract the corresponding value at $T=\varnothing$.

<a id="section-how-do-two-losses-combine"></a>

#### How do two losses combine?

If losing one sensor leaves a second sensor as the only copy of some information, losing that second sensor now costs more. The inequality that expresses these increasing costs for all sets $A,C$ is called **supermodularity**. It requires
$$c(A\cup C)+c(A\cap C)\ \ge\ c(A)+c(C).$$
For the three records above, losing either column alone costs one bit in the worst case. Losing both leaves just three records, so the left side for the two singleton sets is $\log_2 3+0<1+1$. The two worst cases cannot be multiplied together. Among the four pairs of bits, `11` never occurs.

The Shannon calculation gives $\log_2 3+0>2/3+2/3$. In fact $c_H$ is supermodular for every distribution on the records, even if every reader also has the same side information $B$.

<details>
<summary><strong>Why the Shannon inequality holds</strong></summary>

Write $H$ for Shannon entropy in this proof. Compute the joint entropy of the record and the surviving readings in either order, conditional on $B$. Once $X$ is given, the readings are fixed. The chain rule therefore gives
$$c_H(T)=H(X\mid B,M_{-T})=H(X\mid B)-H(M_{-T}\mid B).$$
Let $U$ be the sensors in $A\setminus C$, $V$ those in $C\setminus A$, and $W$ the side information and all sensors outside $A\cup C$. Substituting in the inequality, the left side minus the right becomes
$$H(U\mid W)+H(V\mid W)-H(U,V\mid W)=H(U\mid W)-H(U\mid V,W)\ge 0.$$
Knowing $V$ reduces uncertainty on average. For each fixed $W$, the distribution before seeing $V$ is a mixture of the distributions after seeing it. Entropy is concave because $-p\log_2p$ is concave, so the entropy of this mixture is at least the average of the component entropies.

</details>

The project’s `SCHEMA-CYCLE-01` experiment sampled 200 supports of size 3 through 15 from the 16 four-bit records. Every sample gave a violation for the largest-fiber count. None gave a violation beyond $10^{-10}$ for Shannon entropy. The argument using the chain rule applies to any distribution on a finite support.

**What if we only want the light?** Return to the two fair switches and use $H_{\mathrm{Sh}}(Y\mid M_{-T})$ in place of $H_{\mathrm{Sh}}(X\mid M_{-T})$, with $M_i=X_i$. Does the inequality survive?

<details>
<summary><strong>Count the missing bits of the light</strong></summary>

With both switches visible the answer is fixed. Hide either one and the answer costs a full bit. Hide both and it still costs just one bit. The proposed inequality would require $1+0\ge 1+1$. The proof for the full record used the fact that the record determines every sensor. The state of the light leaves two switch settings possible.

</details>

When we care only about the light, a third sensor could report $X_1X_2$. That also lets us spot a single faulty reading, since the three signs should multiply to $+1$. If the product comes back negative, can we tell which sensor failed?

<a id="section-sources-and-contributions-for-chapter-4"></a>

#### Sources and contributions for Chapter 4

**What we contribute.** The chapter compares the cost of a missing sensor under two measures of uncertainty, first on three records and then on samples of four-bit records. The switch diagram shows how a reading can determine an answer while a linear fit explains none of its variance.

##### Earlier and related work

- [Tishby, Pereira and Bialek (1999), The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057). They trade the information a description retains about the input against the information it preserves about a target. [Tishby and Zaslavsky (2015)](https://arxiv.org/abs/1503.02406) apply this idea to deep networks. Both quantities depend on a probability law. The bank’s exact test asks whether even one admissible pair can disagree.
- [Ralph V. L. Hartley (1928), Transmission of Information](https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1928.tb01236.x). The logarithm of a count of possibilities. Maximizing over surviving sensor readings is an additional conditional convention.
- [Girish N. Nair (2013), A Nonstochastic Information Theory for Communication and State Estimation](https://arxiv.org/abs/1112.3471). Equation (10) gives the worst-case conditional order-zero entropy, crediting Shingin and Ohta [8]. On a finite support it is the log of the largest fiber.
- [Claude E. Shannon (1948), A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). Part I defines entropy and conditional entropy and derives the chain rule. Problem 2.1(a) averages over the retained reading.
- [Satoru Fujishige (1978), Polymatroidal dependence structure of a set of random variables](https://www.sciencedirect.com/science/article/pii/S001999587891063X). Joint entropy is submodular as a function of the set of variables. Conditioning on common side information preserves that inequality. Subtracting the entropy of the retained sensors gives the lost-set inequality here.
- [Joseph L. Walsh (1923), A Closed Set of Normal Orthogonal Functions](https://www.maths.ed.ac.uk/~v1ranick/papers/walsh.pdf). Historical source for the Walsh system on the interval. The finite sign-cube formulation uses products of coordinate signs.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Chapter 1 gives the parity basis, Fourier inversion and Parseval’s identity under the uniform measure. These are the tools used in Problem 2.1(b).

##### Project records

- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). SCHEMA-CYCLE-01 records the three-state example and the 200 sampled supports. The companion [lab script](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L425-L437) specifies the generator and tolerance.

---

<a id="chapter-5"></a>

## Chapter 5 · Can You Trust Your Measurements?
### *Detecting faults, correcting them and checking agreement across sensors*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-5)

The three sensors from Chapter 4 report the two switches and their product. They should always multiply to $+1$. One day they read $(+1,+1,-1)$. Exactly one sign is wrong.

Which one? Flip the last sign and you get $(+1,+1,+1)$, a valid record with the light on. Flip the first and you get $(-1,+1,-1)$, a valid record with the light off. The check detects the fault. Correcting it requires enough information to tell these two explanations apart.

Suppose instead that each sensor reports the light. Encode on as 1 and off as 0. Compare two copies with three.

<a id="figure-fig03_codes_svd"></a>

**[Figure 5.1 · Can you tell which bit was sent?](../docs/ch05.html#fig-fig03_codes_svd)**

![Can you tell which bit was sent?](figures/fig03_codes_svd.png)

With two copies, 01 and 10 can each come from either 00 or 11. With three copies, a single error still leaves two votes for the original bit.

The distinction also matters for ordinary linear measurements. The states $(1,0)$ and $(0,1)$ cast the same shadow under the projection $x_1+x_2$. Adding the reading $x_1-x_2$ separates them. But changing that second reading from $+1$ to $-1$ turns the first state's report into the second state's report. Both solve the equations exactly.

#### How far apart do different answers have to be?

A measurement bank $F$ sends each state $x\in\mathcal A$ to a word of $n$ readings in an alphabet $\Sigma$. Call $F(x)$ a **codeword**. Its Hamming distance from another word counts the positions where they differ, regardless of the size of each difference. To recover a target $T(x)$, the distance that matters is
$$d_T=\min_{T(x)\ne T(x')} d_H\bigl(F(x),F(x')\bigr).$$
Use $d_T=+\infty$ for a constant target. Distance zero means that two different answers already share a reading before any fault occurs.

<a id="theorem-5-1"></a>

> **Theorem 5.1 (Recovering a target after errors and erasures, `CODE.U1`).**
> Suppose at most $s$ readings are missing and their positions are known. Up to $t$ of the remaining readings may be changed arbitrarily, at unknown positions. A decoder can always recover $T(x)$ if and only if
> $$d_T\ge 2t+s+1.$$

*Proof.* Erasing $s$ positions can reduce any distance by at most $s$. If the stated inequality holds, words for different answers are still more than $2t$ positions apart. No received word can be within $t$ changes of both, by the triangle inequality.

Conversely, suppose two different answers have words at distance $d_T\le 2t+s$. Erase up to $s$ of their differing positions. Split the remaining differences into two groups of at most $t$ each. Copy the first word on one group and the second word on the other. Keep their common readings everywhere else. Either answer could have produced the result. $\square$

A missing position costs one unit of distance because both explanations discard the same position. A wrong reading costs two because each explanation can blame a different position.

#### Which bit gets protection?

Two bits $a,b$ generate four readings $F(a,b)=(a,a,a,b)$. The words are `0000`, `0001`, `1110` and `1111`. Here are three jobs the same bank might do.

| Required answer | Closest conflicting pair | $d_T$ | Can it correct one error? |
|---|---|---:|---|
| $a$ | `0000` and `1110` | 3 | Yes, by a majority of the first three |
| $b$ | `0000` and `0001` | 1 | No |
| $(a,b)$ | `0000` and `0001` | 1 | No |

Suppose one position is erased and one remaining reading may be wrong. Can you infer $a$ from `0?11`?

<details>
<summary><strong>Find the two explanations</strong></summary>

Both `0001` and `1111` fit. In the first case the third reading changed. In the second case the first reading changed. With $s=t=1$ the theorem requires distance 4. A fourth copy of $a$ supplies it.

</details>

#### How can five extra readings protect thirteen bits?

Tripling every bit of a 13-bit message would take 39 readings. A **parity check** lets one extra reading help with several bits. Arithmetic is modulo two, so a check passes if an even number of the selected bits are 1.

Choose a matrix $P_{\mathrm{check}}$ whose 18 columns are the five-bit binary labels of positions 1 through 18, with the low bit first. Require every valid column vector $c$ to satisfy $P_{\mathrm{check}}c=0$. The columns numbered $1,2,4,8,16$ form the identity. Fill the other 13 positions with any message, then fill these five positions to make the checks pass.

The list of check results for a received word $y$ is the **syndrome** $P_{\mathrm{check}}y$. A single flip at position $j$ adds precisely column $j$ to the zero syndrome. Every column is different and none is zero, so the syndrome identifies the position. For example, $(0,1,1,0,0)^\top$ means $2+4=6$.

No change in one or two positions can preserve all the checks. Changing positions 1, 2 and 3 together can, since their three labels sum to zero modulo two. Thus the minimum distance is exactly 3. The notation $[18,13,3]_2$ records length, number of message bits and minimum distance, with subscript 2 for the binary alphabet. This is a shortened Hamming code.

**Could four extra bits do it?** For 17 readings each message would need 18 possible reports, counting the clean report and one flip at each position. Those sets must be disjoint. But $2^{13}\cdot18>2^{17}$, so even a nonlinear binary encoder cannot fit them all.

#### Check the decoder on every allowed error

For two errors, Theorem 5.1 requires distance at least 5. One simple way to reach it is to store the whole 18-bit word twice. This doubles the distance to 6. The decoder checks the first half and compares the two halves bit by bit. This construction demonstrates recovery without trying to minimize storage.

The lab first checks the two real projections. In the binary calculation, words are rows, so `P_check` holds the transpose of the check matrix. For any valid word $c$ and error pattern $e$ the syndrome is $P_{\mathrm{check}}(c+e)=P_{\mathrm{check}}e$. This lets us test every allowed pattern using one word.

<a id="lab-c"></a>

```python
import numpy as np

# Compare one projection with two.
x, y = np.array([1, 0]), np.array([0, 1])
P = np.array([[1, 1], [1, -1]])
assert P[0] @ x == P[0] @ y and np.linalg.norm(P @ (x - y)) > 0

# The second bank checks the first half and compares the two halves.
P_check = (np.arange(1, 19)[:, None] >> np.arange(5)) & 1
I18 = np.eye(18, dtype=int)
P_check2 = np.block([[P_check, I18], [0 * P_check, I18]])

for A, t in [(P_check, 1), (P_check2, 2)]:
    n = len(A)
    E = np.eye(n + 1, n, dtype=int)  # Single flips, then no flip
    if t == 2:
        i, j = np.triu_indices(n, 1)
        E = np.vstack([E, E[i] ^ E[j]])  # Every pair of flips
    table = {s.tobytes(): e for s, e in zip(E @ A % 2, E)}
    assert len(table) == len(E)  # Each pattern has its own syndrome.
    word = np.tile([1, 1, 1] + 15 * [0], n // 18)
    assert np.all(word @ A % 2 == 0)
    corrupted = word ^ E
    recovered = corrupted ^ np.stack([table[s.tobytes()] for s in corrupted @ A % 2])
    assert np.all(recovered == word)
    print(f"n={n:2d} probes | corrects t={t} errors | exhaustively verified {len(E)} patterns")
```

The program finds 19 distinct syndromes for zero or one error in 18 positions. For 36 positions it finds $1+36+\binom{36}{2}=667$ for zero, one or two errors. Outside the promised range, a syndrome can point to a valid but wrong word. Problem 2.3 gives an example.

The project’s `Signs.lean` proves one-error recovery for a related 18-reading bank of signed queries. It uses the label 28 in place of 15, which makes the all-ones word valid. This distinction matters if you compare the query masks with the columns used here. `Recovery.lean` proves a deletion argument for full-state recovery. The proof of Theorem 5.1 also covers nonlinear banks, arbitrary alphabets and targets that can assign the same answer to several states.

<a id="section-how-many-records-pass-every-check"></a>

#### How many records pass every check?

Suppose two sensors each agree with a reference on nine of ten records. Their reports could look like either row below.

| Records missed by A | Records missed by B | Records passing both |
|---|---|---:|
| 10 | 10 | 9 |
| 10 | 1 | 8 |

Knowing which records failed matters. Ten sensors that miss ten different records leave no record that passes all ten checks, although every sensor scores 90%.

Let $S_i$ contain the records passed by sensor $i$ out of $n$ records. A record fails the joint test if it belongs to the union of the failure sets. Counting those failures separately gives the bound `CODE.U2-A`,
$$\left|\bigcap_{i=1}^m S_i\right|\ge\max\left\{0,\ n-\sum_{i=1}^m(n-|S_i|)\right\}.$$
It is sharp. Place failures on fresh records until all failures are assigned or every record has failed at least once. In the latter case, any remaining failures can overlap. No assumptions about independence are needed.

Sometimes a test examines a random combination $u_0+\gamma u_1$ of two tables. For example, it might check the distance to a table of low-degree polynomial values, as in a Reed–Solomon code. A **proximity gap** bounds the chance of passing when the tables lack a common structured explanation on enough of the same positions. To interpret such a claim, we need the code, the distribution of $\gamma$, the acceptance rule and the probability bound. The intersection count above alone gives no such probability.

<a id="section-which-polynomial-measurements-distinguish-the-inputs"></a>

#### Which polynomial measurements distinguish the inputs?

Over the two-element field $\mathbb F_2$, the polynomials $X$ and $X^2$ give the same values at both available inputs, 0 and 1. To distinguish formal polynomials one can also record coefficients after a shift. The binomial theorem gives, for $f(X)=\sum_{i=0}^n a_i X^i$,
$$f(X+T)=\sum_{j=0}^n D^{[j]}f(X)\,T^j,\qquad D^{[j]}f(X)=\sum_{i=j}^n\binom ij a_i X^{i-j}.$$
The coefficient $D^{[j]}f$ is the order-$j$ **Hasse derivative** (`CODE.U3-A`). Over the reals it equals $f^{(j)}/j!$. In arithmetic modulo two, division by $2!$ is impossible, but the binomial expansion still gives
$$(X+T)^2=X^2+T^2\pmod 2.$$

| Polynomial | Values at 0 and 1 | First derivative | Second ordinary derivative | Coefficient of $T^2$ |
|---|---|---|---|---|
| $X$ | 0, 1 | 1 | 0 | 0 |
| $X^2$ | 0, 1 | 0 | 0 | 1 |

The first derivative already distinguishes these two polynomials. The last column explains why a second derivative taken in the usual way loses the quadratic coefficient. Even the zero polynomial has the same ordinary derivatives of every positive order as $X^2$.

<details>
<summary><strong>How a list of coefficients records multiplicity</strong></summary>

At a point $a$, expand $f(a+T)$. The first $r$ coefficients, starting at order zero, vanish exactly when $T^r$ divides $f(a+T)$. Replacing $T$ by $X-a$ shows that $(X-a)^r$ divides $f(X)$. This is what it means for $a$ to be a root of multiplicity at least $r$. The list of coefficients through order $r-1$ is sometimes called a jet. This calculation by itself gives no probability bound for a randomized test.

</details>

Hamming distance charges the same amount for a reading off by a millionth and one off by a thousand. If a sensor specification instead gives the size of the possible error, we can ask how much the answer changes for each unit of that error.

<a id="section-sources-and-contributions-for-chapter-5"></a>

#### Sources and contributions for Chapter 5

**What we contribute.** The chapter translates function correction into a test for a sensor bank and pairs it with a check of how many records all sensors accept together. The project contributes the signed-query implementation and the worked tests for the short and doubled banks.

##### Earlier and related work

- [Richard W. Hamming (1950), Error Detecting and Error Correcting Codes](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf). Minimum distance, parity checks and single-error correction. The lab selects 18 columns of a binary Hamming check matrix and repeats each codeword for its 36-symbol example.
- [Andreas Lenz, Rawad Bitar, Antonia Wachter-Zeh and Eitan Yaakobi (2021 preprint, 2023 journal), Function-Correcting Codes](https://arxiv.org/abs/2102.03094). Definition 1 already requires distance at least 2t + 1 only between inputs with different function values in a systematic binary code. Theorem 5.1 allows a general measurement map and adds the usual erasure argument.
- [Maurice Fréchet (1935), Généralisation du théorème des probabilités totales](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/25/0/93246/generalisation-du-theoreme-des-probabilites-totales). Classical bounds on joint events given their marginals. CODE.U2-A follows immediately from Boole’s union bound on the complements and the trivial lower bound zero.
- [Irving S. Reed and Gustave Solomon (1960), Polynomial Codes Over Certain Finite Fields](https://epubs.siam.org/doi/abs/10.1137/0108018). Source of the polynomial evaluation code in the example. A randomized test needs its own probability bound.
- [Swastik Kopparty, Shubhangi Saraf and Sergey Yekhanin (2011), High-Rate Codes with Sublinear-Time Decoding](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf). Section 3, Definition 5 gives the Hasse derivative by coefficient extraction in a formal shift. Problem 2.2(c) uses the univariate version in characteristic two.

##### Project records

- [LocalSymmetry / Gnomon (2026), Signs.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean). Theorems `systematic`, `decode`, `unique` and `query_columns` treat the project’s 13-bit single-mode message and 18 signed queries. Theorem `length_bound` checks the counting bound for shorter words. The doubled bank is a separate example.
- [LocalSymmetry / Gnomon (2026), Recovery.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean). IWSP.deletion_iff_unique and four_iff_two connect deletion injectivity to full-state uniqueness. The proof in the chapter applies the argument to target-distinct pairs and also allows known erasures.

---

<a id="chapter-6"></a>

## Chapter 6 · Why Some Recoverable Answers Are Practically Unrecoverable
### *Noise in a particular answer and the value of an extra measurement*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]` · `[FAILED GATE]`

[Sources and contributions](#sources-and-contributions-for-chapter-6)

Two meters read 3.000 and 3.002. The first reports $x_1+x_2$. The second adds a thousandth of $x_2$ to that sum. Taking the readings at face value gives $x_2=2$. If the last digit of the second reading changes by one, the estimate changes by a whole unit.

Write $y=A_\epsilon x+\eta$, where $\epsilon$ is the gap between the meters and $\eta$ is the error in the readings. The matrix and its inverse at $\epsilon=0.001$ are
$$A_\epsilon=\begin{pmatrix}1&1\\1&1+\epsilon\end{pmatrix},\qquad A_{0.001}^{-1}=\begin{pmatrix}1001&-1000\\-1000&1000\end{pmatrix}.$$
The determinant of $A_\epsilon$ is $\epsilon$. Any nonzero gap gives a unique noiseless solution, but the two answers below respond quite differently to noise.

| Desired quantity | Estimate from the readings $y$ | Error |
|---|---|---|
| $x_1+x_2$ | $y_1$ | $\eta_1$ |
| $x_2$ | $(y_2-y_1)/\epsilon$ | $(\eta_2-\eta_1)/\epsilon$ |

With independent centered errors of standard deviation 0.01 in each meter, the standard deviation of the error in $x_2$ is $0.01\sqrt{2}/0.001\approx14.14$. Its mean squared error is two million times the variance of one reading.

Now change the noise specification. Give the **whole error vector** a length of 0.01 and allow it to point in any direction. Predict which direction will do the most damage to the estimate of $x_2$.

<a id="figure-noise"></a>

**[Figure 6.1 · Which way should you push the two readings?](../docs/ch06.html#fig-noise)**

![Which way should you push the two readings?](figures/noise.png)

Give the noise vector length 0.01. At a sensor gap of 0.001, equal errors cancel in the estimate of x₂. Opposite errors of size 0.01/√2 change it by 14.14. The sum x₁ + x₂ is the first reading and its error never exceeds 0.01. At zero gap, averaging the duplicate readings tightens that bound to 0.01/√2, while the worst possible error on x₂ becomes infinite.

The largest difference $|\eta_2-\eta_1|$ is $0.01\sqrt{2}$, by Cauchy–Schwarz. The same number 14.14 now measures a worst-case error. In the first calculation the variance of a weighted sum of independent errors uses the sum of the squared weights. In the second, the error is greatest when the noise points along the vector of weights.

#### Could another decoder do better?

Take $n$ readings of $m$ unknowns. The matrix $A$ has size $n\times m$ and the required answer is $Bx$. A decoder $D$ sees $z=Ax+\eta$. For each decoder, take the supremum of its error over all states and all errors of length at most $\delta$. The **minimax error** is the infimum of those worst cases over all decoders.
$$R_\delta^\star=\inf_D\sup_{x\in\mathbb R^m,\,\|\eta\|_2\le\delta}\|D(Ax+\eta)-Bx\|_2.$$

<a id="theorem-6-1"></a>

> **Theorem 6.1 (Linear target recovery, `U.2-L`).**
> For a linear measurement and a linear target, the minimax error over all decoders, including nonlinear ones, is
> $$R_\delta^\star=\begin{cases}\delta\|BA^\dagger\|_2,&\ker A\subseteq\ker B,\\+\infty,&\text{otherwise}.\end{cases}$$
> Here $A^\dagger$ is the Moore–Penrose pseudoinverse and the matrix norm is the largest singular value.

*Proof.* If a vector $v$ lies in the nullspace of $A$ but $Bv\ne0$, the two states $\pm tv$ give identical readings with no noise. Their answers get arbitrarily far apart as $t$ grows.

Otherwise $x-A^\dagger Ax$ lies in $\ker A$ and hence in $\ker B$. Thus $BA^\dagger A=B$. The decoder $D(z)=BA^\dagger z$ has error $BA^\dagger\eta$, of norm at most $\delta\|BA^\dagger\|_2$.

To see why this bound is best possible, choose a unit vector $u$ attaining $\|BA^\dagger u\|_2=\|BA^\dagger\|_2$. Consider two states and two errors,
$$x_\pm=\pm\delta A^\dagger u,\qquad \eta_\pm=\mp\delta AA^\dagger u.$$
The errors are allowed because $AA^\dagger$ is an orthogonal projection. Both readings are zero. The two answers are $2\delta\|BA^\dagger\|_2$ apart, so the larger of the two errors must be at least half this distance (Theorem 1.1). $\square$

#### Which singular values matter?

For a single target $\ell^\top x$, a weighted sum $u^\top z$ is exact without noise precisely when $A^\top u=\ell$. Its maximum error under the noise bound is $\delta\|u\|_2$. The smallest possible amplification is
$$\kappa(A,\ell)=\inf_{A^\top u=\ell}\|u\|_2=\begin{cases}\|(A^\top)^\dagger\ell\|_2,&\ell\in\operatorname{row}(A),\\+\infty,&\text{otherwise}.\end{cases}$$
Test the row space first. With $A=(1\ \ 0)$ and $\ell=(0,1)^\top$, the pseudoinverse alone returns a vector of norm zero, even though $x_2$ could take any value.

In the singular value decomposition $A=U\Sigma V^\top$, let $v_i$ be the right singular vector for a positive singular value $\sigma_i$. For a recoverable target, the pseudoinverse divides each component by the corresponding $\sigma_i$. Squaring and adding gives
$$\kappa(A,\ell)^2=\sum_{\sigma_i>0}\frac{(v_i^\top\ell)^2}{\sigma_i^2}.$$
For a unit target, the squared projections sum to 1. If $A$ has full column rank, the largest possible amplification is $1/\sigma_{\min}(A)$, attained by taking $\ell$ along a right singular vector for that smallest singular value.

For example, $A=\operatorname{diag}(2,0.2)$ maps the unit circle to an ellipse with semiaxes 2 and 0.2. Its condition number is 10. The amplification is $1/2$ for $x_1$ and $5$ for $x_2$. What is it for $(x_1+x_2)/\sqrt2$?

<details>
<summary><strong>Combine the two directions</strong></summary>

Each squared projection is $1/2$. The amplification is $\sqrt{(0.5^2+5^2)/2}\approx3.55$. A small singular value matters in proportion to the target's component in that direction.

</details>

Ridge regression replaces $1/\sigma_i$ by $\sigma_i/(\sigma_i^2+\lambda)$ for $\lambda>0$. It reduces amplification at the cost of shrinking even noiseless signals. With unrestricted states, any nonzero bias along a direction can be scaled up without bound. To justify that trade one needs a size restriction or a distribution for the states.

#### Why do two extra rows matter?

Suppose the rows themselves are random. Draw an $n\times m$ matrix $A$ with independent standard normal entries and set $r=n-m\ge0$. Choose a fixed unit target $\ell$ before seeing the matrix. Among linear unbiased estimates, the one with the smallest coefficient norm has conditional mean squared error $\kappa^2$ when reading errors are centered, independent of the design and have identity covariance.

To calculate this norm, rotate the coordinates so that $\ell=e_1$. Standard Gaussian rows have the same law after rotation. Write $a$ for the first column of $A$, and project it perpendicular to the other columns to get $a_\perp$. An exact linear estimate of $x_1$ needs weights orthogonal to every other column and must satisfy $u^\top a=1$. On that perpendicular space $u^\top a=u^\top a_\perp$, so the shortest choice is
$$u=\frac{a_\perp}{\|a_\perp\|_2^2},\qquad \kappa^2=\frac1{\|a_\perp\|_2^2}.$$
The other $m-1$ columns span $m-1$ dimensions almost surely. Conditional on them, the remaining $r+1$ components of $a$ in an orthonormal basis are independent standard normals. The sum of their squares has a chi-square distribution. Thus
$$\kappa(A,\ell)^2\ \overset{d}{=}\ \frac1{\chi^2_{r+1}}.$$

| Surplus $r$ | Mean amplification $\mathbb E[\kappa]$ | Mean squared amplification $\mathbb E[\kappa^2]$ |
|---:|---:|---:|
| 0 | Infinite | Infinite |
| 1 | Finite | Infinite |
| 2 | Finite | 1 |
| $r>2$ | Finite | $1/(r-1)$ |

<details>
<summary><strong>Which moments exist?</strong></summary>

For $\nu=r+1$, the density of the sum of squares is proportional to $z^{\nu/2-1}e^{-z/2}$ on $z>0$. To average $\kappa^p$, multiply by $z^{-p/2}$. The exponential controls the integral at infinity. Near zero the power is $(\nu-p)/2-1$, which must exceed $-1$ for the integral to converge. Thus $\mathbb E[\kappa^p]$ is finite precisely for $p<r+1$ when $p>0$.

For $\nu>2$, integration by parts gives
$$\int_0^\infty z^{\nu/2-1}e^{-z/2}\,dz=(\nu-2)\int_0^\infty z^{\nu/2-2}e^{-z/2}\,dz.$$
The ratio of the second integral to the first is $\mathbb E[\kappa^2]=1/(\nu-2)$.

</details>

The following experiment repeats the fit for 4,000 independent designs at each surplus. Compare the median with the maximum.

<a id="lab-d"></a>

```python
import numpy as np

rng = np.random.default_rng(42)
m = 10
ell = np.zeros(m)
ell[0] = 1.0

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

With this seed the largest $\kappa^2$ is about $2.27\times10^8$ at $r=0$ and $104.4$ at $r=2$. Even the second case has an infinite variance for $\kappa^2$, because a fourth moment of $\kappa$ would require $r+1>4$. A sample maximum alone cannot establish that a moment is finite.

<a id="section-what-if-each-sensor-can-see-only-part-of-the-state"></a>

#### What if each sensor can see only part of the state?

One family of sensors can measure any combination of $x_1,x_2$. Another can measure any combination of $x_2,x_3$. Suppose all rows are independent Gaussian draws with positive variance in every direction of their allowed planes. Five readings leave two extra rows for three unknowns. Can they give a finite mean squared amplification for every direction?

Imagine assigning two rows to the first family and three to the second. If $x_2$ and $x_3$ were known, only those first two rows would say anything about $x_1$. For standard normal coefficients, that is a one-dimensional problem with just one surplus row. Even with this extra knowledge, its expected squared amplification is infinite. Reversing the allocation gives the same problem for $x_3$. We need at least three rows on each side.

For the general calculation, let $J$ index the $k$ families. Family $j$ supplies $b_j$ independent Gaussian rows in a fixed subspace $W_j$ of $\mathbb R^m$. Each row has full support in its subspace, the families are independent, and together the subspaces span $\mathbb R^m$. Write
$$W(S)=\sum_{j\in S}W_j,\qquad d(S)=\dim W(S),\qquad b(S)=\sum_{j\in S}b_j.$$
A **cut** separates a set $T$ of families from the rest. Its private dimension
$$c(T)=m-d(J\setminus T)$$
counts independent directions invisible to every measurement outside $T$. In the two-plane example each singleton cut has private dimension 1 and the full set has private dimension 3.

Allow up to $s$ known erasures. Write $A_{-D}$ for the matrix remaining after deleting the rows in $D$. The greatest amplification over unit targets and allowed erasures is
$$K_s(A)=\max_{|D|\le s}\frac1{\sigma_{\min}(A_{-D})},$$
with value $+\infty$ if any surviving matrix lacks full column rank.

**The Gaussian family rule (`U.5`).** For $p>0$, the Gnomon result for this model is
$$\mathbb E[K_s^p]<\infty\quad\Longleftrightarrow\quad b(T)\ge c(T)+s+\lfloor p\rfloor\quad\text{for every }T\text{ with }c(T)>0.$$
With $p=0$ we use the right side for almost-sure recovery after erasures. In the two-plane example $p=2$ and $s=0$ impose lower bounds of three rows per family and five from the full cut. Three in each family satisfy all the inequalities. The proof below covers overlapping families as well as separate blocks.

**Why skip cuts with $c(T)=0$?** Suppose both families measure the same scalar. With one erasure, three independent standard Gaussian rows give finite mean amplification. Every surviving pair has this property, so the maximum over the three pairs does too. Two rows would leave a single Gaussian after an erasure, with infinite mean reciprocal magnitude. Charging each singleton for protection would demand four rows, even though neither family measures anything private.

<a id="section-where-should-five-extra-rows-go"></a>

#### Where should five extra rows go?

In the project’s `even30.json` example, five families together measure 26 dimensions. Each family has two private dimensions. Start with six rows per family. Erasing four readings from any one family leaves just two for its private directions.

An extra five rows buy a seventh row for every family, bringing the total to 35. Could a *larger* budget make up for neglecting the first family? Spend eight extra rows on the other four, two per family, for a total of 38.

The smallest surplus
$$r_{\min}=\min_{c(T)>0}\bigl[b(T)-s-c(T)\bigr]$$
determines which moments of $K_s$ exist. The last column reports a separate measurement from `STABLE-CUT-04`, part C. For each of five paired seeds, the experiment drew rows in the family subspaces and found the largest amplification after four deletions for a single target, the three-sign interaction $m_{123}$. The column gives the median of these five maxima.

| Total | Rows by family | $r_{\min}$ | Moments of $K_s$ | Median for $m_{123}$ |
|---:|---|---:|---|---:|
| 30 | 6, 6, 6, 6, 6 | 0 | Infinite mean | 922,531 |
| 35 | 7, 7, 7, 7, 7 | 1 | Finite mean, infinite second moment | 61.95 |
| 38 | 6, 8, 8, 8, 8 | 0 | Infinite mean | 21.61 |
| 40 | 8, 8, 8, 8, 8 | 2 | Finite second moment | 10.62 |

In the 38-row allocation the first family still has only six rows. Yet the projection of $m_{123}$ onto its private directions has norm about $8.2\times10^{-17}$ in the numerical calculation. On this target the observed median improves over 35 rows even as the guarantee across *all* targets gets weaker.

For a target private to the first family, the study compared the ratio of the 38-row to the 35-row amplification within each seed. The median ratio was 1.458, above the primary threshold of 1. The two stronger predictions failed. The median was below 2 and only three of the five ratios exceeded 1. A moment threshold does not give a ranking on every draw.

#### How many rows are enough?

If every family has a positive private dimension, the minimum total row budget is given by the upper Dilworth truncation
$$N_s^{(p)}=\max_{\text{partitions }\pi\text{ of }J}\sum_{T\in\pi}\bigl(c(T)+s+\lfloor p\rfloor\bigr).$$
Each partition gives a lower bound by adding the demands on disjoint groups. In the five-family example the singleton groups already require 30, 35 and 40 rows for $p=0,1,2$ respectively. The balanced allocations in the table attain these bounds.

<details>
<summary><strong>Why one partition accounts for the whole cost</strong></summary>

Set $g(T)=c(T)+s+\lfloor p\rfloor$ for nonempty $T$. The dimension function satisfies
$$d(A)+d(C)\ge d(A\cup C)+d(A\cap C)$$
because $W(A\cap C)\subseteq W(A)\cap W(C)$ and dimensions add by inclusion and exclusion for two subspaces. Taking complements and subtracting from $m$ makes $c$ supermodular, as in the entropy argument in Chapter 4. Consequently $g$ is supermodular for **intersecting** pairs.

Choose any feasible integer allocation and remove rows one at a time while all demands remain satisfied. When this stops, each family lies in a tight set $T$ with $b(T)=g(T)$. Otherwise we could remove another row from that family, whose singleton demand is positive.

If tight sets $A,C$ intersect, then
$$b(A)+b(C)=b(A\cup C)+b(A\cap C)\ge g(A\cup C)+g(A\cap C)\ge g(A)+g(C).$$
The endpoints agree, so the union is tight. Merge intersecting tight sets until the resulting sets partition $J$. Their demands sum to the number of rows left. This attains a partition lower bound. $\square$

</details>

#### What changes if we need just one answer?

Suppose three rows measure the first coordinate and one row measures the second, each with an independent standard Gaussian coefficient. There are no erasures. The squared amplification for $x_1$ has mean 1. For $x_2$ even the mean amplification is infinite. A specification that protects every answer can overprice an easy one.

To price a fixed nonzero target $\ell$, define the surplus of a collection $S$ and the union of the collections with greatest surplus by
$$F_b(S)=b(S)-d(S),\qquad S_*=\bigcup\{S:F_b(S)=\max_{R\subseteq J}F_b(R)\}.$$
Because $F_b$ is supermodular, the union of two maximizers is again a maximizer. This makes $S_*$ the unique largest maximizer, called the **saturated core**. The fixed target is recoverable almost surely exactly when $\ell\in W(S_*)$. For such a target and no erasures, the Gnomon exponent is
$$q_*(b;\ell)=1+F_b(S_*)-\max_{\substack{R\subseteq S_*\\\ell\notin W(R)}} F_b(R).$$
The moment $\mathbb E[\kappa(A,\ell)^p]$ is finite precisely for $0<p<q_*(b;\ell)$. Look at the best surplus among collections in the core that still cannot measure the target. The drop from the maximum surplus, plus one, is the threshold.

In the example, the full collection has surplus $4-2=2$. Excluding $x_1$ leaves at best the second family, with surplus zero, so $q_*=3$. Excluding $x_2$ allows the first family, with surplus $3-1=2$, so $q_*=1$. These are the thresholds from the chi-square calculation.

The proof that follows treats the two questions together. For all targets, a small singular value is dangerous in any direction. For one target, the nearly invisible direction must also move that answer.

<details>
<summary><strong>Proof of the Gaussian thresholds, step 1. Count directions with small readings</strong></summary>

First take no erasures and suppose $F_b(J)=n-m$ is maximal, where $n=b(J)$. This means $b(T)\ge c(T)$ for every $T$. Use one of two functions $a$ to measure how much a direction matters. Normalize $\ell$ to length 1 in the second case, which does not change which moments are finite.

| Quantity | $a(x)$ | Collections $S$ to include in the maximum $G$ |
|---|---|---|
| All targets | $\lVert x\rVert_2$ | $d(S)<m$ |
| One target | $\lvert\ell^\top x\rvert$ | $\ell\notin W(S)$ |

Let $G$ be the maximum of $F_b(S)$ over the indicated collections and put $r=n-m-G\ge0$. We will bound
$$Z=\sup_{a(v)>0}\frac{a(v)}{\|Av\|_2},$$
using infinity when the denominator is zero. In the first case $Z=K_0$. For a full-rank design in the second case $Z=\kappa(A,\ell)$, since the minimum-norm vector $u$ with $A^\top u=\ell$ belongs to the column space of $A$ and $|\ell^\top v|=|u^\top Av|$. Choosing $Av=u$ attains the Cauchy–Schwarz bound.

**A thin cylinder.** Fix an integer $L\ge2$. Suppose $Z>2^L$. Some unit vector $v$ then has $\|Av\|_2<2^{-L}a(v)$. Group candidates by the size of $a(v)$, taking $2^{-j-1}<a(v)\le 2^{-j}$, $j\ge0$. Put $N=L+j$ and $\rho=2^{-N}$.

Here $C$ and $c$ denote positive constants that may change from line to line and depend on the fixed row laws, spaces, counts and target. Except on an event of probability at most $C\exp(-cL^2)$, the operator norm of $A$ is at most $L$ by the Gaussian tails of its finitely many entries. On this event of bounded norm, thicken the segment from $v$ to $2v$ by adding perpendicular vectors of length at most $\rho/L$. Every point $x$ in the resulting cylinder satisfies
$$\|x\|_2\le3,\qquad a(x)\ge2^{-j-2},\qquad\|Ax\|_2\le3\rho.$$
Indeed, $a$ changes by at most the added length and the readings by at most $L$ times that length. This cylinder has volume $c_m(\rho/L)^{m-1}$. Therefore the probability of finding such a $v$ with bounded matrix norm is at most the expected volume of the displayed region divided by the cylinder volume. This step lets us integrate over **fixed** points $x$ even though $v$ depends on $A$.

**Group projections by powers of two.** Let $P_i$ project onto $W_i$. For each $x$ in the ball of radius 3, choose the largest integer $h_i$ between 0 and $N$ with $\|P_i x\|_2\le3\cdot2^{-h_i}$. At level $l=1,\ldots,N$, take $S_l=\{i:h_i\ge l\}$.

For a fixed $x$ and $h_i<N$, a row in family $i$ gives a Gaussian reading with standard deviation at least a positive constant times $\|P_i x\|_2$, which exceeds $3\cdot2^{-h_i-1}$. Its density is bounded by $C2^{h_i}$. The probability that its magnitude is at most $3\rho$ is at most $C2^{h_i-N}$. At $h_i=N$ the bound 1 suffices. Independence gives an upper bound for all the readings together,
$$C2^{-nN+\sum_i b_i h_i}=C2^{-nN+\sum_{l=1}^N b(S_l)}.$$

The volume of the points with these $h_i$ is at most
$$C2^{-\sum_{l=1}^N d(S_l)}.$$
To see this, visit the families in decreasing order of $h_i$. For each possible family order, fix a basis by adding unit vectors from each successive family until the basis spans all spaces visited. Every added vector has inner product with $x$ bounded in magnitude by $3\cdot2^{-h_i}$. These inner products are coordinates in an invertible linear change of variables. A vector added at level $h_i$ contributes a factor $2^{-h_i}$ to the box volume, a factor of $1/2$ for each level from 1 to $h_i$. At level $l$ exactly $d(S_l)$ vectors contribute. All basis constants are bounded because only finitely many family orders occur.

**Combine probability and volume.** Integrating the pointwise probability over each group bounds its expected volume by
$$C2^{-nN+\sum_{l=1}^N F_b(S_l)}.$$
At every level $F_b(S_l)\le n-m$. Once $l>j+C_0$, the stronger bound $F_b(S_l)\le G$ applies. Indeed, if $W(S_l)$ spans the whole space in the first case, or contains $\ell$ in the second, then the small projections imply $a(x)\le C2^{-l}$. Expand the coordinate vectors or $\ell$ in a basis from those families. There are finitely many subsets, so one constant works for all of them. This contradicts $a(x)\ge2^{-j-2}$ for a sufficiently large fixed $C_0$.

Thus at least $L-C_0$ levels gain the extra factor $2^{-r}$. Summing over at most $(N+1)^k$ groups bounds the expected volume by $C(N+1)^k2^{-mN-rL}$. Dividing by the cylinder volume bounds the probability for band $j$ and bounded matrix norm by
$$C L^{m-1}(1+L+j)^k 2^{-j-(1+r)L}.$$
Sum over $j\ge0$ and add back the exceptional Gaussian tail. Since $\sum_{j\ge0}(1+j)^k2^{-j}$ converges and $1+L+j\le(1+L)(1+j)$, we obtain
$$\Pr(Z>2^L)\le C(1+L)^{m-1+k}2^{-(1+r)L}.$$
In particular, applying this bound to $K_0$ shows that $A$ has full column rank almost surely.

</details>

<details>
<summary><strong>Step 2. Construct a matching obstruction and allow erasures</strong></summary>

Keep the notation of step 1. Choose a collection $R$ attaining $G$ and put $V=W(R)^\perp$, of dimension $h=m-d(R)>0$. On $V$ all rows from $R$ vanish. The remaining $n-b(R)=h+r$ rows project onto a spanning set of $V$ almost surely, by full rank.

Choose $h-1$ of those rows whose projections are independent and let $v$ be a unit normal to them within $V$. We can fix the indices in advance so that $a(v)\ge c_0>0$ on an event of positive probability determined by just those rows. For all targets, $a(v)=1$. For one target, the projection of $\ell$ onto $V$ is nonzero. In any projected basis, omit a vector with a nonzero coefficient in that projection. The normal then satisfies $a(v)>0$. Since there are finitely many choices of indices, one choice works with positive probability. For that choice, some event $a(v)\ge 1/q$ with positive integer $q$ must have positive probability too. If $h=1$, no rows need to be chosen.

Conditional on the selected rows, $r+1$ independent rows remain. Each has probability at least $c2^{-L}$ of giving a reading on $v$ of magnitude less than $c_0 2^{-L}/\sqrt{r+1}$. For a zero projection the reading is zero. Otherwise first normalize the projection of $v$ into the subspace of that family. Gaussian densities on these unit directions have a uniform positive lower bound near zero, by full support and compactness. Scaling the projection back only helps.

Together these readings give $\|Av\|_2<2^{-L}a(v)$. Including the positive probability of the initial event gives
$$\Pr(Z>2^L)\ge c\,2^{-(1+r)L}.$$
By integrating $\Pr(Z>t)$ against $p t^{p-1}$ on successive intervals $[2^L,2^{L+1}]$, the two bounds imply $\mathbb E[Z^p]<\infty$ exactly when $p<1+r$ for $p>0$. The lower bound gives divergence at equality.

For all targets, taking $T=J\setminus R$ gives $r=\min_{c(T)>0}(b(T)-c(T))$. If some $b(T)<c(T)$, the rows in $T$ cannot span the $c(T)$ private directions, so recovery already fails. Otherwise $F_b(J)$ is maximal, as assumed in step 1.

Now allow up to $s$ deletions. A maximum of finitely many nonnegative random variables has finite $p$-th moment precisely when each does. For any fixed cut we can remove up to $s$ of its rows, down to zero. Thus the worst remaining count on that cut is $\max\{b(T)-s,0\}$. On positive cuts this must be at least $c(T)+\lfloor p\rfloor$, giving the stated rule. $\square$

</details>

<details>
<summary><strong>Step 3. Why a fixed target uses the saturated core</strong></summary>

The rows in $S_*$ span $H_*=W(S_*)$ almost surely. Indeed, restrict the coordinates to $H_*$ and apply step 1 to these families, where the full set maximizes the surplus. If $H_*=\{0\}$ the claim is immediate.

Project the exterior families onto $H_*^\perp$. For every nonempty set $T$ of these families, the sum of their projected subspaces has dimension
$$d(S_*\cup T)-d(S_*)>b(T),$$
since otherwise $S_*\cup T$ would do at least as well as $S_*$. Even after projecting away one further fixed direction, every subset of exterior rows has available subspaces whose sum has dimension at least the size of that subset.

**Why this implies independence.** Suppose a list of subspaces satisfies this dimension condition, one subspace per row. Draw the first row. For each subset of remaining rows with dimension exactly equal to its size, the first row's subspace cannot lie in their sum, by the condition applied to that subset plus the first row. The draw avoids all these finitely many sums almost surely. After projecting away the first row, the tight subsets keep their dimensions and the others lose at most one. The condition persists, so induction proves linear independence almost surely.

Thus no nontrivial combination of exterior rows lies in $H_*$. In any exact linear estimate of a target in $H_*$, all exterior weights must vanish. For a fixed target outside $H_*$, project away its component perpendicular to $H_*$. The exterior rows remain independent after both projections. They cannot combine to give that component, so recovery fails almost surely.

For a target in the core, steps 1 and 2 on $H_*$ give $1+r=q_*(b;\ell)$. With erasures, repeat the calculation for each surviving allocation, recomputing the core each time. Any failure of recovery rules out a finite moment. Otherwise the smallest surviving exponent is the threshold. $\square$

</details>

A related effect appears in ridgeless regression, which uses the minimum-norm least-squares fit. With two independent orthogonal Gaussian blocks, isotropic test inputs and independent noise of positive variance, prediction variances add. Suppose one block has 100 samples and 100,000 features, the other four samples and four features. The square block alone makes the expected prediction variance infinite. Each block can reach its own interpolation threshold, a source of multiple peaks in a double descent curve.

The meters at the start of the chapter take two linear projections. A neuron applies a nonlinear function to a projection. If we compare two populations by the average response of the neuron, can its choice of function make them indistinguishable in every direction?

<a id="section-sources-and-contributions-for-chapter-6"></a>

#### Sources and contributions for Chapter 6

**What we contribute.** The chapter connects a target-specific recovery bound to sensor allocation after erasures. The Gnomon treatises state the Gaussian thresholds for overlapping families and individual targets. This chapter derives them by grouping small projections by powers of two. The paired experiment and the calculation in Problem 2.4 illustrate how the value of an extra row depends on the target.

##### Earlier and related work

- [Roger Penrose (1955), A generalized inverse for matrices](https://doi.org/10.1017/S0305004100030401). The generalized inverse and its projection identities underlie the decoder in Theorem 6.1. E. H. Moore’s earlier work is also recognized in the name Moore–Penrose inverse.
- [Simon Foucart and Chunyang Liao (2021 preprint), Optimal Recovery from Inaccurate Data in Hilbert Spaces: Regularize, but what of the Parameter?](https://arxiv.org/abs/2111.02601). Section 1.1 places bounded observation errors and worst-case reconstruction in the optimal recovery literature. Theorem 6.1 here takes unrestricted finite-dimensional states and proves the simple case directly.
- [John I. Marden (2015), Multivariate Statistics: Old School](https://sites.stat.washington.edu/people/mdperlma/542%20Multivariate%20Analysis%20Material/Marden%20Multivariate%20book.pdf). Proposition 8.1 gives the Schur complement of a partitioned Wishart matrix. Rotate a fixed unit target to the first axis. Removing the other m − 1 columns leaves a chi-square variable with n − m + 1 degrees of freedom whose reciprocal is squared amplification.
- [Mikhail Belkin, Daniel Hsu and Ji Xu (2019 preprint), Two models of double descent for weak features](https://arxiv.org/abs/1903.07571). Theorem 1 gives the Gaussian regression risk singularity near interpolation. The example of independent orthogonal blocks adds the separate variance contributions.
- [Tamás Király (2003), Edge-connectivity of undirected and directed hypergraphs](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf). Equation (2.10) defines upper Dilworth truncation by a maximum over partitions. Proposition 2.14 credits Lovász for its supermodularity properties. This accounts for the combinatorial operation once the cut demands are known.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery: Extending Gnomon Signal Theory to Data Modeling & Unknown Pattern Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md). Section 3.2, results 14–16, states the independent Gaussian family model, the worst-deletion moment threshold on positive private cuts and the essential-catalog budget. These are project results, with the partition step inherited from truncation theory.
- [LocalSymmetry / Gnomon (2026), Neural Signal Discovery Theory: Why Neural Networks Work and How to Generalize Them to All Data Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md). Section 2.3, A.2–A.3, gives the saturated set and the target-specific surplus exponent for independent Gaussian rows. A.4 treats deletions separately. The proof here allows constants that depend on the fixed target and the Gaussian laws of the rows.
- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). STABLE-CUT-04, part C, stores five paired seed runs on the even30 families. The [lab script](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L834-L1016) specifies the allocations and the two targets. The table uses `kappa_m123`. The paired comparison uses `R_priv_38_over_35`. Section 3.3 of the data modeling treatise reports the primary and secondary predictions.

---

<a id="practice-ii"></a>

## Part II Practice Problems & Worked Solutions
### *Interactions, fault correction and the cost of a reliable estimate*

These exercises use the methods and sources in [Chapter 4](#section-sources-and-contributions-for-chapter-4), [Chapter 5](#section-sources-and-contributions-for-chapter-5) and [Chapter 6](#section-sources-and-contributions-for-chapter-6). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-2-1"></a>

#### Problem 2.1 (★ Computation) · The cost of a missing column and a missing interaction

**(a)** Choose a record uniformly from $\{(0,0),(1,0),(0,1)\}$. Each of two sensors reports one column. Compute the remaining uncertainty when you lose the first sensor, the second sensor or both. Use the largest-fiber count $c_{\mathrm{disc}}$ and then the Shannon average $c_H$. For which measure does supermodularity hold here?

**(b)** Two independent fair switches now take values $-1$ and $+1$. A light comes on only when both switches are up. Let $f$ be 1 when the light is on and 0 otherwise. Find the four Walsh coefficients of $f$. Verify Parseval's identity $\sum_S\widehat f(S)^2=\mathbb E[f^2]$. What fraction of the variance does the best additive fit $a_0+a_1X_1+a_2X_2$ miss?

<details>
<summary><strong>Worked solution to Problem 2.1</strong></summary>

**(a)** With both columns visible, either measure gives zero. Hide the first column. A final 0 leaves two equally likely records. A final 1 leaves one. The largest fiber has size 2, and it occurs with probability $2/3$.

| Sensors lost | Largest fiber | $c_{\mathrm{disc}}$ in bits | $c_H$ in bits |
|---|---:|---:|---:|
| First | 2 | 1 | $2/3$ |
| Second | 2 | 1 | $2/3$ |
| Both | 3 | $\log_2 3$ | $\log_2 3$ |

The sum of the two individual costs is 2 for the worst case and $4/3$ for the average. Since $4/3<\log_2 3<2$, only the Shannon average satisfies the inequality here.

**(b)** At the only setting with $f=1$, all four Walsh products equal 1. Thus every coefficient $\mathbb E[f\chi_S]$ equals $1/4$, giving
$$f=\frac14(1+X_1+X_2+X_1X_2).$$
The squared coefficients sum to $4/16=1/4=\mathbb E[f^2]$. Omitting the constant leaves variance $3/16$. By orthogonality the best additive fit keeps the first three terms and loses the product. Its mean squared error is $1/16$, or one third of the variance.

</details>


<a id="problem-2-2"></a>

#### Problem 2.2 (★★ Proof) · Locate an error, then find the correction limit

**(a)** In the binary Hamming code $[7,4,3]_2$, the check matrix has the labels 1 through 7 as columns, least significant bit first,
$$P_{\mathrm{check}}=\begin{pmatrix}1&0&1&0&1&0&1\\0&1&1&0&0&1&1\\0&0&0&1&1&1&1\end{pmatrix}.$$
Assume at most one bit changed. The received word is $y=(1,1,0,1,0,1,1)^\top$. Compute the syndrome $P_{\mathrm{check}}y$ modulo two, identify the changed bit and recover the original codeword.

**(b)** A different bank has target distance $d_T=4$. Explain why it can correct one error together with one known erasure. Without erasures, can three changes turn a valid word into a valid word for a different target? Can the bank always correct two errors? Explain how your two answers fit together.

**(c)** Over $\mathbb F_2$, take $f(X)=X^4+X^3+X^2+X$. Find $f'$ and $f''$, then the Hasse derivatives $D^{[1]}f$ through $D^{[4]}f$. Which term contributes to the fourth but to none of the first three?

<details>
<summary><strong>Worked solution to Problem 2.2</strong></summary>

**(a)** Add columns 1, 2, 4, 6 and 7 of $P_{\mathrm{check}}$. The row sums are $2,3,3$, so the syndrome is $(0,1,1)^\top$. This is column $0\cdot1+1\cdot2+1\cdot4=6$. Flip bit 6 to obtain $\widehat c=(1,1,0,1,0,0,1)^\top$. Its syndrome vanishes because the flip adds the original syndrome a second time.

**(b)** One erasure leaves distance at least 3, enough to correct one error by Theorem 5.1 (`CODE.U1`). Three changes without erasures fall short of the distance 4 to any conflicting valid word.

Now choose two words at distance 4 with different targets. On the four differing positions, take two readings from the first word and two from the second. The resulting word is two changes away from each. It must be invalid because any assigned target would conflict with at least one of the originals at distance 2. We can detect this fault but cannot correct it. Changes between valid words for the *same* target can still go undetected.

**(c)** Ordinary differentiation gives $f'=X^2+1$ and $f''=0$. Collect the positive powers of $T$ in $f(X+T)-f(X)$, reducing the coefficients modulo two,
$$f(X+T)-f(X)=(X^2+1)T+(X+1)T^2+T^3+T^4.$$
The four Hasse derivatives are $X^2+1$, $X+1$, $1$ and $1$ in that order. The term $X^4$ contributes only to the last of these. Its three intermediate binomial coefficients are $4,6,4$, all even.

</details>


<a id="problem-2-3"></a>

#### Problem 2.3 (★★★ Diagnosis) · A repair that adds an error and four tests with no common pass

**(a)** Use the code in Problem 2.2(a). Starting from the all-zero codeword, flip bits 1 and 2. Apply the decoder that assumes at most one error. How many positions are wrong after the repair? Why does a second check fail to detect the mistake?

**(b)** Four sensors each pass three out of four records. Give explicit agreement sets $S_1,\ldots,S_4$ for which no record passes all four sensors. For ten sensors, how high must each pass rate be to guarantee that at least half the records pass all ten, using only `CODE.U2-A`? Give a bound that works for any number of records.

<details>
<summary><strong>Worked solution to Problem 2.3</strong></summary>

**(a)** The syndrome is the sum of the first two columns, $(1,0,0)^\top+(0,1,0)^\top=(1,1,0)^\top$, which is column 3. The decoder flips bit 3 and returns `1110000`. Three bits are now wrong. The first three check columns sum to zero, so the returned word is valid.

There is no unused syndrome to flag this case. Zero means no change under the model, and each of the other seven possible syndromes points to a single position. The received word could equally well have come from `1110000` with just bit 3 flipped.

**(b)** Make sensor $i$ fail only record $i$,
$$S_1=\{2,3,4\},\quad S_2=\{1,3,4\},\quad S_3=\{1,2,4\},\quad S_4=\{1,2,3\}.$$
Every record is missing from one set. The joint pass count is $0=4-4(4-3)$, attaining the lower bound.

With ten sensors passing at least a fraction $p$ each, a fraction at least $1-10(1-p)$ passes all ten. Requiring $1-10(1-p)\ge1/2$ gives $p\ge0.95$. At 95% each, ten disjoint sets of failures of size 5 in a file of 100 leave exactly 50 records. With enough records, any smaller guaranteed rate permits disjoint failures covering more than half the file.

</details>


<a id="problem-2-4"></a>

#### Problem 2.4 (★★★★ Design) · A sensor perpendicular to the target and a budget for four families

**(a)** Use the two meters from Chapter 6 with $\epsilon=10^{-3}$,
$$A=\begin{pmatrix}1&1\\1&1+\epsilon\end{pmatrix},\qquad y=Ax+\eta,\qquad\|\eta\|_2\le\delta.$$
Find the amplification $\kappa(A,\ell)$ for the unit targets $e_1=(1,0)^\top$ and $\ell_{\mathrm{sum}}=(1,1)^\top/\sqrt2$. Why is the second below 1 when the condition number of $A$ is about 4,002?

Add a row $(0,1)$ measuring only $x_2$. Call the enlarged matrix $A_{\mathrm{new}}$. With the same bound on the length of the entire error vector, by what factor does the worst-case error for $x_1$ decrease? Explain why the extra row helps.

**(b)** Four families of independent Gaussian sensors must survive two arbitrary erasures. Each family has private dimension $c(\{j\})=3$. Under the model of Chapter 6, use the four singleton cuts in `U.5` to obtain lower bounds on the number of rows needed for almost-sure recovery, finite mean amplification and finite mean squared amplification, all for $K_2$. What further check would establish that these bounds are attainable?

<details>
<summary><strong>Worked solution to Problem 2.4</strong></summary>

**(a)** The inverse transpose sends $e_1$ to $(1001,-1000)^\top$. For the second target divide the first reading by $\sqrt2$. By Theorem 6.1 (`U.2-L`), the two amplifications are
$$\kappa(A,e_1)=\sqrt{1001^2+1000^2}\approx1414.92,\qquad \kappa(A,\ell_{\mathrm{sum}})=1/\sqrt2\approx0.7071.$$
The condition number compares the longest and shortest axes of the image of the unit circle. The sum already has its own measurement, so it needs no subtraction of nearly equal readings.

For the new matrix, the minimum-norm weights are $u=A_{\mathrm{new}}(A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1}e_1$. The squared norm is the first diagonal entry of the inverse of
$$A_{\mathrm{new}}^\top A_{\mathrm{new}}=\begin{pmatrix}2&2+\epsilon\\2+\epsilon&3+2\epsilon+\epsilon^2\end{pmatrix}.$$
Its determinant is $2+\epsilon^2$, so
$$\kappa(A_{\mathrm{new}},e_1)=\sqrt{\frac{3+2\epsilon+\epsilon^2}{2+\epsilon^2}}\approx1.225153.$$
Dividing the old amplification by the new gives the reduction factor
$$\sqrt{\frac{2{,}002{,}001(2+\epsilon^2)}{3+2\epsilon+\epsilon^2}}\approx1{,}154.89.$$
One simple estimator already explains most of the gain. Use $y_1-y_3$ to cancel $x_2$ directly. It has amplification $\sqrt2$ even when the first two rows coincide. The optimal estimate uses all three rows.

**(b)** Each singleton requires $3+2+\lfloor p\rfloor$ rows. Adding the four disjoint demands gives

| Requirement | Rows per family, at least | Total, at least |
|---|---:|---:|
| Recovery after erasures ($p=0$) | 5 | 20 |
| Finite first moment ($p=1$) | 6 | 24 |
| Finite second moment ($p=2$) | 7 | 28 |

Check the balanced allocations against every larger cut with positive private dimension. For example, with four mutually orthogonal three-dimensional subspaces spanning $\mathbb R^{12}$, a group of $h$ families has private dimension $3h$. Each balanced allocation supplies $h(3+2+\lfloor p\rfloor)\ge3h+2+\lfloor p\rfloor$, so all three bounds are attained.

</details>


---

# Part III · Why Neural Activations See Different Shapes

Two samples can have the same mean before a neuron processes them and different means afterward. What can the new averages tell us about the original samples? We will return to the same few points as we change the activation, the architecture and the scale of the weights.

---

<a id="chapter-7"></a>

## Chapter 7 · ReLU, Sigmoid, and the Shapes They Can Detect
### *Lines, rays and antipodal pairs*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-7)

One batch contains the numbers 1 and 3. A second contains 2 and 2. Both average to 2. Pass each number through a neuron, then average again. Can the two averages differ?

Try a ReLU with weight $w$ and no bias. Write $s_+=\max(0,s)$. Twice the difference of the new averages is

$$(w)_+-2(2w)_++(3w)_+.$$

For $w>0$ this is $w-4w+3w=0$. For $w\le 0$ the neuron returns zero at all three points. Use a hundred different ReLU weights and the batches still agree, feature by feature. A single tanh neuron at $w=1$ gives

$$\tanh(1)-2\tanh(2)+\tanh(3)\approx-0.1714.$$

All three inputs lie on the same ray. ReLU is linear along that ray. The three tanh values lie on a curve that bends between 1 and 3.

#### What does it mean to see a difference?

Give each input a signed mass. In our example, subtracting the second batch's counts from the first gives $t_1=1$, $t_2=-2$, $t_3=1$. Using frequencies would divide each mass by two and leave the zero tests unchanged.

On a finite set $V\subset\mathbb R^d$, take any real masses $t_v$. They could be the differences $P_A(v)-P_B(v)$ of two population frequencies, or the weights $P_X(v)g(v)$ for a target $g$. A zero-bias probe with activation $\phi$ reads

$$\mathcal O_\phi(t)(w)=\sum_{v\in V}t_v\,\phi(w^\top v).$$

**One nonzero reading proves visibility.** If the reading vanishes for every $w\in\mathbb R^d$, we call the contrast silent and write $t\in K_\phi(V)$, the kernel of this measurement. Linear combinations of silent contrasts remain silent.

Recall the fibers of [Chapter 1](#chapter-1). Two mass vectors give the same readings exactly when their difference belongs to $K_\phi(V)$. The fiber through $t$ is $t+K_\phi(V)$, restricted to the mass vectors we allow. The quotient groups vectors by this test of agreement.

For two populations, silence says that the means of all these features agree. The distributions can still differ. At $w=1$, the two batches give ReLU outputs $(1,3)$ and $(2,2)$. Their variances are 1 and 0 when each batch has equal weights. Squaring the outputs before averaging would separate the batches.

#### What changes when a weight reverses?

Set $c=\phi(0)$. Split the curve into a constant and two parts that vanish at zero,

$$f_+(s)=\frac{\phi(s)+\phi(-s)}{2}-c,\qquad f_-(s)=\frac{\phi(s)-\phi(-s)}{2}.$$

Then $\phi=c+f_++f_-$. The even part $f_+$ stays fixed under reflection. The odd part $f_-$ changes sign.

<a id="figure-fig04_activations"></a>

**[Figure 7.1 · What survives when the input changes sign?](../docs/ch07.html#fig-fig04_activations)**

![What survives when the input changes sign?](figures/fig04_activations.png)

At ±1 the two tanh responses cancel in the average. ReLU and SiLU both have odd part 0.5 at +1, but their even parts differ. All three activations vanish at the origin.

Write $M_0=\sum_v t_v$ and $M_1=\sum_v t_v v$. At $w=0$ the reading is $cM_0$. Subtract it from the readings at $w$ and $-w$. Their average now measures $f_+$ and half their difference measures $f_-$. Thus silence requires each of the three parts to vanish separately. The Lean declaration `silent_parity_decouple` verifies this step.

An antipodal pair consists of a nonzero $v$ and its opposite $-v$. Count each pair once and assign zero mass to a missing point. Define

$$P_v=t_v+t_{-v},\qquad D_v=t_v-t_{-v}.$$

The pair contributes $P_v f_+(w^\top v)+D_v f_-(w^\top v)$ after removing the constant. To read the odd part you must choose which end to call $v$. Reversing that choice reverses both $D_v$ and $f_-(w^\top v)$, leaving their product intact.

#### A second test for the same neurons

Place masses $(1,-2,2,-2,1)$ at $(-2,-1,0,1,2)$. This symmetric ring uses two radii and a center. Predict the tanh reading before changing the weight in the figure.

<a id="figure-cancellation"></a>

**[Figure 7.2 · Does a zero at one weight imply zero at every weight?](../docs/ch07.html#fig-cancellation)**

![Does a zero at one weight imply zero at every weight?](figures/cancellation.png)

The ring carries masses +1, −2, +2, −2, +1 at −2, −1, 0, 1, 2 on a diameter. The ray carries +1, −2, +1 at 1, 2, 3. At w = 0 all three probes read zero. At w = 1, tanh cancels within each pair. ReLU cancels across radii, giving −2 + 2. The two SiLU subtotals give −0.924234 + 1.523188 ≈ 0.598954. On the ray, ReLU gives 1 − 4 + 3 = 0. A nonzero reading proves visibility. A sweep of zeros still needs a cancellation argument.

Each antipodal difference is zero. That explains tanh. The logistic sigmoid $\sigma(s)=1/(1+e^{-s})$ satisfies $\sigma(s)+\sigma(-s)=1$, so its reading is $1-2+2(1/2)=0$. ReLU cancels for a different reason. On the positive side the mass at 2 contributes twice as much per unit as the mass at 1. The negative side has the same balance.

For SiLU, $\phi(s)=s\sigma(s)$. The sum of its two values at $\pm s$ is $s\tanh(s/2)$. At $w=1$ the ring gives $2\tanh(1)-2\tanh(1/2)\approx0.598954$. SiLU also sees the opening batches. Its reading on the ray is about $0.06559$ at $w=1$ and is $w^2/2+O(w^4)$ near zero.

#### From pairs to lines

ReLU splits into $|s|/2+s/2$. The linear term contributes $w^\top M_1/2$ across the entire sample. On a line $L$ through zero choose either unit direction $u_L$. For $v\in L$, $|w^\top v|=\|v\|\,|w^\top u_L|$. All the radii on that line therefore enter through a single number,

$$R_L=\sum_{v\in L}\|v\|t_v,\qquad \mathcal O_{\rm ReLU}(t)(w)=\frac12\left(w^\top M_1+\sum_L R_L|w^\top u_L|\right).$$

On one line let $A$ and $B$ be the sums of radius times mass on the two opposite rays. Then $R_L=A+B$ and $u_L^\top M_1=A-B$, so we can recover both. With several lines, first moments from different lines can cancel.

<a id="figure-geometry"></a>

**[Figure 7.3 · Which activations can tell the two triangles apart?](../docs/ch07.html#fig-geometry)**

![Around the unit circle place six equally spaced points starting at (1, 0). Alternate +1 and −1. The positive and negative vertices form two equilateral triangles with the same center. Each line balances, yet each ray carries +1 or −1.](figures/geometry.png)

The two triangles have opposite masses on each diameter. The antipodal differences are ±2 and the sums are zero. With zero bias, tanh, sigmoid and two ReLU hidden layers can detect the discrepancy. One ReLU layer, SiLU and GELU miss it.

For the two triangles, try $w=(1,0)$. The three positive vertices project to $1,-1/2,-1/2$ and the negative vertices to their opposites. What do ReLU, tanh and SiLU read?

<details>
<summary><strong>Work out the three readings</strong></summary>

The positive triangle contributes 1 to the ReLU sum. The negative triangle subtracts $1/2+1/2$. In fact $M_1=0$ and every $R_L=0$, so rotating $w$ cannot help.

For tanh the result is $2\tanh(1)-4\tanh(1/2)\approx-0.32528$. For SiLU, every $P_v$ vanishes and the odd part is $s/2$, so the reading is zero for every weight. GELU, defined by $s\Phi(s)$ with $\Phi$ the standard normal distribution function, has the same odd part.

</details>

Now square each ReLU output before adding. On the horizontal axis the two sums become $1^2=1$ and $(1/2)^2+(1/2)^2=1/2$. Can you turn the axis so that even this measurement fails?

<a id="figure-turn_triangles"></a>

**[Figure 7.4 · What changes as the axis turns?](../docs/ch07.html#fig-turn_triangles)**

![Project the two triangles onto the horizontal axis. Their coordinates are (1, −½, −½) and (−1, ½, ½). A ReLU gives both a sum of 1. Squaring its responses gives 1 and ½.](figures/turn_triangles.png)

At 30° the projections of the two triangles coincide, so every activation gives equal sums at that angle. At 0° both tanh and squared ReLU distinguish them.

At $30^\circ$ the three projections of each triangle are $0$ and $\pm\sqrt{3}/2$, in different orders. Once the lists agree, no function of a single projection can distinguish them by averaging. The angle that gives a nonzero reading matters just as much as the choice of activation.

The ring and the triangles reverse the roles of tanh and SiLU. Suppose one pair has a nonzero $P_v$. Could all the other pairs cancel its contribution to SiLU at every weight? Chapter 8 answers this for any finite collection of points.

<a id="section-sources-and-contributions-for-chapter-7"></a>

#### Sources and contributions for Chapter 7

**What we contribute.** We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

##### Earlier and related work

- [Héctor J. Sussmann (1992), Uniqueness of the weights for minimal feedforward nets with a given input-output map](https://doi.org/10.1016/S0893-6080%2805%2980037-1). The main theorem identifies irreducible single-hidden-layer tanh networks up to sign changes and permutations. Reading the signed input points as neuron weights gives the antecedent for tanh contrasts. The logistic case follows by centering and rescaling.
- [Yedi Zhang, Andrew Saxe and Peter E. Latham (2025), When Are Bias-Free ReLU Networks Effectively Linear Networks?](https://arxiv.org/abs/2406.12615). Theorem 1 and Corollary 2 give the linear-plus-even restriction for a bias-free ReLU network with one hidden layer. Applied to a signed contrast, the odd part measures its first moment.
- [Jamie Simon (2025), A complete characterization of the expressivity of shallow, bias-free ReLU networks](https://jamiesimon.io/blog/the-expressivity-of-shallow-relu-nets/). This expository note gives the converse in uniform approximation on the sphere. It explains why an even angular signal can survive while radial information is lost.
- [Dan Hendrycks and Kevin Gimpel (2016), Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415). Section 2 gives the Gaussian CDF and sigmoid gates defining GELU and SiLU. Their parity decompositions here follow by reflection.
- [Elfwing, Uchibe & Doya (2017 preprint), Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning](https://arxiv.org/abs/1702.03118). Defines the sigmoid-weighted linear unit. The signed-mass examples here use that activation.

---

<a id="chapter-8"></a>

## Chapter 8 · A General Theory of What an Activation Can See
### *How an activation groups directions, radii and opposite points*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-8)

Place four points on the unit circle, one at each compass point. Give the east and west points mass $+1$ each and the north and south points mass $-1$ each. The total at radius 1 is zero. Is that enough to make the contrast invisible?

<a id="figure-same_radius"></a>

**[Figure 8.1 · Can we add all the masses on the same circle?](../docs/ch08.html#fig-same_radius)**

![Place +1 at both ends of the horizontal diameter of a unit circle and −1 at both ends of the vertical diameter. The two antipodal sums are +2 and −2.](figures/same_radius.png)

Point a ReLU probe to the right. Only the rightmost point contributes, giving +1. Point it up and the answer is −1. Pooling the whole circle would erase both readings. This is why the profile keeps a line index as well as a radius.

The ReLU reading is $|w_1|-|w_2|$. A diagonal weight gives zero, but a horizontal one need not. Even when the radii agree, the directions can matter.

#### Which points belong together?

Draw a line through a point and the origin. Choosing one side of zero picks out a ray. Fixing a distance on the line picks out an antipodal pair. Each choice gives a different way to group signed masses.

<a id="figure-geometry_key"></a>

**[Figure 8.2 · Which points does the probe group together?](../docs/ch08.html#fig-geometry_key)**

![One bias-free ReLU layer keeps a distance-weighted total per line and the global first moment. Two such layers can separate the two rays. At each radius tanh and sigmoid keep the difference of opposite masses, while SiLU and GELU keep their sum. Sigmoid also keeps total mass. SiLU and GELU also keep the first moment.](figures/geometry_key.png)

The two ReLU drawings group different distances. The other two keep each radius separate. On a second diameter, repeat the same construction.

Try the [five patterns](#which-contrasts-does-each-activation-see) or go straight to the [geometric table](#how-can-we-design-a-contrast-that-a-probe-will-miss). To derive the grouping from the curve, we will first compare lines, then compare radii on one line. These two steps form the geometric part of the General Activation Structure Theorem (`ACT.MASTER`).

#### Can contributions from different lines cancel?

Group the nonzero points of a finite set $V\subset\mathbb R^d$ by their $q$ distinct lines through the origin. Pick a unit direction $u_\ell$ on each line. At each represented radius $r>0$ use the sum and difference

$$p_{\ell r}=t_{r u_\ell}+t_{-r u_\ell},\qquad d_{\ell r}=t_{r u_\ell}-t_{-r u_\ell}.$$

Take missing masses as zero. Let $f_+$ and $f_-$ be the centered even and odd parts from Chapter 7. The contributions on one line are functions of the single coordinate $s=w^\top u_\ell$,

$$h_{\ell,+}(s)=\sum_r p_{\ell r} f_+(rs),\qquad h_{\ell,-}(s)=\sum_r d_{\ell r} f_-(rs).$$

Each term $h_{\ell,\pm}(w^\top u_\ell)$ is a ridge function of the weight. A step perpendicular to $u_\ell$ leaves that whole term unchanged. With two lines, step perpendicular to the first. The second coordinate can change by any amount. If the two functions always sum to zero, the second function must be constant. It vanishes at zero, so it vanishes everywhere. The same holds for the first.

With three lines the answer changes. For instance, put unit masses at $(1,0),(0,1),(-1,-1)$. Under the identity activation, the three projections $w_1,w_2,-w_1-w_2$ cancel for every $w$ even though each is nonzero for some $w$. The next theorem bounds the degree of any such cancellation.

<a id="theorem-8-1"></a>

> **Theorem 8.1 (Exact activation quotient, `ACT.1`).** For continuous $\phi$ and all weights $w\in\mathbb R^d$, a contrast is silent precisely when these three tests hold.
> 1. The constant contribution $\phi(0)M_0$ is zero.
> 2. Each $h_{\ell,\sigma}$, for $\sigma=+$ or $-$, is a polynomial on $\mathbb R$ of degree at most $q-2$. For one line it must vanish identically.
> 3. For each parity and each degree $j\ge 1$, let $a_{\ell,\sigma,j}$ be the coefficient of $s^j$ in that polynomial. Then $\sum_\ell a_{\ell,\sigma,j} u_\ell^{\otimes j}=0$.

The last test means that $\sum_\ell a_{\ell,\sigma,j}(w^\top u_\ell)^j$ vanishes as a polynomial in $w$. For $j=1$ it tests a weighted sum of vectors. For $j=2$ it tests a weighted sum of matrices $u_\ell u_\ell^\top$. The profiles have no constant term. If all points lie at zero, only the first test remains.

<details>
<summary><strong>Why the degree bound is q minus two</strong></summary>

By Chapter 7 we may treat the two parities separately. For either one write $H(w)=\sum_\ell h_\ell(w^\top u_\ell)=0$. With one line this says $h_1=0$. Otherwise, isolate line $i$. For each $j\ne i$ pick $a_j$ perpendicular to $u_j$ with $u_i^\top a_j=1$. This is possible because the two directions are nonparallel. Take the projection of $u_i$ onto $u_j^\perp$ and rescale it.

Apply one difference $H(w+s_j a_j)-H(w)$ for each $j\ne i$, taking successive differences of the previous result. Each difference removes one unwanted line. On line $i$ it changes the argument by $s_j$. We obtain

$$\Delta_{s_1}\cdots\Delta_{s_{q-1}}h_i(x)=0,\qquad \Delta_s h(x)=h(x+s)-h(x),$$

where we have renumbered the $q-1$ arbitrary steps. Set all steps equal to $1/n$ for a positive integer $n$. On the grid $n^{-1}\mathbb Z$ the values must agree with a polynomial of degree at most $q-2$. Indeed, interpolate through the first $q-1$ grid points starting at zero. The vanishing difference determines each subsequent and preceding value, and the interpolating polynomial obeys the same recurrence.

Every such grid contains $0,1,\ldots,q-2$, so all these polynomials agree at $q-1$ distinct points. They are one polynomial. The grids cover the rationals, and continuity extends the equality to the real line. This proves the bound (`ACT.1a`). Now substitute the polynomials into $H$. Collecting each degree gives the last test. Conversely, those tests cancel every term in the original reading.

</details>

#### Can two radii cancel?

Changing the radius from 1 to $r$ replaces $f(s)$ by its dilation $f(rs)$. For the even part of ReLU, doubling the radius doubles every value of the curve. For tanh, doubling the radius steepens the curve near zero but leaves the limiting height unchanged.

Call a function **dilation-independent modulo polynomials** (DIP) if, for any distinct positive radii, the implication

$$\sum_{i=1}^m a_i f(r_i s)=P(s)\quad\Longrightarrow\quad a_1=\cdots=a_m=0$$

holds whenever $P$ is a polynomial and the equality holds throughout the domain. Theorem 8.1 explains the polynomial qualification. A line can contribute to a cancellation with other lines only through a polynomial. Thus a DIP even part forces every $p_{\ell r}=0$, and a DIP odd part forces every $d_{\ell r}=0$.

We can often test this on $s\ge 0$ alone. Say $f$ has a complete integer-power expansion at $0^+$ if for every integer $N\ge 0$,

$$f(s)=\sum_{n=0}^N c_n s^n+o(s^N)\qquad(s\downarrow 0).$$

Smoothness up to zero from the right suffices. The series need never converge to $f$. For instance, $e^{-1/s^2}$ extended by zero at the origin has every $c_n=0$.

<a id="theorem-8-2"></a>

> **Theorem 8.2 (One-sided dilation rigidity, `ACT.1g+`, `ACT.1g++`, `ACT.ORDINARY`).** Let $f$ be continuous on $[0,\infty)$ and have a complete integer-power expansion at $0^+$. Either one polynomial agrees with $f$ on the entire half-line, or $f$ is DIP there.

The odd part of tanh is tanh itself. It is smooth, bounded and nonconstant, so it cannot be a polynomial on the half-line. As a result, all antipodal differences must vanish in a silent contrast. The same argument works for the centered sigmoid. For SiLU, the even part is $s\tanh(s/2)/2$. It approaches $s/2$ with an error tending to zero as $s\to\infty$. A polynomial doing this would have to equal $s/2$ everywhere. It differs already at 1, so all antipodal sums must vanish.

<details>
<summary><strong>Proof of Theorem 8.2, including functions flat at zero</strong></summary>

Suppose $\sum_i a_i f(r_i s)=P(s)$ with $0<r_1<\cdots<r_m$ and $a_m\ne0$. Write $A_n=\sum_i a_i r_i^n$. Since $A_n/r_m^n\to a_m$, the numbers $A_n$ are eventually nonzero. Matching the coefficient of $s^n$ gives $c_n A_n=0$ above the degree of $P$. Thus only finitely many $c_n$ can be nonzero.

Let $J$ be the polynomial formed from these coefficients. The remainder $h=f-J$ satisfies $h(s)=o(s^N)$ for every $N$. Then $\sum_i a_i h(r_i s)$ is a polynomial with every coefficient zero. Isolating its last term and writing $x=r_m s$ gives

$$h(x)=\sum_{i<m} b_i h(\rho_i x),\qquad b_i=-a_i/a_m,\qquad \rho_i=r_i/r_m<1.$$

Choose $N$ large enough that $\gamma=\sum_{i<m}|b_i|\rho_i^N<1$. For any $R>0$, continuity and flatness give a finite bound $C_R=\sup_{0<x\le R}|h(x)|/x^N$. Divide the recurrence by $x^N$ and take absolute values. The right side is bounded by $\gamma C_R$. Taking a supremum gives $C_R\le\gamma C_R$, hence $C_R=0$. Every $R$ works, so $f=J$ on the whole half-line.

The Lean file checks the largest-radius limit argument, the choice of contraction degree and the final contraction in `largest_dilation_eventually_nonzero`, `exists_contraction_degree` and `flat_dilation_contraction_zero`. The argument matching the asymptotic coefficients is given here.

</details>

#### What if the half-line curve is a polynomial?

Take the power $s^j$ on $s\ge 0$. Extending it with the same parity as $j$ gives an ordinary polynomial on $\mathbb R$. Its coefficient tests the global polynomial moment $M_j=\sum_v t_v v^{\otimes j}$. Extending it with the opposite parity gives a change of formula at zero. For example, extending $s$ evenly gives $|s|$, and extending $s^2$ oddly gives $s|s|$.

Those changes of formula have to cancel on each line by Theorem 8.1. For the power $j$ extended with opposite parity the required sum on line $L_\ell$ is

$$R_{L_\ell}^{(j)}=\begin{cases}\sum_r r^j p_{\ell r},&j\ \text{odd},\\ \sum_r r^j d_{\ell r},&j\ \text{even}.\end{cases}$$

Thus $R_L^{(1)}=R_L$ from Chapter 7. Squared ReLU tests a global second moment and a separate *signed* second moment on each line. [Problem 3.1](#problem-3-1) works this out.

<details>
<summary><strong>How many radius measurements do the powers provide?</strong></summary>

Consider one parity on one line with $m$ distinct positive radii. The $k$ distinct powers with opposite parity and nonzero coefficients give a matrix with row $a$, column $i$ and entry $r_i^{j_a}$. Its rank is $\min(m,k)$ on the $m$ pair statistics. Pick a square submatrix of that size. A dependence among its rows would give a nonzero polynomial with at most that many monomials and at least that many distinct positive roots.

A polynomial with $n$ nonzero monomials has at most $n-1$ distinct positive roots. Divide out the lowest power. The remaining polynomial has a nonzero constant, so differentiating leaves $n-1$ monomials. Rolle's theorem puts a derivative root between each consecutive pair of roots. Induction from a single monomial gives the bound.

</details>

#### Which contrasts does each activation see?

<a id="figure-activation_atlas"></a>

**[Figure 8.3 · Which probes can see each pattern?](../docs/ch08.html#fig-activation_atlas)**

![A check means at least one probe gives a nonzero weighted sum. A zero means all weights cancel. Use the ring and ray of Figure 7.2, the axes of Figure 8.1, the triangles of Figure 7.3 and a single unit mass at zero. Only the last row allows a bias.](figures/activation_atlas.png)

Compare the first two ReLU rows. A second layer can separate the triangles. It still misses the balanced ray. A bias moves the hinge into the ray and reveals the difference.

<details>
<summary>Read the table as text</summary>

A check means at least one probe gives a nonzero weighted sum. A zero means all weights cancel. Use the ring and ray of Figure 7.2, the axes of Figure 8.1, the triangles of Figure 7.3 and a single unit mass at zero. Only the last row allows a bias.

| Probe | Ring | Ray | Axes | Triangles | Origin |
|---|---:|---:|---:|---:|---:|
| Identity | 0 | 0 | 0 | 0 | 0 |
| ReLU | 0 | 0 | ✓ | 0 | 0 |
| Two ReLU layers | 0 | 0 | ✓ | ✓ | 0 |
| Squared ReLU | ✓ | ✓ | ✓ | ✓ | 0 |
| tanh | 0 | ✓ | 0 | ✓ | 0 |
| Sigmoid | 0 | ✓ | 0 | ✓ | ✓ |
| SiLU | ✓ | ✓ | ✓ | 0 | 0 |
| Softplus | ✓ | ✓ | ✓ | 0 | ✓ |
| SwiGLU | ✓ | ✓ | ✓ | ✓ | 0 |
| ELU | ✓ | ✓ | ✓ | ✓ | 0 |
| Exponential | ✓ | ✓ | ✓ | ✓ | ✓ |
| Biased ReLU | ✓ | ✓ | ✓ | ✓ | ✓ |

- **Ring.** On the horizontal axis, positions −2 through 2 carry +1, −2, +2, −2, +1.
- **Ray.** Positions 1, 2, 3 on the positive horizontal axis carry +1, −2, +1.
- **Axes.** On the unit circle, both horizontal ends carry +1 and both vertical ends carry −1.
- **Triangles.** Starting at (1, 0), move counterclockwise in six equal steps. The masses alternate +1 and −1.
- **Origin.** A single mass of +1 sits at zero. Here the total mass is allowed to change.

</details>

<details>
<summary>Check the sums for all five patterns</summary>

Take x and y as horizontal and vertical coordinates. Each number is the sum of the responses multiplied by their signed masses, rounded to six decimal places. In the last row use b = −1.5 for Ring and Ray, −0.75 for Axes and Triangles, and 1 for Origin.

| Probe | One function F | Ring | Ray | Axes | Triangles | Origin |
|---|---|---:|---:|---:|---:|---:|
| Identity | x | 0 | 0 | 0 | 0 | 0 |
| ReLU | max(x, 0) | 0 | 0 | 1 | 0 | 0 |
| Two ReLU layers | max(x − abs(y), 0) | 0 | 0 | 1 | 1 | 0 |
| Squared ReLU | max(x, 0)² | 2 | 2 | 1 | 0.5 | 0 |
| tanh | tanh(x) | 0 | −0.171406 | 0 | −0.32528 | 0 |
| Sigmoid | σ(x) | 0 | −0.077961 | 0 | −0.02772 | 0.5 |
| SiLU | x σ(x) | 0.598954 | 0.065593 | 0.462117 | 0 | 0 |
| Softplus | log(1 + exp(x)) | 0.387104 | 0.107993 | 0.240229 | 0 | 0.693147 |
| SwiGLU | x SiLU(x) | 2 | 2.257849 | 1 | 0.339658 | 0 |
| ELU | ELU(−x), α = 1 | 0.399576 | 0.146996 | 0.367879 | 0.154818 | 0 |
| Exponential | exp(x) | 3.352069 | 8.025707 | 1.086161 | 0.266021 | 1 |
| Biased ReLU | max(x + b, 0) | 0.5 | 0.5 | 0.25 | 0.25 | 1 |

</details>

Can a calculator display $0.000000$ for a contrast that the probe sees? Compare ReLU and the exponential on the **Ray** column. Start with weight $a=1$ along the ray, then try $a=0.0001$.

<details>
<summary><strong>Check the two readings before rounding</strong></summary>

The three positions are $1,2,3$ and the masses are $+1,-2,+1$. Write $R(s)=\max(s,0)$. For any real $a$,
$$R(a)-2R(2a)+R(3a)=(1-4+3)R(a)=0.$$

For the exponential the same three terms give
$$e^a-2e^{2a}+e^{3a}=e^a(e^a-1)^2.$$
At $a=1$ the reading is about $8.025707$. At $a=0.0001$ it is about $1.0002\times10^{-8}$, which rounds to zero at six decimal places. The factored expression is positive for every $a\ne0$.

Near zero, $e^a-1$ is close to $a$. What happens if you double a small weight? The reading grows by a factor close to four. This is the effect of curvature we will calculate in [Chapter 11](#figure-hinge_sweep).

</details>

You have time to run only four of the five tests. Can you drop a column and still tell apart every pair of rows that the full table distinguishes? Would three tests do?

<details>
<summary><strong>Find two ways to save a test</strong></summary>

Cover the **Ray** column. The only new risk is that two rows might agree in all four remaining columns and disagree on the ray. For every row except tanh and sigmoid, the **Ring** answer already gives the **Ray** answer. You can recognize the two exceptions by their zero on **Axes** and check on **Triangles**. Both see the ray. The same argument works in reverse, so you can drop **Ring** instead.

The other columns each have a job only they can do. Cover **Axes** and identity looks like ReLU. Cover **Triangles** and the two ReLU depths look alike. Cover **Origin** and tanh looks like sigmoid.

Count the distinct rows. Squared ReLU, SwiGLU and ELU share one row, and exponential and biased ReLU share another. That leaves nine different answer patterns. By the counting argument in [Chapter 4](#chapter-4), three yes-or-no tests can distinguish at most $2^3=8$ possibilities, even if you choose the next test after seeing the earlier answers.

A new pattern might separate probes that agree here. [Chapter 9](#section-can-the-swiglu-and-elu-rows-disagree) constructs two such patterns for the three-way tie.

</details>

#### How can we design a contrast that a probe will miss?

Take the squared ReLU. Put four units of mass at $u$ and subtract one at $2u$. For any weight $w$, write $s=w^\top u$. The reading is
$$4\max(s,0)^2-\max(2s,0)^2=0.$$
Figure 8.3 has no column for this contrast. How would you test it against another family?

<a id="figure-activation_reference"></a>

**[Figure 8.4 · What can we recover from all the weights?](../docs/ch08.html#fig-activation_reference)**

![For an arbitrary finite set, two assignments of mass give identical readings exactly when the quantities in the middle column agree. Use all weights and a bias only in the last row.](figures/activation_reference.png)

One ReLU layer gives a weighted sum on each line and a first moment. A second layer separates the two rays of each line. Neither can tell two units of mass at 1 from one unit at 2.

<details>
<summary>Read the table as text</summary>

For an arbitrary finite set, two assignments of mass give identical readings exactly when the quantities in the middle column agree. Use all weights and a bias only in the last row.

| Probe | What the probe keeps | One change it misses |
|---|---|---|
| Identity | First moment M₁ | Axes. Both pairs have center zero. |
| ReLU or leaky ReLU | First moment M₁ and a distance-weighted sum on each line | Triangles. Every line balances and both centers agree. |
| Two ReLU layers | A distance-weighted sum on each ray | Ray. Masses +1, −2, +1 at 1, 2, 3. |
| Squared ReLU | Second moment M₂ and a signed second moment on each line | Masses +4, −1 at 1, 2. |
| tanh or sine | The difference at each opposite pair | Add equal masses at −1 and +1. |
| Sigmoid or hard sigmoid | Pair differences and the total mass M₀ | Ring. Masses +1, −2, +2, −2, +1 from −2 to 2. |
| SiLU, GELU or HardSwish | Pair sums and first moment M₁ | The two triangles have the same center. |
| Softplus | Pair sums, M₁ and the mass at zero | Masses +1, −2, +2, −1 at −2, −1, 1, 2. |
| SwiGLU or GEGLU | Pair differences and the second moment M₂ | Masses +1, −4, +6, −4, +1 at −2, −1, 0, 1, 2. |
| ELU or SELU | Every mass away from zero | Origin. Change only the mass at zero. |
| Exponential | Every mass | No nonzero contrast. |
| ReLU with variable bias | Every mass | No nonzero contrast. |

</details>

For instance, the same two points give a single ReLU the reading $4\max(s,0)-\max(2s,0)=2\max(s,0)$. A weight pointing along the ray detects the change. Squaring uncovers the triangles of Chapter 7 and loses a distinction that the original ReLU could see.

To test a probe, subtract the two lists of masses. If every quantity the probe keeps vanishes on the difference, the two lists give identical readings. Conversely, if the readings agree, Theorem 8.1 and the one-line tests force every listed quantity to agree. The two-layer, gated and variable-bias cases use the constructions in [Chapter 9](#chapter-9).

#### How many independent readings are there?

Take the seven points $V_7=\{-3,-2,-1,0,1,2,3\}$. Each weight gives a vector of seven responses. The **rank** is the dimension of the span of these vectors. On any fixed set it equals the number of independent linear measurements kept by that family in Figure 8.4. Other point sets can give different ranks.

For example, the three pair sums $P_1,P_2,P_3$ and the three differences $D_1,D_2,D_3$ determine the six masses away from zero. Add $t_0$ to get seven independent coordinates. In these coordinates $M_1=D_1+2D_2+3D_3$ and $M_2=P_1+4P_2+9P_3$. This lets us count the readings without choosing any weights.

<details>
<summary><strong>Check the ranks from the even and odd parts</strong></summary>

In the last column, $P$ and $D$ denote all pair sums and differences at nonzero radii. $R^{(j)}$ includes every line. A contrast is silent if and only if all the listed quantities vanish.

**One layer with zero bias.** Read the centered even and odd parts on $s\ge0$. For leaky ReLU let $\alpha$ be the slope on negative inputs, $0\le\alpha<1$. Write $a=(1-\alpha)/2$ and $b=(1+\alpha)/2$. For ordinary ReLU, both coefficients equal $1/2$. The power $k$ is a positive integer.

| Probe | Rank | Even | Odd | Zero tests |
|---|:---:|---|---|---|
| Identity | 1 | $0$ | $s$ | $M_1$ |
| ReLU or leaky ReLU | 2 | $as$ | $bs$ | $R^{(1)}$, $M_1$ |
| $\mathrm{ReLU}^k$ | 2 | $s^k/2$ | $s^k/2$ | $R^{(k)}$, $M_k$ |
| tanh or sine | 3 | $0$ | DIP | $D$ |
| Sigmoid or hard sigmoid | 4 | $0$ | DIP | $D$, $M_0$ |
| SiLU, GELU or HardSwish | 4 | DIP | $s/2$ | $P$, $M_1$ |
| Softplus | 5 | DIP | $s/2$ | $P$, $M_1$, $t_0$ |
| ELU or SELU | 6 | DIP | DIP | $t_v$ for $v\ne0$ |
| Exponential | 7 | DIP | DIP | Every $t_v$ |

The hard sigmoid clips $1/2+s/6$ to $[0,1]$, and HardSwish multiplies this output by $s$. Their changes of formula at 3 show why Theorem 8.2 asks about the *whole* half-line.

For ELU and SELU the negative branch is a positive multiple of $e^s-1$ and the positive branch is linear. Both centered profiles contain an exponential. Softplus is $\log(1+e^s)$, so it has a linear odd part and a centered even part $\log\cosh(s/2)$.

**Changing the architecture.** Keep the same seven points. Chapter 9 derives the tests for these families, allowing independent weights on both branches of a gate and unrestricted width for the two-layer network.

| Probe | Rank | Zero tests |
|---|:---:|---|
| SwiGLU or GEGLU | 4 | $D$, $M_2$ |
| Two ReLU hidden layers | 2 | Radius-weighted sum on each ray |
| ReLU with variable bias | 7 | Every $t_v$ |

**Softmax with fixed keys.** With distinct keys and all queries available, dividing every exponential at a given query by the same positive denominator preserves rank. Combine coefficients at repeated keys first. When both keys and values can change, the denominators can differ. That is the question in [Chapter 19](#chapter-19).

For a ReLU power, there is only one input line in $V_7$. Each half contributes a separate weighted sum of the $k$th powers of the radii. These give two independent coordinates. Another way to count them is to take their sum and their difference, which give the $M_k$ and $R^{(k)}$ tests in one order or the other.

For SwiGLU, the three differences and $M_2$ use four independent coordinates. For Softplus, add the mass at zero to the four coordinates used by SiLU. ELU recovers all six masses away from zero. The exponential also recovers the seventh.

</details>

Sigmoid and SiLU have rank four on $V_7$. Find a silent contrast for each that the other detects.

<details>
<summary><strong>Count the readings and compare their kernels</strong></summary>

On $V_7$ the sigmoid measures three differences and the total mass. SiLU measures three pair sums and one first moment. In both cases the fourth number is independent of the first three. The ring in Chapter 7 is silent for the sigmoid and visible to SiLU. Conversely, a unit mass at zero gives SiLU zero and the sigmoid $1/2$.

For a second example with total mass zero, put masses $+2,-2,-1,+1$ at $1,-1,2,-2$ respectively. Every pair sum and the first moment vanish. The differences are 4 and $-2$, so sigmoid can see it. Equal rank can hide different contrasts.

</details>

If all the sums $P_v$ vanish, the total mass reduces to $t_0$. This explains the extra condition for Softplus, whose value at zero is $\log 2$. Lean checks this implication in `origin_vanish_of_antipodal_sum`.

<a id="section-where-can-the-smoothness-test-fail"></a>

#### Where can the smoothness test fail?

The curve $s^2\log s$ extends continuously to zero with value zero, but the logarithm prevents an expansion through order two. The curves $s^2$ and $s^2\log s$ for $s>0$ span a two-dimensional space closed under dilation. For example, changing $s$ to $2s$ gives $4s^2\log s+4(\log 2)s^2$ for the second curve. This is an Euler–Cauchy module.

Even a curve with infinitely many linearly independent stretches can have two particular stretches that are proportional. Take the log-periodic example (`ACT.1d`)

$$f(s)=|s|^{1.3}\exp\bigl(\cos(2\pi\log_2|s|)\bigr)\quad(s\ne0),\qquad f(0)=0.$$

Doubling $s$ adds one full turn to the cosine, so $f(2s)=2^{1.3}f(s)$. Masses $2^{1.3}$ and $-1$ at 1 and 2 cancel for every weight. The modulation repeats on a logarithmic axis. In Problem 3.1 you can see how its infinitely many Fourier modes yield infinitely many independent stretches. For any fixed $K$, replacing 1.3 by a noninteger $p>K$ makes the curve $C^K$ at zero while keeping this kind of collision (`ACT.1l`). Each derivative of order $j\le K$ away from zero is bounded near zero by a constant times $|s|^{p-j}$.

These examples illustrate the four possibilities for a centered parity profile. The dimension counts independent stretches. The last column asks whether a nontrivial combination of stretches can be a polynomial, including the zero polynomial. Denote the log-periodic example above by $L$. Extend the second row by continuity at zero.

| Profile $f(s)$ | Dimension | Polynomial combination |
|---|---:|---|
| $s^2$ | 1 | $f(s)$ itself |
| $s^2\log\lvert s\rvert$ | 2 | $f(2s)-4f(s)=4(\log 2)s^2$ |
| $L(s)$ | Infinite | $f(2s)-2^{1.3}f(s)=0$ |
| $\tanh s$ | Infinite | None, by DIP |

<details>
<summary><strong>Why these four cases exhaust the possibilities</strong></summary>

For a centered continuous parity profile on the real line, consider the span of all $f(r\,\cdot)$ with $r>0$.

1. A polynomial gives global moments for its nonzero powers.
2. A nonpolynomial with finite-dimensional span gives finitely many power and logarithmic moments on each line (`ACT.1c`). On $s>0$ the profile is a finite sum of $s^\lambda P_\lambda(\log s)$ with polynomial $P_\lambda$ and $\operatorname{Re}\lambda>0$. Complex terms occur in conjugate pairs. The substitution $s=e^x$ turns dilation into translation, so the finite-dimensional translation theorem of Anselone and Korevaar gives this form. The binomial expansion of $(\log r+\log s)^k$ yields the moments. Ordinary polynomial terms with matching parity still contribute globally.
3. An infinite-dimensional span may admit a finite dilation relation, as in the example above. A polynomial right side can always be removed by taking dilation differences, as in Chapter 9.
4. In the DIP case every finite set of distinct positive radii is separated in that parity.

A nonzero continuous function with compact support is DIP (`ACT.1h`). A polynomial sum of its dilations would have compact support and hence vanish. Choose the smallest dilation factor with nonzero coefficient. Its support extends farthest from zero. At a nonzero value sufficiently near that outer edge, every other term vanishes, a contradiction.

A nonconstant continuous real-valued periodic function on $\mathbb R$ is also DIP (`ACT.1i`). A bounded polynomial must be constant. Take the smallest positive frequency with a nonzero Fourier coefficient in the original real curve. The smallest dilation factor with a nonzero coefficient produces a frequency below the lowest frequency of every other term. Averaging against that frequency over longer and longer intervals isolates its nonzero coefficient. The constant has zero average against that frequency.

</details>

<details>
<summary><strong>A collision at four radii with no proportional pair</strong></summary>

For $a=2,3$ use the example above with logarithm base $a$, taking exponent $p=1.3$ for $f_2$ and $q=2.1$ for $f_3$. Let $F=f_2+f_3$. The commuting dilations $D_aF(s)=F(as)$ satisfy $(D_2-2^p I)(D_3-3^q I)F=0$, since one factor annihilates each summand. In full,

$$F(6s)-3^q F(2s)-2^p F(3s)+2^p3^q F(s)=0.$$

Could $F(as)=cF(s)$ for some $a>1$? Iterating toward infinity gives $c=a^q$, since the cosine factors in the exponent are bounded and the larger power dominates. Iterating toward zero gives $c=a^p$. These disagree. Taking reciprocals rules out $0<a<1$ as well. Thus checking pairs of radii would miss this collision (`ACT.1e`).

The first experiment in `labs/verify_unified_theory_lab.py` tests the two-radius and four-radius identities at 1,200 positive inputs. For each, it divides the residual norm by the norm of the largest-radius column. Both relative errors are below $5\times10^{-13}$ in double precision.

</details>

The weights matter too. Restrict a sine probe on the integers to weights in $\pi\mathbb Z$ and every reading is zero. The table assumes that the weight can vary freely. In Chapter 9 we vary a second parameter, the bias, and see what changes when a hinge can move.

<a id="section-sources-and-contributions-for-chapter-8"></a>

#### Sources and contributions for Chapter 8

**What we contribute.** We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

##### Earlier and related work

- [Martin D. Buhmann and Allan Pinkus (1999), Identifying Linear Combinations of Ridge Functions](https://doi.org/10.1006/aama.1998.0623). The uniqueness argument for sums of ridge functions gives the polynomial ambiguity behind ACT.1a. Here the directions are input lines and the variable is the neuron weight.
- [Allan Pinkus (2013), Smoothness and uniqueness in ridge function representation](https://doi.org/10.1016/j.indag.2012.10.004). Proposition 3.1 gives the precise degree bound q − 2 for a vanishing sum in q pairwise nonparallel directions. Theorem 8.1 applies it separately to the two parities and writes the remaining polynomial cancellation as tensor equations.
- [P. M. Anselone and J. Korevaar (1964), Translation invariant subspaces of finite dimension](https://doi.org/10.1090/S0002-9939-1964-0169048-7). Their classification by exponential polynomials becomes the finite dilation-span classification in ACT.1c under s = exp(x). One finite relation between translates need not imply finite-dimensional span.
- [Didier Sornette (1998), Discrete scale invariance and complex dimensions](https://arxiv.org/abs/cond-mat/9707012). The review explains log-periodic modulation of power laws under discrete rescaling. ACT.1e and Exercise 3.1 turn that known symmetry into explicit invisible signed contrasts.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). Theorems 2–5 use finite differences and obtain strict positivity without biases under a nonproportionality hypothesis. The same-line radial relations treated here fall outside that hypothesis.
- [Ferrone and Oussa (2012 preprint), Linear Independence of a Finite Set of Dilations by a One-Parameter Matrix Lie Group](https://arxiv.org/abs/1210.6825). Corollary 15 treats continuous $L^p$ functions under the paper’s group hypotheses. Theorem 8.2 uses an expansion at zero and allows growth at infinity. For example, $e^{-1/s^2}$ tends to 1 at infinity and lies outside every finite $L^p$ on the positive half-line.
- [Leyang Zhang (2024), Linear Independence of Generalized Neurons and Related Functions](https://arxiv.org/html/2410.03693v1#S5.SS1). Sections 5.1 and 5.2 give conditions for linear independence. To compare with our table, fix the input points and vary the weight. A nonzero assignment of signed masses that vanishes at every weight gives a linear dependence. Theorem 8.2 asks when dilations on a single half-line can combine to give a polynomial.
- [Leyang Zhang, Yaoyu Zhang and Tao Luo (2023), Geometry and Local Recovery of Global Minima of Two-layer Neural Networks at Overparameterization](https://arxiv.org/abs/2309.00508). The analytic activation assumptions and associated neuron independence argument already exploit infinitely many nonzero Taylor coefficients of both parities. Theorem 8.2 treats a single half-line profile with a full asymptotic expansion and also handles flat remainders.

---

<a id="chapter-9"></a>

## Chapter 9 · What Biases and Gates Change
### *Moving the hinge, multiplying features and adding a layer*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-9)

Return to the two batches $(1,3)$ and $(2,2)$. A ReLU at zero gives the same average for both. Move the hinge to 2. Now $(x-2)_+$ returns $(0,1)$ on the first batch and $(0,0)$ on the second. The averages differ by $1/2$.

Could we have reached the same result by stacking more ReLU layers with no bias? What if we multiplied the original output by $x$? The answers depend on which parts of the input geometry these operations preserve.

#### Why does a variable bias separate points?

Appending one coordinate lets us write the affine input as a dot product,

$$w^\top v+b=(w,b)^\top(v,1).$$

This is **affine lifting** (`ACT.2a`). The points 1 and 2 on the same ray become $(1,1)$ and $(2,1)$ on different lines through zero. In general, $(v_2,1)=\lambda(v_1,1)$ forces $\lambda=1$ and $v_2=v_1$. Even the old origin moves to a nonzero point.

Each lifted line now contains just one data point. A continuous nonpolynomial activation must have at least one nonpolynomial centered parity part on $\mathbb R$. On any line with nonzero mass, a single rescaled copy of that part would have to be a polynomial by Theorem 8.1. This is impossible. Thus on every finite set,

$$\bigcap_{b\in\mathbb R} K_{\phi(\cdot+b)}(V)=\{0\}.$$

This conclusion allows the weights and biases to vary independently. It says that for each nonzero contrast some choice of parameters works.

#### Does a single fixed bias suffice?

Set $\psi_b(s)=\phi(s+b)$ and apply the Chapter 8 tests to that curve. For sine,

$$\sin(s+b)=\sin b\cos s+\cos b\sin s.$$

On $V_7=\{-3,-2,-1,0,1,2,3\}$ the even part supplies a constant and three pair sums when $\sin b\ne0$. The odd part supplies three differences when $\cos b\ne0$.

| Fixed bias | Contributions | Rank |
|---|---|---:|
| $0.3$ | Constant, pair sums and pair differences | 7 |
| $\pi/2$ | Constant and pair sums | 4 |
| $\pi$ | Pair differences | 3 |

For a ReLU with $b>0$, both centered parity parts are linear or constant near zero and change formula at $s=b$ on the positive half-line. Both pass the DIP test. The value at zero is $b$, so this one fixed bias works on every finite set with unrestricted weights. For $b<0$ both parts still change formula, but the origin gives zero. Only its mass is invisible.

<details>
<summary><strong>When a fixed shift works on every finite set</strong></summary>

For a continuous activation the condition (`ACT.2b`) is $\phi(b)\ne0$ together with DIP on $\mathbb R$ for both centered parity profiles of $\psi_b$. Sufficiency follows from Theorem 8.1. Necessity of $\phi(b)\ne0$ follows by testing the origin.

Suppose one profile $f$ fails DIP. There are distinct positive $r_i$ and a nontrivial relation $\sum_i a_i f(r_i s)=P(s)$ with $P$ a polynomial of degree at most $m$, where we can take $m=0$ if $P=0$. Apply $\prod_{j=0}^{m}(D_2-2^j I)$ to both sides, with $D_2 h(s)=h(2s)$. Each factor removes a power of $s$. The resulting left side is a sum of dilations equal to zero. The largest radius with nonzero coefficient contributes a unique largest new dilation, so the relation remains nontrivial.

After combining equal radii, the new coefficients sum to zero because the product contains $D_2-I$. For an even profile, split each coefficient equally between the two ends of its diameter. For an odd profile, put half at one end and its negative at the other. These masses have zero total, the other parity cancels and the selected profile gives zero. Separation therefore fails on the constructed set. A particular prescribed set may still admit separation.

</details>

#### Which differences can a gate reveal?

First try a multiplication on the opening example. Along the positive ray, $x\operatorname{ReLU}(x)=x^2$. The signed reading changes from $1-4+3=0$ to $1-8+9=2$.

For a general gate $g$, the same calculation works by moving the factor onto the mass,

$$\sum_v t_v\,g(v)\phi(w^\top v)=\sum_v (g(v)t_v)\phi(w^\top v).$$

The gating pullback (`ACT.2c`, `silent_gate_iff` in Lean) lets us use the old activation test with new masses. Write $g_u(v)=u^\top v$ and $(g_u\odot t)_v=g_u(v)t_v$. The gate changes sign at the opposite point, so

$$P_v(g_u\odot t)=(u^\top v)D_v(t),\qquad D_v(g_u\odot t)=(u^\top v)P_v(t).$$

Its first moment is $M_1(g_u\odot t)=M_2(t)u$, where $M_2(t)=\sum_v t_v vv^\top$. More generally, a linear gate contracts one index of the next higher moment with $u$.

A bias-free SwiGLU unit multiplies SiLU by this linear gate. GEGLU uses GELU in its place. The ungated families test $P$ and $M_1$. With $u$ and $w$ varying independently, their gated versions therefore test $D$ and $M_2$. For a single fixed $u$ the weaker conditions $(u^\top v)D_v=0$ for every pair and $M_2u=0$ suffice and are necessary.

What if the network keeps both the ungated and gated features? Suppose an antipodal pair passes the two sum tests $P_v(t)=P_v(g\odot t)=0$. When can either mass be nonzero?

<details>
<summary><strong>Solve the two equations for one pair</strong></summary>

The equations are $t_v+t_{-v}=0$ and $g(v)t_v+g(-v)t_{-v}=0$. Substitution gives $(g(v)-g(-v))t_v=0$. If the gate takes different values at the two ends, both masses vanish. If it takes equal values, the second equation adds no restriction on this pair.

On a finite set we can choose $u$ outside the finitely many hyperplanes $u^\top v=0$ for nonzero $v$. The ungated SiLU family together with this one fixed gate applied to the same family then tests every nonzero mass (`ACT.2d`, `antipodal_complement_sum`). The analogous calculation for pair differences is `antipodal_complement_diff`. At the origin SiLU still returns zero.

</details>

<a id="section-can-the-swiglu-and-elu-rows-disagree"></a>

#### Can the SwiGLU and ELU rows disagree?

The squared ReLU, SwiGLU and ELU rows of [Figure 8.3](#figure-activation_atlas) agree on all five patterns. Try constructing a sixth pattern that a SwiGLU misses but an ELU sees.

Use the same five positions as the ring in Chapter 7. Keep opposite masses equal and put $+1$ at both outer points. What inner mass $a$ makes the second moment zero? What center mass $c$ keeps the total at zero?

| Position | $-2$ | $-1$ | $0$ | $1$ | $2$ |
|---|---:|---:|---:|---:|---:|
| Mass | $1$ | $a$ | $c$ | $a$ | $1$ |

<details>
<summary><strong>Fill in the three missing masses</strong></summary>

The second moment is $8+2a$, so $a=-4$. The total is $2+2a+c$, giving $c=6$. Every antipodal difference already vanishes. Thus the weights $(1,-4,6,-4,1)$ are silent for every SwiGLU.

An ELU with parameter 1 and unit weight reads

$$(e^{-2}-1)-4(e^{-1}-1)-4+2=1+e^{-2}-4e^{-1}\approx-0.33618.$$

Squared ReLU also misses this contrast. On each ray the outer mass contributes $4$ times the response at the inner point, exactly canceling the inner mass of $-4$.

Now reverse just the signs on the right and set the center to zero. The masses in order are $(1,-4,0,4,-1)$. Each ray still balances for squared ReLU. The antipodal differences are now $8$ and $-2$, so SwiGLU sees the contrast. In fact $F(x)=x\operatorname{SiLU}(x)$ gives $4\tanh(1/2)-4\tanh(1)\approx-1.19791$. Even the identity responds, with first moment 4.

On these five positions we have proved strict inclusions,

$$K_{\rm ELU}\subsetneq K_{\rm SwiGLU}\subsetneq K_{\rm ReLU^2}.$$

ELU misses only the origin, which both other families miss too. Any contrast silent for SwiGLU has $M_2=0$ and every $D_v=0$, so it passes both tests for squared ReLU. The two examples show that neither inclusion can be reversed.

</details>

#### How much does a second hidden layer buy?

One ReLU layer missed the two triangles in [Figure 7.3](#figure-geometry). A second layer can distinguish them. It can make a narrow sector that contains just the vertex $(1,0)$.

<a id="figure-ray_wall"></a>

**[Figure 9.1 · Can a second ReLU layer pick out just one vertex?](../docs/ch09.html#fig-ray_wall)**

![Use the six vertices of Figure 7.3. From the positive parts of x, −x, y and −y in the first hidden layer, form F(x, y) = ReLU(x − |y|) in the second.](figures/ray_wall.png)

At v = (1, 0) the probe returns 1. At the other five vertices it returns zero. Now put +2 at v and −1 at 2v. Every bias-free ReLU network gives 2F(v) − F(2v) = 0, however many layers we use.

Every linear layer and every ReLU satisfies $F(rx)=rF(x)$ for $r\ge0$. This positive homogeneity survives composition (`ACT.2f`, `pos_homog_comp`). On a ray with unit direction $u$ the total response is therefore

$$\sum_{r>0} t_{ru}F(ru)=F(u)\sum_{r>0} r\,t_{ru}.$$

If each weighted ray sum vanishes, every bias-free ReLU network built from these layers is silent (`pos_homog_ray_blind`). In particular the two opening batches remain indistinguishable by their mean outputs at any depth. The five-layer calculation in `labs/verify_unified_theory_lab.py` checks the doubling identity on two opposite rays.

<details>
<summary><strong>How to isolate any one of finitely many rays</strong></summary>

Choose the desired unit direction $u$ and an orthonormal basis $e_1,\ldots,e_{d-1}$ of its perpendicular space. Consider

$$F(x)=\left(u^\top x-C\sum_{j=1}^{d-1}|e_j^\top x|\right)_+.$$

On $u$ the answer is 1 and on $-u$ it is zero. Every other represented unit direction has a strictly positive sum of absolute projections. Choose $C$ larger than the finitely many ratios of positive $u$-projection to that sum. Then the output is zero on every other represented ray.

The first hidden layer computes positive and negative parts of each projection, using both signs of each weight vector. Their sums give absolute values and their differences give signed projections. The second layer computes the displayed ReLU. Thus two hidden layers of sufficient width can test each ray sum separately, even when different lines' first moments cancel.

</details>

For SiLU or GELU two hidden layers suffice to test every nonzero point (`ACT.2g`). Choose $w$ so that the projections $p_v=w^\top v$ are distinct and nonzero on the nonzero inputs. Again we need only avoid finitely many hyperplanes. The first layer returns

$$\bigl(\phi(p_v),\phi(-p_v)\bigr).$$

The difference of the coordinates equals $p_v$, so these vectors are distinct. Their sum is strictly positive for $p_v\ne0$, so no two are antipodes. Each pair sum in the second layer now contains just one mass. Chapter 8 shows that the second layer can detect every such sum.

These are existence results. A very small positive bias suffices for the ReLU argument with unrestricted weights. If we sample the weights on a grid, we may miss every weight that separates the opening batches. Chapter 10 computes the width of that interval.

<a id="section-sources-and-contributions-for-chapter-9"></a>

#### Sources and contributions for Chapter 9

**What we contribute.** We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers.

##### Earlier and related work

- [Moshe Leshno, Vladimir Ya. Lin, Allan Pinkus and Shimon Schocken (1993), Multilayer feedforward networks with a nonpolynomial activation function can approximate any function](https://doi.org/10.1016/S0893-6080%2805%2980131-5). The main density theorem with variable thresholds implies separation on any finite set for continuous nonpolynomial activations. With only finitely many points, a dense linear subspace of the response vectors already spans the whole space.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). The discussion after Theorem 2 explicitly appends a constant coordinate to make distinct inputs nonproportional. This is the lifting used in ACT.2a. A fixed offset gives a different family of probes.
- [Yann N. Dauphin, Angela Fan, Michael Auli and David Grangier (2017), Language Modeling with Gated Convolutional Networks](https://proceedings.mlr.press/v70/dauphin17a.html). Section 2 introduces the gated linear unit as a product of two branches. The multiplication of the signed masses by a fixed gate is the dual description of that operation.
- [Noam Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). The GLU variants include GEGLU and SwiGLU. The chapter analyzes their bias-free form with independently variable linear projections.
- [Stefan Bamberger, Reinhard Heckel and Felix Krahmer (2023), Approximating Positive Homogeneous Functions with Scale Invariant Neural Networks](https://arxiv.org/abs/2308.02836). Theorem 2.5 covers the approximation of continuous positively homogeneous functions with at least two hidden layers, including bias-free ReLU. On a finite set this gives separation between distinct oriented rays subject to the homogeneity constraint.

---

<a id="chapter-10"></a>

## Chapter 10 · Why a Tiny Direction Can Dominate a Network
### *Probe gain, rare inputs, small biases and RMSNorm*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-10)

Give a ReLU a fixed bias of $0.01$. Try weights $0,\pm0.02,\pm0.04,\ldots$ on the batches $(1,3)$ and $(2,2)$. Every weight in that list gives equal averages. But at $w=-0.005$ the first batch gives outputs $(0.005,0)$ and the second gives $(0,0)$.

Chapter 9 says a separating weight exists. To find it we need to know how wide a range of weights works. To use it on noisy data we also need to know how large the response is relative to variation in the measurements.

<a id="section-how-narrow-is-the-useful-interval"></a>

#### How narrow is the useful interval?

For $b>0$ write $w=-bu$. The signed reading from the three points is

$$A_b t(-bu)=b\bigl[(1-u)_+-2(1-2u)_++(1-3u)_+\bigr].$$

As $u$ increases the three arguments cross zero at $1/3$, $1/2$ and 1. Checking which terms remain gives

| Value of $u$ | Reading divided by $b$ |
|---|---:|
| $u\le1/3$ | $0$ |
| $1/3<u\le1/2$ | $3u-1$ |
| $1/2<u<1$ | $1-u$ |
| $u\ge1$ | $0$ |

The reading is a triangle of height $b/2$ over $-b<w<-b/3$. For a uniform draw from $[-1,1]$ and $0<b\le1$, the chance of hitting it is $b/3$. At $b=0.01$ that is one draw in 300 on average. A grid can miss it indefinitely.

Halve $b$. What happens to the mean square of the raw reading under the same uniform draw?

<details>
<summary><strong>Integrate the two sides of the triangle</strong></summary>

The width halves and the height halves. The square of the height drops by a factor of four, giving an eightfold decrease overall. The two sides contribute

$$I_1=\int_{1/3}^{1/2}(3u-1)^2\,du=\frac{1}{72},$$
$$I_2=\int_{1/2}^{1}(1-u)^2\,du=\frac{1}{24}.$$

Substituting $w=-bu$ contributes one more factor of $b$. The uniform density is $1/2$, so

$$\mathbb E_w |A_b t(w)|^2=\frac{b^3}{2}(I_1+I_2)=\frac{b^3}{36}.$$

The root mean square is $b^{3/2}/6$. This calculation uses the signed counts $(1,-2,1)$. Using the difference of the two averages would halve the reading.

</details>

#### How much of the target does one probe capture?

If we multiply every observation from a probe by 10, its covariance with the target scales by 10 and its variance by 100. Squared correlation stays fixed. We use this **normalized gain** to compare probes measured in different units.

Fix $n$ design points and use $\langle u,v\rangle=n^{-1}\sum_i u_i v_i$. Center the target $g$ and scale it to variance one. Do the same for a nonconstant feature $h_\omega(X)=\phi(w^\top X+b)$, where $\omega=(w,b)$. Call the resulting feature $a_\omega$. Its gain on the target is

$$G_\omega(g)=\langle g,a_\omega\rangle^2.$$

The average gain for probes drawn from a law $\mu$ is $\langle g,C_\phi g\rangle$, where the operator $C_\phi$ averages projections onto their directions,

$$C_\phi g=\mathbb E_{\omega\sim\mu}\big[a_\omega\langle a_\omega,g\rangle\big].$$

For a sample interpretation (`ACT.3a`), suppose $Y_i=\theta g_i+\varepsilon_i$. Given the design, take independent mean-zero errors of variance $\sigma^2>0$. Choose a probe independently of these errors and compute $\langle a_\omega,Y\rangle$. Conditional on the probe, its mean is $\theta\langle a_\omega,g\rangle$ and its variance is $\sigma^2\sum_i a_{\omega,i}^2/n^2=\sigma^2/n$. Thus its squared signal-to-noise ratio is $n\theta^2G_\omega(g)/\sigma^2$. If we select the probe by searching for a large correlation on these same noisy responses, that variance calculation no longer justifies the selection.

<details>
<summary><strong>How a small bias affects the weakest contrast on seven points</strong></summary>

Give $V_7=\{-3,\ldots,3\}$ and $w\in[-1,1]$ their uniform laws. Write $A_bt(w)=\sum_{x\in V_7}t_x(wx+b)_+$, with Euclidean input norm and root mean square output norm. Let $C_b$ be the preceding operator for ReLU at fixed bias $b$, standardizing each feature over $V_7$ and ignoring $w=0$ of measure zero. As $b\downarrow0$ (`ACT.3h–3j`),

$$s_{\min}(A_b)=\Theta(b^{3/2}),\qquad \lambda_{\min}(C_b|_{\mathbf 1^\perp})=\Theta(b).$$

For the upper bounds use the opening contrast, extended by zeros on the other points and rescaled to unit norm in each calculation. Its raw squared reading averages to a constant times $b^3$. The standardized reading also vanishes outside the same interval because the contrast has zero total. Inside, normalized gain is at most 1. The interval has probability $b/3$.

To get lower bounds, restrict the weights to $|w|\le 2b$. Set $s=w/b$. On $[-2,2]$ the seven functions $(1+sx)_+$ are linearly independent. Six have distinct interior corners, so a zero combination must have zero coefficient at each slope change. The seventh is constant. Their Gram matrix is positive definite, with a smallest eigenvalue independent of $b$. A factor $b^2$ from squaring the amplitude and $b$ from the interval length give the raw lower bound.

Standardizing removes the common factor $b$ in the amplitude. Centering projects the feature vectors onto the space of zero-total contrasts, which they still span. The resulting Gram matrix is positive definite there, so the remaining interval factor gives a lower bound of order $b$.

On a symmetric grid of step $\Delta$ containing zero and at least two positive weights, the raw rank is exactly five for $0<b\le\Delta$. For $w>0$ the vector is $wx_+ + b\mathbf1_{x\ge0}$, and two such weights span both terms. Negative weights give $(-x)_+$ and $\mathbf1_{x\le0}$. Zero adds the constant vector. These five vectors are independent on $V_7$, as can be checked first on the positive points, then the negative points, then zero.

</details>

#### Three targets on the same three points

Let $X$ be uniform on $\{-1,0,1\}$. A probe $h$ takes only three values. Its slope and bend are

$$A=\frac{h(1)-h(-1)}{2},\qquad B=\frac{h(1)+h(-1)}2-h(0).$$

On these points $h(X)=h(0)+AX+BX^2$. The centered directions $X$ and $X^2-2/3$ are orthogonal with variances $2/3$ and $2/9$. The third target, $\mathbf1_{X=1}$, equals $(X+X^2)/2$. For any nonconstant probe put $D=3A^2+B^2$. Squared correlations with the three targets are

$$\rho_{\rm odd}^2=\frac{3A^2}{D},\qquad \rho_{\rm even}^2=\frac{B^2}{D},\qquad \rho_{\rm right}^2=\frac{(3A+B)^2}{4D}.$$

ReLU has $A=B=1/2$, so $D=1$. That gives $3/4$ for the slope, $1/4$ for the bend and 1 for the right endpoint. Lean checks the three identities in `three_point_identities` (`ACT.4a`).

| Probe at unit weight | Odd | Even | Right endpoint |
|---|---:|---:|---:|
| ReLU | 0.7500 | 0.2500 | **1.0000** |
| tanh or sigmoid | **1.0000** | 0.0000 | 0.7500 |
| SiLU | 0.9335 | 0.0665 | 0.9325 |
| GELU | 0.8655 | 0.1345 | 0.9782 |
| SwiGLU, $X\operatorname{SiLU}(X)$ | 0.3905 | 0.6095 | 0.8677 |
| Square, $X^2$ | 0.0000 | **1.0000** | 0.2500 |

The odd and even scores add to one because they partition the variance of the centered probe. The last column asks about a different direction in that same plane.

#### What can one percent of the inputs change?

Give $X$ a random sign independent of its magnitude. Use both signs equally often, and set $|X|=1$ with probability $1-\eta$ and $|X|=R$ with probability $\eta=0.01$. At $R=100$ the rare group contributes 100 to the second moment while the rest contributes $0.99$.

For the target $\operatorname{sign}(X)$, put $m_j=\mathbb E|X|^j$. ReLU has mean $m_1/2$, second moment $m_2/2$ and covariance $m_1/2$ with the sign. Therefore

$$\rho_{\rm ReLU}^2=\frac{m_1^2}{2m_2-m_1^2}\longrightarrow\frac{\eta}{2-\eta}\quad(R\to\infty).$$

The odd probe $\tanh(aX)$ has squared correlation $(\mathbb E\tanh(a|X|))^2/\mathbb E[\tanh^2(a|X|)]$. As $a$ and $R$ both tend to infinity this approaches 1. The ratio of squared correlations approaches $(2-\eta)/\eta=199$ (`ACT.4`).

At slope one and $R=100$ the ratio is about 50. Change the target to centered magnitude and the same tanh probe has correlation zero by symmetry. ReLU still responds. [Problem 3.3](#problem-3-3) computes both comparisons.

#### Why does a small key turn so far?

A different normalization occurs inside networks such as Qwen3. For a key $k$ in dimension $d$, write RMSNorm before its learned gains as

$$N(k)=\frac{k}{r(k)},\qquad r(k)=\sqrt{\|k\|_2^2/d+\epsilon}.$$

For $r(k)>0$, a small step $h$ changes the denominator to first order by $Dr(k)h=k^\top h/(d\,r(k))$. The quotient rule gives the Jacobian

$$DN(k)=\frac{I}{r(k)}-\frac{kk^\top}{d\,r(k)^3}.$$

For a tangent step $k^\top h=0$, so only the first term acts. For a radial step parallel to $k$, the two terms nearly cancel when $\epsilon$ is small relative to $\|k\|^2/d$. The remaining gain is $\epsilon/r(k)^3$.

<a id="figure-fig05_outliers_rmsnorm"></a>

**[Figure 10.1 · What happens to the same sideways error on a smaller key?](../docs/ch10.html#fig-fig05_outliers_rmsnorm)**

![Draw a circle centered at zero through the tip of the key. From the tip, draw two equal steps, one tangent to the circle and one along the outward radius.](figures/fig05_outliers_rmsnorm.png)

For a tangential perturbation, reducing the stabilized RMS from 1 to 0.1 multiplies the local gain by ten. The radial gain is ε/r³ and vanishes at zero stabilizer for a nonzero key.

A learned gain vector $\gamma$ changes the derivative to $\operatorname{diag}(\gamma)DN(k)$. To assess the effect on attention, follow the perturbation one step further. With a fixed query $q$, the first-order change of its dot product with the normalized key is $q^\top\operatorname{diag}(\gamma)DN(k)h$. Even an amplified error can be perpendicular to that query. [Chapter 17](#chapter-17) measures how much the output actually changes.

<a id="section-sources-and-contributions-for-chapter-10"></a>

#### Sources and contributions for Chapter 10

**What we contribute.** We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

##### Earlier and related work

- [Francis Bach (2017), On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions](https://jmlr.org/papers/v18/15-178.html). Section 2, especially the integral-operator factorization on page 5, gives the operator construction for random features. The chapter applies it to centered, variance-normalized scalar probes.
- [Biao Zhang and Rico Sennrich (2019), Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). The RMSNorm definition and its gradient analysis precede this exercise. The displayed Jacobian differentiates the stabilized map before the learned gain.
- [Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar and Yuxuan Chen (2020), Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245). The attention modification normalizes queries and keys by their Euclidean lengths with a learned logit scale. It provides context for angular sensitivity. Its scaling differs from the stabilized RMS map in Exercise 3.4.
- [Mostafa Dehghani et al. (2023), Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442). The query-key normalization intervention uses LayerNorm for training stability. An RMS-only Jacobian applies to architectures that specifically use RMS normalization.
- [Qwen Team (2025), Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). Section 2 describes Qwen3 pre-normalization and QK-Norm. The trace share and quantization effects in Chapter 17 belong to the book’s own experiment.

---

<a id="chapter-11"></a>

## Chapter 11 · Curvature, Frequencies, and Hidden Interactions
### *Hinge responses, Hermite polynomials and Walsh coefficients*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

[Sources and contributions](#sources-and-contributions-for-chapter-11)

In Chapter 10 we varied the weight and held a tiny bias fixed. This time hold the weight at 1 and slide the hinge of $(x-s)_+$ to the right. Follow the difference between the two batches from Chapter 7 as each input crosses the hinge.

<a id="figure-hinge_sweep"></a>

**[Figure 11.1 · Where can a hinge detect the balanced ray?](../docs/ch11.html#fig-hinge_sweep)**

![Put masses +1, −2, +1 at 1, 2, 3. At threshold 1.5 the three hinge values are 0, 0.5 and 1.5, so H(1.5) = 0.5. The sum is 1 at 2 and zero outside [1, 3].](figures/hinge_sweep.png)

The graph of H is a tent with base 2 and height 1. Its area is 1. A function with constant curvature 2, such as x², therefore has weighted sum 2.

The difference of the two batch totals is a tent,

$$H(s)=(1-s)_+-2(2-s)_++(3-s)_+=(1-|s-2|)_+.$$

Direct substitution for the square function confirms the prediction in the figure, $1^2-2(2^2)+3^2=2$. For a curve whose second derivative varies across the tent, we must weight each strip of area separately.

#### Why does area times curvature work?

Choose a direction $w$ and project each input to $z=w^\top x$. Denote the resulting signed masses by $\nu_w$. For finite data, integrating against $\nu_w$ means summing with those weights. Suppose the total mass and first projected moment vanish,

$$\int d\nu_w=0,\qquad \int z\,d\nu_w(z)=0.$$

Take $a$ below all projected points. For a twice continuously differentiable activation, integrating twice gives

$$\phi(z)=\phi(a)+(z-a)\phi'(a)+\int_a^\infty (z-s)_+\phi''(s)\,ds.$$

The first two terms disappear in the signed sum. Interchanging the sum and the integral leaves the hinge response $H_w(s)=\int(z-s)_+\,d\nu_w(z)$ inside. Above the last point every hinge is zero. Below the first point every hinge is linear and the moment conditions make the sum zero. We may therefore extend the integral over the whole line,

$$\int \phi(z)\,d\nu_w(z)=\int H_w(s)\phi''(s)\,ds.$$

This is the order-two Peano kernel formula, applied here to each projection (`ACT.3d`, Radon curvature transfer). It holds for compactly supported finite signed measures. At a corner include the jump in slope as a point mass. More generally, for a continuous activation whose distributional second derivative is a locally finite signed measure, the right side is $\int H_w(s)\,d\phi'(s)$. In the same sense $H_w''=\nu_w$.

| Activation | Curvature | Effect on a hinge sweep |
|---|---|---|
| ReLU with offset $b$ | Unit mass at $-b$ | Reads $H_w(-b)$ |
| Softplus | $\sigma'(s)$ | Averages with positive, symmetric weights |
| Sigmoid and tanh | Odd, negative for $s>0$ | Subtract opposite sides |
| GELU | $(2-s^2)\varphi(s)$ | Adds the center and subtracts the tails |
| Exponential | $e^s$ | Gives greater weight to larger projections |

Here $\sigma$ is the logistic sigmoid and $\varphi$ the standard normal density. The third experiment in `labs/verify_unified_theory_lab.py` uses the [sixth pattern from Chapter 9](#section-can-the-swiglu-and-elu-rows-disagree). The masses $(1,-4,6,-4,1)$ give a piecewise linear sweep with heights $(0,1,-2,1,0)$ at $-2,-1,0,1,2$. The positive and negative areas cancel, so a constant curvature gives zero. Weight the sweep by the GELU curvature instead and the integral is about $-0.82176$. The script compares it with the direct signed sum.

For a sign check on the original three points, take the tent on $[1,3]$. The tanh curvature is strictly negative there. This explains the negative reading we computed in Chapter 7.

Move the three points two units left without changing their masses. What happens to the tanh and ReLU readings?

<details>
<summary><strong>Center the tent at zero</strong></summary>

The tent becomes $(1-|s|)_+$. Its product with the odd tanh curvature is odd, so the integral is zero. ReLU samples the peak and gives 1. Direct evaluation at $-1,0,1$ agrees. An odd signed contrast with zero first moment has a different property. It gives zero against ReLU because the $|s|/2$ part cancels in opposite pairs and the $s/2$ part sums to zero.

</details>

#### Which degrees occur on a Gaussian input?

When the inputs follow a known probability law, we can ask how a feature correlates with particular targets. For $X\sim\mathcal N(0,I_d)$ and $\|w\|=1$, the projection $Z=w^\top X$ is standard normal. Its first three orthonormal Hermite polynomials are

$$h_0(z)=1,\qquad h_1(z)=z,\qquad h_2(z)=(z^2-1)/\sqrt2.$$

For example, $\mathbb E Z^2=1$ and $\mathbb E Z^4=3$, so $Z^2-1$ is centered with variance 2. It is perpendicular to $Z$ by symmetry. The next direction is $h_3(z)=(z^3-3z)/\sqrt6$. Subtracting $3z$ removes the correlation of $z^3$ with $z$.

In general $h_k=\operatorname{He}_k/\sqrt{k!}$ using the probabilists' Hermite polynomials. Write $c_k=\mathbb E[\phi(Z)h_k(Z)]$. For a square-integrable probe and target the expansion gives

$$\mathbb E[g(X)\phi(Z)]=\sum_{k\ge0}c_k\,\mathbb E[g(X)h_k(Z)].$$

For a smooth probe, Gaussian integration by parts gives $c_k=\mathbb E[\phi^{(k)}(Z)]/\sqrt{k!}$ when the integrals exist and the boundary terms vanish (`ACT.3e`). For ReLU, its linear odd part immediately gives $c_1=1/2$ and $c_3=c_5=\cdots=0$. Its even coefficients persist. For the sigmoid and tanh every positive even order vanishes and every odd order survives. The constant term is $1/2$ for the sigmoid and zero for tanh.

<details>
<summary><strong>Computing the ReLU coefficients</strong></summary>

The standard normal density satisfies $\operatorname{He}_k(z)\varphi(z)=(-1)^k\varphi^{(k)}(z)$. On the positive half-line ReLU equals $z$. For $k\ge2$, integrating by parts gives

$$c_k=\frac{(-1)^k}{\sqrt{k!}}\int_0^\infty z\varphi^{(k)}(z)\,dz=\frac{(-1)^k\varphi^{(k-2)}(0)}{\sqrt{k!}}.$$

Odd derivatives at zero vanish. Expand $e^{-z^2/2}$ to read off the even derivatives. For $m\ge1$ this yields

$$c_{2m}=\frac{(-1)^{m-1}(2m-3)!!}{\sqrt{2\pi(2m)!}}.$$

The double factorial multiplies the positive odd integers through $2m-3$, with empty product 1. Stirling's formula gives $|c_{2m}|\asymp m^{-5/4}$. The constant term is $\mathbb E Z_+=1/\sqrt{2\pi}$.

</details>

<details>
<summary><strong>Why every odd sigmoid coefficient is nonzero</strong></summary>

Odd symmetry after centering rules out even degrees. To check the odd degrees we use a Fourier integral. With $\widehat f(\xi)=\int e^{-i\xi x}f(x)\,dx$, substitute $u=\sigma(x)$. The beta integral gives

$$\widehat{\sigma'}(\xi)=\int_0^1 u^{-i\xi}(1-u)^{i\xi}\,du=|\Gamma(1+i\xi)|^2>0.$$

The gamma function has no zeros. Each pair of derivatives of $\sigma'$ multiplies its Fourier transform by $-\xi^2$. Averaging against the standard normal density then gives

$$\mathbb E[\sigma^{(2m+1)}(Z)]=\frac{(-1)^m}{2\pi}\int_{\mathbb R}\xi^{2m}\widehat{\sigma'}(\xi)e^{-\xi^2/2}\,d\xi.$$

The integral is strictly positive, so each odd coefficient is nonzero. Since $\tanh x=2\sigma(2x)-1$, its derivative also has a strictly positive Fourier transform and the same argument applies.

</details>

Whitening alone sets the covariance. A fair random sign already has mean zero and variance one, yet $X^2=1$ identically. Its second Hermite direction vanishes. For binary inputs we return to the Walsh basis from [Chapter 4](#chapter-4).

#### How does a gate change a three-way interaction?

On the uniform binary cube each $X_i$ is an independent random sign. The Walsh coefficient for a set $S$ is the average of the feature times $\chi_S(X)=\prod_{i\in S}X_i$. Averaging over one sign with its multiplier takes a finite difference,

$$\mathbb E_{X_i}[X_i\phi(z+w_i X_i)]=\frac{\phi(z+w_i)-\phi(z-w_i)}2=\delta_{w_i}\phi(z).$$

Repeat for all signs in $S$, then average over those left over (`ACT.3f`),

$$\mathbb E[\chi_S(X)\phi(b+w^\top X)]
=\mathbb E_{X_{S^c}}\left[\left(\prod_{i\in S}\delta_{w_i}\right)\phi(z)\right],$$
where $z=b+\sum_{j\notin S}w_j X_j$.

Take $g=X_1X_2X_3$ and $T=X_1+X_2+X_3$. Group the eight rows by the sum.

| $T$ | Rows | $g$ | Combined contribution to $8\mathbb E[g\phi(aT)]$ |
|---:|---:|---:|---|
| $3$ | 1 | $+1$ | $\phi(3a)$ |
| $1$ | 3 | $-1$ | $-3\phi(a)$ |
| $-1$ | 3 | $+1$ | $3\phi(-a)$ |
| $-3$ | 1 | $-1$ | $-\phi(-3a)$ |

The even part cancels between opposite rows, and a linear odd part cancels between radii. This gives zero for ReLU and SiLU. For tanh the table gives

$$\mathbb E[g\tanh(aT)]=\frac{\tanh(3a)-3\tanh(a)}{4}=-2a^3+O(a^5).$$

Now give the probe one known factor, $X_1$, at unit scale. Multiplying by that factor changes $g$ to $X_2X_3$. Two of the four remaining inputs have $X_2+X_3=0$ and contribute nothing. The two equal-sign inputs each have probability $1/4$, so

$$\mathbb E[gX_1\operatorname{SiLU}(a(X_2+X_3))]=\frac a2\tanh(a)=\frac{a^2}{2}+O(a^4).$$

#### Check the coefficients by enumeration

This calculation repeats the three-point comparison in Chapter 10 and enumerates the eight binary inputs. Try halving $a$. Near zero the tanh coefficient should fall by a factor close to eight and the gated coefficient by a factor close to four.

<a id="lab-e"></a>

```python
import itertools
import numpy as np
from scipy.special import expit

x = np.array([-1.0, 0.0, 1.0])
for name, h in [("ReLU", np.maximum(x, 0)), ("tanh", np.tanh(x)), ("SiLU", x * expit(x))]:
    A = (h[2] - h[0]) / 2
    B = (h[2] + h[0]) / 2 - h[1]
    den = 3 * A**2 + B**2
    print(f"{name:5s} | odd={3*A**2/den:.4f} | even={B**2/den:.4f} | right={(3*A+B)**2/(4*den):.4f}")

X = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
g = X.prod(axis=1)
T = X.sum(axis=1)
for a in (0.01, 0.005):
    z = a * (X[:, 1] + X[:, 2])
    c_relu = np.mean(g * np.maximum(a * T, 0))
    c_tanh = np.mean(g * np.tanh(a * T))
    c_swig = np.mean(g * X[:, 0] * z * expit(z))
    print(f"a={a:g} | ReLU={c_relu:.1e} | tanh={c_tanh:.2e} | SwiGLU={c_swig:.2e}")
    assert abs(c_relu) < 1e-15
    assert abs(c_tanh - (np.tanh(3*a) - 3*np.tanh(a))/4) < 1e-15
    assert abs(c_swig - a*np.tanh(a)/2) < 1e-15
```

At $a=0.01$ the two nonzero coefficients are about $-2.00\times10^{-6}$ and $5.00\times10^{-5}$. At $a=0.005$ they are about $-2.50\times10^{-7}$ and $1.25\times10^{-5}$. The ReLU residual is within rounding error of zero.

Only the SiLU argument was scaled. Multiplying the $X_1$ branch by $a$ as well would restore a cubic leading term. These raw coefficients describe a probe with access to a useful input. How does a network learn such a direction in the first place? Chapter 12 studies that process.

<a id="section-sources-and-contributions-for-chapter-11"></a>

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

<a id="practice-iii"></a>

## Part III Practice Problems & Worked Solutions
### *Activation kernels, gates, outliers and sensitivity*

The exercises use the methods and sources in [Chapter 7](#section-sources-and-contributions-for-chapter-7), [Chapter 8](#section-sources-and-contributions-for-chapter-8), [Chapter 9](#section-sources-and-contributions-for-chapter-9), [Chapter 10](#section-sources-and-contributions-for-chapter-10) and [Chapter 11](#section-sources-and-contributions-for-chapter-11). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-3-1"></a>

#### Problem 3.1 (★ Computation) · Which radii can cancel?


For each activation find the even and odd parts and determine which signed masses $t$ give zero at every weight with no bias. Use Theorem 8.2 (`ACT.1g+`) where its hypotheses hold. For the first and fourth functions, exhibit a nonzero contrast on just two points of one ray.

1. $\phi_1(s)=(s)_+^2$.
2. $\phi_2(s)=\log(1+e^s)-\log 2$, centered Softplus.
3. $\phi_3(s)=s$ for $s\ge0$ and $e^s-1$ for $s<0$, the ELU with parameter 1.
4. $\phi_4(s)=|s|^{3/2}\exp(\sin(2\pi\log_3|s|))$ for $s\ne0$, with $\phi_4(0)=0$.

For the last function, first compare radii 1 and 3. The full classification is an extension using Fourier series. Group radii whose ratios are integer powers of 3.

<details>
<summary><strong>Worked solution to Problem 3.1</strong></summary>

**1. Squared ReLU.** The even part is $s^2/2$, so the second moment $M_2=\sum_v t_v vv^\top$ must vanish. The odd part is $s|s|/2$. On each line with chosen unit direction $u$ we also need

$$\sum_{r>0} r^2(t_{ru}-t_{-ru})=0.$$

Together these conditions suffice. For any $v\ne0$, masses $4$ at $v$ and $-1$ at $2v$ cancel because $\phi_1(2s)=4\phi_1(s)$.

**2. Centered Softplus.** The identity $1+e^s=2e^{s/2}\cosh(s/2)$ gives odd part $s/2$ and even part $\log\cosh(s/2)$. The even part is smooth and nonpolynomial on the positive half-line. For example, its second derivative is positive and tends to zero, which no nonzero polynomial can do. The kernel therefore requires and is determined by $M_1=0$ and $P_v=0$ for every nonzero pair. On $\{\pm v,\pm2v,\pm3v\}$ this gives rank four, from three pair sums and one independent first moment.

**3. ELU.** For $s>0$ the even and odd parts are $(s+e^{-s}-1)/2$ and $(s-e^{-s}+1)/2$. Both extend smoothly to zero from the right. Both are nonpolynomial on the half-line, so every $P_v$ and every $D_v$ must be zero. Thus each nonzero point has zero mass. The rank on those same six points is six. A mass at zero remains free because $\phi_3(0)=0$.

**4. Log-periodic activation.** This function is even. It has no second-order integer-power expansion at zero. Increasing $\log_3 |s|$ by 1 leaves the sine unchanged, so $\phi_4(3s)=3\sqrt3\,\phi_4(s)$. Place $3\sqrt3$ at $v$ and $-1$ at $3v$.

On a line with unit direction $u$, group positive radii by $r\sim r'$ if $r/r'=3^j$ for some integer $j$. For each class $B$ the test is

$$\sum_{r\in B}r^{3/2}(t_{ru}+t_{-ru})=0.$$

The origin is free. To see why these tests suffice, divide the line profile for $s>0$ by $s^{3/2}$. Each group multiplies a single translate of $F(x)=\exp(\sin(2\pi x))$ in the coordinate $x=\log_3 s$, with the displayed sum as coefficient.

For necessity, Theorem 8.1 requires a polynomial line profile. Tripling its argument multiplies it by $3^{3/2}$, impossible for a nonzero polynomial with integer degrees. Thus the line profile is zero. To separate the translates, shift the sine by a quarter period to obtain cosine. With $z=e^{2\pi i x}$,

$$\exp(\cos(2\pi x))=\exp(z/2)\exp(z^{-1}/2).$$

Expanding the two exponentials gives a positive coefficient at every integer frequency. Shifting back multiplies these by phases of modulus one. If there are $m$ groups, taking frequencies $0,\ldots,m-1$ of the zero profile yields a Vandermonde system with distinct nodes $e^{2\pi i\log_3 r}$, one per group. Its only solution is zero. This also shows that arbitrarily many stretches with distinct phases are independent.

</details>


<a id="problem-3-2"></a>

#### Problem 3.2 (★★ Proof) · Multiplying a feature and stacking layers


**(a)** Let $g_u(x)=u^\top x$ and let $t$ assign signed masses on a finite set closed under negation. For $P_v(t)=t_v+t_{-v}$ and $D_v(t)=t_v-t_{-v}$, prove the gating identities (`ACT.2c–2d`)

$$P_v(g_u\odot t)=(u^\top v)D_v(t),\qquad D_v(g_u\odot t)=(u^\top v)P_v(t).$$

Which odd contrasts can SwiGLU detect that an ungated SiLU misses? What restriction arises for a fixed $u$?

**(b)** Define $F_1(x)=W_1x$ and $F_j(x)=W_j\operatorname{ReLU}(F_{j-1}(x))$ for $2\le j\le L$. Allow arbitrary compatible widths and no biases. Prove by induction that $F_L(\lambda x)=\lambda F_L(x)$ for $\lambda\ge0$. Apply this to masses $+2$ at $v$ and $-1$ at $2v$ (`ACT.2f`).

<details>
<summary><strong>Worked solution to Problem 3.2</strong></summary>

**(a)** The gate has $g_u(-v)=-g_u(v)$. Substitution gives

$$P_v(g_u\odot t)=g_u(v)t_v-g_u(v)t_{-v}=g_u(v)D_v(t),$$

$$D_v(g_u\odot t)=g_u(v)t_v+g_u(v)t_{-v}=g_u(v)P_v(t).$$

An odd mass distribution with $M_1=0$ is silent for ungated SiLU. A nonzero difference on a pair with $u^\top v\ne0$ becomes a nonzero sum. The even SiLU profile is DIP, so some weight detects it. A fixed gate discards every pair perpendicular to $u$.

**(b)** The base case $F_1(x)=W_1x$ follows by linearity. Suppose the property holds for $F_{L-1}$. Since $(\lambda s)_+=\lambda(s)_+$ for $\lambda\ge0$,

$$F_L(\lambda x)=W_L\operatorname{ReLU}(\lambda F_{L-1}(x))=\lambda F_L(x).$$

The signed reading is $2F_L(v)-F_L(2v)=0$. Neither the induction nor the conclusion uses the layer widths.

</details>


<a id="problem-3-3"></a>

#### Problem 3.3 (★★★ Comparison) · When the preferred probe changes


**(a)** Let $X$ be uniform on $\{-1,0,1\}$ and take $g(X)=\mathbf1_{X=1}-1/3$. Compute the squared correlations of ReLU and tanh with $g$ at unit weight.

**(b)** Now give $X$ probabilities $0.495$ each at $\pm1$ and $0.005$ each at $\pm100$. Compute both squared correlations for the sign target $\operatorname{sign}(X)$ and then for the magnitude target $|X|-\mathbb E|X|$. Why does the first comparison differ from the limiting ratio 199 in Chapter 10?

**(c)** On the seven points $\{0,\pm e_1,\pm e_2,\pm e_3\}\subset\mathbb R^3$, consider the family $\sin(w^\top x+b)$ for unrestricted $w$. Explain the change in rank as the fixed offset goes from $0.3$ to $\pi/2$ (`ACT.3g`).

<details>
<summary><strong>Worked solution to Problem 3.3</strong></summary>

**(a)** ReLU gives $(0,0,1)$, exactly $g+1/3$, so the squared correlation is 1. For tanh write $t=\tanh(1)$. Its values $(-t,0,t)$ have variance $2t^2/3$ and covariance $t/3$ with $g$. Since $\operatorname{Var}(g)=2/9$, we get

$$\rho^2=\frac{(t/3)^2}{(2t^2/3)(2/9)}=\frac34.$$

**(b)** Set $m_1=\mathbb E|X|=1.99$ and $m_2=\mathbb E X^2=100.99$. The variance of $|X|$ is $m_2-m_1^2=97.0299$. ReLU has mean $0.995$ and variance $100.99/2-0.995^2=49.504975$. Its covariances with the two targets are $m_1/2=0.995$ and $(m_2-m_1^2)/2=48.51495$.

The tanh mean is zero by symmetry. Put $u=\tanh(1)$ and $v=\tanh(100)$. The covariance with sign is $0.99u+0.01v$, the variance is $0.99u^2+0.01v^2$, and the covariance with magnitude vanishes by oddness. Squaring and dividing by the relevant variances gives

| Target | ReLU | tanh |
|---|---:|---:|
| Sign | 0.0200 | 0.9990 |
| Centered magnitude | 0.4900 | 0.0000 |

For sign the ratio is about $49.96$ using unrounded values. Increasing the outlier magnitude to infinity while keeping the slope at one gives about $198.81$. To reach the limiting ratio 199 the probe must also saturate at the smaller magnitude.

**(c)** The shifted sine has even term $\sin b\cos s$ and odd term $\cos b\sin s$. At $b=0.3$ both factors are nonzero. The constant at the origin and the six functions $\cos w_i,\sin w_i$ for $i=1,2,3$ are independent, as one can see by varying one coordinate at a time. At $b=\pi/2$ each opposite pair gives the same cosine. Only the constant and three cosine directions remain. Rank falls from seven to four.

</details>


<a id="problem-3-4"></a>

#### Problem 3.4 (★★★★ Application) · Two directions of error and two smooth activations


**(a)** In dimension four let $N(k)=k/r(k)$ with $r(k)=\sqrt{\|k\|_2^2/4+\epsilon}$ and $\epsilon=10^{-6}$. At $k=(0.1,0,0,0)^\top$, compute the Jacobian. Compare the local gains $\|DN(k)e_2\|$ and $\|DN(k)e_1\|$ for the unit tangent and radial directions. What else would you need to predict the downstream effect on the attention sink in Chapter 17?

**(b)** For the hinge representation in Chapter 11 (`ACT.3d`), compute the curvature at zero of $\operatorname{SiLU}(s)=s\sigma(s)$ and $\operatorname{GELU}(s)=s\Phi(s)$. Here $\sigma$ is the logistic sigmoid and $\Phi$ the standard normal distribution function. What happens to a rapidly oscillating component of the hinge response when integrated against these curvatures? Compare ReLU.

<details>
<summary><strong>Worked solution to Problem 3.4</strong></summary>

**(a)** The denominator is $r=\sqrt{0.002501}\approx0.050010$. Only the first entry of $kk^\top$ on the diagonal is nonzero. Substituting into $DN(k)=I/r-kk^\top/(4r^3)$ gives

$$DN(k)=\operatorname{diag}\left(\frac{\epsilon}{r^3},\frac1r,\frac1r,\frac1r\right).$$

The first entry gives the radial gain, about $0.007995$. Each of the other three gives a tangent gain of about $19.996$. Their ratio is exactly $r^2/\epsilon=2501$. These are local gains. A finite step of length one would be ten times the original key length.

Chapter 17 estimates that sequence starts account for about $0.0004\%$ of the trace of the layer's input second-moment matrix. Here we have the derivative at one projected key. Predicting a change in attention also requires the actual perturbation, learned gains, query direction, competing logits and values.

**(b)** Differentiating twice gives

$$\operatorname{SiLU}''(s)=2\sigma'(s)+s\sigma''(s),\qquad \operatorname{GELU}''(s)=(2-s^2)\varphi(s),$$

where $\varphi$ is the standard normal density. The curvatures at zero are $2(1/4)=1/2$ and $2/\sqrt{2\pi}=\sqrt{2/\pi}\approx0.7979$.

Take $H(s)=A(s)\cos(\omega s)$ with $A(s)=(1-s^2)_+^3$. Both $H$ and $H'$ vanish outside $[-1,1]$. This is a hinge response for the signed density $H''$. Integrating by parts gives $\int_s^\infty (z-s)H''(z)\,dz=H(s)$.

For either smooth activation, put $f=A\phi''$. Twice integrating by parts gives, for $\omega\ne0$,

$$\left|\int H(s)\phi''(s)\,ds\right|=\frac{1}{\omega^2}\left|\int f''(s)\cos(\omega s)\,ds\right|\le\frac{1}{\omega^2}\int|f''(s)|\,ds.$$

The last integral is finite and independent of $\omega$, so the reading tends to zero. More generally, the Riemann–Lebesgue lemma gives convergence for any integrable $A\phi''$. ReLU's curvature is a unit mass at zero, so it reads $H(0)=1$ at every frequency. The two smooth curvatures each integrate to one, the difference of their limiting slopes, though both change sign.

</details>


---

# Part IV · How Neural Networks Learn Hidden Information

A reader gives two inputs the same answer. Are their features identical? Will more training help? Has the reader found an easier way to guess? Each explanation suggests a different experiment.

---

<a id="chapter-12"></a>

## Chapter 12 · What Neural Networks Learn First
### *Learning rates, a cubic target and the cost of an imperfect signal*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-12)

#### Which errors will disappear if we wait?

Two independent fair signs $x,y$ give four equally likely inputs. We want to learn $g=x+y+xy$. Our reader can adjust two weights, starting at zero.

$$f_w(x,y)=w_1\sqrt{10}\,x+w_2(0.1)y.$$

After a thousand small steps, the reader has learned almost all of $x$. It has barely touched $y$ or $xy$. Which of those two terms would another million steps help?

| $x$ | $y$ | $xy$ | $g$ |
|---:|---:|---:|---:|
| $+1$ | $+1$ | $+1$ | $3$ |
| $+1$ | $-1$ | $-1$ | $-1$ |
| $-1$ | $+1$ | $-1$ | $-1$ |
| $-1$ | $-1$ | $+1$ | $-1$ |

Multiply any two of the first three columns row by row and average. The result is zero. Each column has mean square one. These are three orthonormal directions for the inner product $\langle u,v\rangle=\mathbb E[uv]$. The reader can reproduce $y$ by setting $w_2=10$. Every possible prediction has zero inner product with $xy$.

Write the residual $g-f_w$ as $r_x x+r_y y+r_{xy}xy$. Orthogonality turns the loss into a sum of three squares.

$$\mathcal L=\tfrac12\mathbb E[(g-f_w)^2]=\tfrac12\bigl[(1-\sqrt{10}\,w_1)^2+(1-0.1w_2)^2+1\bigr].$$

A gradient step increases $w_2$ by $\eta(0.1)r_y$. The prediction along $y$ changes by another factor of $0.1$, so its residual shrinks by the factor $1-0.01\eta$. The scale of the feature enters **twice**. Doing the same for $x$ gives

$$r_x^+=(1-10\eta)r_x,\qquad r_y^+=(1-0.01\eta)r_y,\qquad r_{xy}^+=r_{xy}.$$

All three residuals start at one. With $\eta=0.001$, after 1,000 steps they are approximately $0.0000432$, $0.99005$ and $1$. A million more steps reduce the second to about $0.000045$ and leave the third at one.

#### What sets the time scale?

The same calculation works when the columns of the feature matrix are correlated. Let $A$ map weights to predictions, with adjoint $A^*$ taking inner products with the features. On $n$ equally weighted rows, $A^*=A^\top/n$ when the weights use the ordinary Euclidean inner product. With $r=g-Aw$, the gradient of the loss is $-A^*r$, so

$$w^+=w+\eta A^*r,\qquad r^+=(I-\eta K)r,\qquad K=AA^*.$$

Choose an orthonormal eigenbasis of $K$. Each residual coefficient $r_j$ changes by a factor $1-\eta\lambda_j$. A positive eigenvalue gives decay when $0<\eta\lambda_j<2$. A zero eigenvalue leaves the initial error intact. In the limit of small steps with elapsed time $t$ equal to step count times $\eta$, we get **gradient flow**.

$$\dot r=-Kr,\qquad r_j(t)=r_j(0)e^{-\lambda_j t}.$$

<a id="figure-learning_modes"></a>

**[Figure 12.1 · Is the last term slow or impossible to learn?](../docs/ch12.html#fig-learning_modes)**

![For x + y + xy with independent fair signs, let all three residuals start at 1. Under the fixed training operator they evolve as exp(−10t), exp(−0.01t) and 1.](figures/learning_modes.png)

After 1,000 time units, less than 0.00005 of the y coefficient remains in the residual. The residual on xy is still 1. Waiting helps only when the rate is positive.

For a positive rate, reducing the residual amplitude to a fraction $0<\epsilon<1$ takes $\log(1/\epsilon)/\lambda_j$. To reach one tenth takes about $0.23$ time units for $x$ and $230$ for $y$. The contribution to squared loss has then fallen to one hundredth of its original size.

This is the fixed-feature result `ACT.3b`. In Chapter 10 each normalized probe has unit mean square, and $C_\phi$ averages their outer products. Here the training operator **sums** the outer products of the scaled features. With probabilities $1000/1001$ and $1/1001$ for the unit probes $x$ and $y$, respectively, we have $K=10.01\,C_\phi$. A common scale changes the units of time. Scaling the two features differently changes which term we learn first.

**Try a change of units.** Replace $0.1y$ by $y$, reset both weights to zero and keep the step size. Which of the three errors changes its learning curve? What is the smallest attainable loss?

<details>
<summary><strong>Compare the new rates and the limiting loss</strong></summary>

Only the rate for $y$ changes, from $0.01$ to $1$. The new residual coefficient after 1,000 steps is $0.999^{1000}\approx0.368$. Either feature scale lets the reader fit $x+y$ exactly. The residual $xy$ still has mean square one, so the minimum loss stays at $1/2$. Adding a third feature $xy$ would remove that last error.

</details>

With trainable features, write $J_t$ for the Jacobian of predictions with respect to all trainable weights. The chain rule still gives $\dot r=-J_t J_t^*r$ for squared loss. Now the eigendirections themselves may move. To see how a new direction starts to grow, we can study a single gate.

#### How does a multiplier help a gate learn?

In Chapter 11 a product of three signs became easier to detect when we supplied one sign as a multiplier. We can measure the same effect on a smooth target. Let $X\sim\mathcal N(0,I_d)$ and let $w_*,u,v$ be unit vectors. Take

$$g(X)=H_3(w_*^\top X),\qquad H_3(s)=s^3-3s,\qquad B_{u,v}(X)=(u^\top X)\,\sigma(v^\top X),$$

where $\sigma=\operatorname{SiLU}$. We use the unnormalized Hermite polynomial $H_3=\sqrt{6}\,h_3$ in the notation of Chapter 11. Subtracting $3s$ makes it orthogonal to the linear feature $s$ under the standard normal law. The multiplier $u^\top X$ represents a feature supplied by an earlier stage, often called the *parent*. Keep $u$ fixed for now and train $v$.

We will minimize the negative raw correlation $\mathcal J=-\mathbb E[gB_{u,v}]$. This choice isolates the target term in squared loss. The full squared loss would also depend on $\mathbb E[B_{u,v}^2]$. Three inner products describe the calculation.

| Quantity | Meaning |
|---|---|
| $\alpha=u^\top w_*$ | Alignment already supplied by the parent |
| $z=v^\top w_*$ | Alignment the gate needs to acquire |
| $h=u^\top v$ | Overlap between parent and gate |

For $G\sim\mathcal N(0,1)$, put $c_2=\mathbb E[\sigma''(G)]\approx0.35084544$ and $D_\sigma=\mathbb E[\sigma^{(4)}(G)]\approx-0.18520596$. Here $c_2$ denotes a derivative average. Divide it by $\sqrt{2!}$ for the coefficient in Chapter 11's orthonormal convention. Then

$$\mathcal C(u,v)=\mathbb E[gB_{u,v}]=3c_2\alpha z^2+D_\sigma h z^3.$$

<details>
<summary><strong>Where do the two powers of z come from?</strong></summary>

Let $\partial_*$ denote differentiation along $w_*$. Integrate by parts three times in the Gaussian coordinate $w_*^\top X$. The derivatives of the Gaussian density supply $H_3$ with the required sign, giving $\mathbb E[gB_{u,v}]=\mathbb E[\partial_*^3 B_{u,v}]$. The Gaussian density makes the boundary terms vanish.

The linear multiplier can be differentiated at most once. Choosing which of the three derivatives hits it gives the factor of three.

$$\partial_*^3 B_{u,v}=3\alpha z^2\sigma''(v^\top X)+(u^\top X)z^3\sigma'''(v^\top X).$$

For the second term, integrate by parts once in the direction $u$. Differentiating $\sigma'''(v^\top X)$ contributes $h\sigma^{(4)}(v^\top X)$. Taking expectations gives the formula.

</details>

Start at a gate $v_0$ perpendicular to $w_*$. Turn it through a small angle $\theta$ along the unit sphere by taking $v(\theta)=v_0\cos\theta+w_*\sin\theta$. Then $z=\sin\theta$ and $h=h_0\cos\theta+\alpha\sin\theta$, where $h_0=u^\top v_0$. Substitution gives

$$\mathcal J(v(\theta))=-3c_2\alpha\theta^2-D_\sigma h_0\theta^3+O(\theta^4).$$

With $\alpha=0$ the leading term is cubic if $h_0\ne0$. Along this circle, a small initial tilt on the side $D_\sigma h_0 z_0>0$ grows at a rate proportional to $z^2$. Reaching a fixed small threshold in magnitude takes time of order $1/|z_0|$. The opposite tilt shrinks. For $\alpha=h_0=0$ the correlation vanishes along the entire circle.

For $\alpha>0$ the curvature at zero is $-6c_2\alpha$. Either small tilt lowers the loss. The gate stays put at **exactly** zero alignment in noiseless gradient flow. With a small positive seed the leading equation is $\dot z=6c_2\alpha z+O(z^2)$. The change from cubic to quadratic loss near zero is the effect called the *SwiGLU binding leap*.

<details>
<summary><strong>Check the speed on the full sphere</strong></summary>

The angular calculation lets $v$ move in one plane. To let it turn freely, differentiate the correlation as a function of $z$ and $h$, then project its gradient onto the tangent plane with $I-vv^\top$.

$$\dot v=(I-vv^\top)\big[(6c_2\alpha z+3D_\sigma h z^2)w_*+D_\sigma z^3u\big].$$

Taking the inner product with $w_*$ gives

$$\dot z=(1-z^2)(6c_2\alpha z+3D_\sigma h z^2)+D_\sigma z^3(\alpha-hz).$$

Since $|h|\le1$, the leading term is $6c_2\alpha z$ for any nonzero $\alpha$. Reversing the parent reverses the sign of this rate. A small tilt then shrinks if the reversed parent has negative alignment.

</details>

#### How long until the gate reaches 0.1?

Take $\alpha=0.7$. The curvature is about $-1.473551$. The linearized flow from $z_0=0.001$ to $z_1=0.1$ takes

$$T_{\mathrm{lin}}=\frac{\log(z_1/z_0)}{6c_2\alpha}\approx3.125.$$

For fixed positive $\alpha$ and a sufficiently small fixed $z_1$, the true time differs by $O(1)$ as $z_0\downarrow0$. Indeed, the reciprocal speed differs from $1/(6c_2\alpha z)$ by a bounded function over that interval.

In `PARITY-DYN-02` we took 600 projected gradient steps of size 0.01 in dimension 64, renormalizing after each step. Every gate started at $z_0=0.001$. The experiment used the population formula above, so randomness came from the starting vectors. A separate finite difference check gave curvature $-1.47355086$, within $7.6\times10^{-9}$ of the formula.

| Parent | Reached $z=0.1$ by time 6 | Median first crossing |
|---|---:|---:|
| Fixed, $\alpha=0.7$ | 128 of 128 | 3.16 |
| Fixed, $\alpha=0$ | 0 of 128 | None |
| Random, trained with the gate | 0 of 128 | None |

The last row changes what we train. The short run tells us how often a positive crossing occurred within this budget. It leaves open what a longer run or another loss would do.

#### What survives a chain of gates?

Suppose each stage can pass along only a fraction $\alpha_j$ of the incoming signal. Then $k-1$ transitions retain $\alpha_{\mathrm{eff}}=\prod_{j=1}^{k-1}\alpha_j$. This accumulated loss is called *fidelity debt*. Nine transitions at $1/2$ leave one part in 512.

For example, try to recover $xy$ from two noisy signs $xN_1,yN_2$. Suppose $N_1,N_2$ are independent signs, independent of the inputs, and each flips its input with probability $1/4$. Each has mean $1/2$. The product agrees with $xy$ when neither sign flips or when both flip, with probability $(3/4)^2+(1/4)^2=5/8$. Its correlation with $xy$ is $2(5/8)-1=1/4$, the product of the two mean signs. Shared noise would change this calculation. If the same sign flips both inputs, their product is always right.

For a mean estimated from $n$ independent samples of fixed variance $s^2$, the standard error is $s/\sqrt n$. To compensate for a signal 512 times smaller requires $512^2=262{,}144$ times as many samples. A second route carrying the original feature would invalidate the scalar model. A change in noise variance would change the sample calculation.

A different question is how many noisy statistical queries it takes to find an unknown Boolean parity. Lower bounds for the family of **all** parities need not apply at fixed degree $k$, where there are only $\binom{d}{k}$ candidate supports, polynomial in $d$.

In the sign example, learning $x$ quickly did nothing to slow down $y$. Their updates were independent. How could we tell if early success on one feature actually suppressed another?

<a id="section-sources-and-contributions-for-chapter-12"></a>

#### Sources and contributions for Chapter 12

**What we contribute.** The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

##### Earlier and related work

- [Xu, Zhao, Song, Stewart and Ermon (2020), A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689). Predictive $\mathcal V$-information measures the improvement in expected log loss available to a chosen family of predictors. Here we fix a training rule and ask how quickly it can reduce the error in one direction.
- [Jacot, Gabriel & Hongler (2018), Neural Tangent Kernel: Convergence and Generalization in Neural Networks](https://arxiv.org/abs/1806.07572). Section 5 gives least-squares kernel flow and spectral decay. ACT.3b uses its fixed-feature case. A moving tangent kernel requires the time-dependent equation.
- [Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). Defines the SwiGLU and GEGLU feed-forward variants. The Gaussian cubic target and curvature calculation are separate.
- [Janzamin, Sedghi & Anandkumar (2014), Score Function Features for Discriminative Learning: Matrix and Tensor Framework](https://arxiv.org/abs/1412.2863). Theorem 6 gives higher-order integration by parts. For a standard Gaussian the third score in a unit direction is the probabilists’ Hermite polynomial H₃.
- [Ben Arous, Gheissari & Jagannath (2021), Online stochastic gradient descent on non-convex losses from high-dimensional inference](https://jmlr.org/papers/v22/20-1288.html). The information exponent relates the first nonzero local term to learning times in online high-dimensional inference. The chapter instead times a specified population flow with one parent held fixed.
- [Abbe, Boix Adserà & Misiakiewicz (2023), SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics](https://proceedings.mlr.press/v195/abbe23a.html). Prior work on leap complexity, successive feature acquisition and saddle escape. Its learning guarantees depend on the target class and algorithm.
- [Kearns (1998), Efficient Noise-Tolerant Learning from Statistical Queries](https://homepages.math.uic.edu/~lreyzin/papers/kearns98.pdf). Theorem 5 concerns learning the class of all Boolean parities through statistical queries. It does not give exponential hardness in dimension for a fixed parity degree.

##### Project records

- [LocalSymmetry / Gnomon (2026), PARITY-DYN-02 outcomes](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L483-L510). The recorded finite difference is −1.47355086. Hit fractions are 1 and 0 for a partial anchor and a frozen orthogonal parent. The median time for the first condition is 3.16.
- [LocalSymmetry / Gnomon (2026), Neural discovery lab](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/neural_discovery_lab.py#L349-L418). The code uses dimension 64 and 128 starts and records the first crossing of 0.1. The protocol hash in the result file cannot date the protocol independently.

---

<a id="chapter-13"></a>

## Chapter 13 · When Learning One Pattern Prevents Learning Another
### *Delayed growth, regularization and shortcuts across environments*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-13)

#### Did the first feature hold the second one back?

At time $2.30$ a network has learned half of one pattern and only about $12\%$ of another. Remove the stronger pattern from the task and start over. When will the weaker one reach the same point?

In our first model it gets there at precisely the same time. In the second, an easy predictor can slow the other feature down. To tell the two cases apart, we need to see where the gradient comes from.

#### Two quadratic features that learn independently

Let $X_1,X_2$ be independent standard normal variables. The features $U_j=(X_j^2-1)/\sqrt2$ have mean zero and variance one. A teacher gives the answer $U_1+0.2U_2$. Our student predicts $c_1U_1+c_2U_2$, where $c_j=w_j^2$. Here $w_j$ is what we train. We will write $\alpha_j$ for the target coefficient, so $\alpha_1=1$ and $\alpha_2=0.2$.

Measure loss by one quarter of the mean squared error. This choice fixes the unit of time. Independence removes the cross term, giving

$$\mathcal L=\tfrac14\left[(w_1^2-\alpha_1)^2+(w_2^2-\alpha_2)^2\right].$$

Differentiating with respect to $w_j$ gives $\dot w_j=w_j(\alpha_j-w_j^2)$ under gradient flow. Applying the chain rule once more gives a scalar **Riccati equation** with a logistic solution. For $c_j(0)=c_0>0$ and $\alpha_j>0$,

$$\dot c_j=2c_j(\alpha_j-c_j),\qquad c_j(t)=\frac{\alpha_j c_0}{c_0+(\alpha_j-c_0)e^{-2\alpha_j t}}.$$

One way to solve it is to set $p=1/c_j$. Then $\dot p=2-2\alpha_jp$, the same linear decay as in Chapter 12 after subtracting $1/\alpha_j$. The other mode never enters the equation. Even a student trained on $0.2U_2$ alone follows exactly this curve for $c_2$.

It will help to write the weights as a matrix $W$. In this example $W=\operatorname{diag}(w_1,w_2)$, its Gram matrix is $C=W^\top W=\operatorname{diag}(c_1,c_2)$ and the teacher matrix is $D=\operatorname{diag}(1,0.2)$. A wider student with $C(0)=c_0I$ follows the same two curves.

<details>
<summary><strong>Why the same curves describe a wide quadratic network</strong></summary>

For $X\sim\mathcal N(0,I_d)$ and symmetric $M$, put $Y_M=(X^\top M X-\operatorname{tr}M)/\sqrt2$. Rotate into an eigenbasis of $M$. The coordinates are again independent standard normals. Each squared coordinate has variance $3-1=2$, so $\mathbb E[Y_M^2]=\sum_j\lambda_j(M)^2=\|M\|_F^2$.

Take a positive semidefinite teacher $D$ and a student $C=W^\top W$, where each row of $W$ is a hidden unit's weight vector. Then $\mathcal L=\tfrac14\mathbb E[(Y_C-Y_D)^2]=\tfrac14\|C-D\|_F^2$. Since $dC=(dW)^\top W+W^\top(dW)$, the gradient is $W(C-D)$. Differentiating $W^\top W$ gives the matrix Riccati equation

$$\dot W=W(D-C),\qquad \dot C=DC+CD-2C^2.$$

If $C(0)=c_0I$, the flow stays diagonal in a fixed eigenbasis of $D$. Each diagonal entry satisfies the equation above with the corresponding teacher eigenvalue. This initialization requires at least $d$ rows in $W$ and exactly orthogonal columns of equal length. Random columns with this Gram matrix only **in expectation** need not give the same independent curves.

</details>

#### How far apart are their halfway times?

Start both modes at $c_0=0.01$. For $c_0<\alpha_j/2$, setting $c_j=\alpha_j/2$ gives

$$T_j=\frac{1}{2\alpha_j}\log\frac{\alpha_j-c_0}{c_0}.$$

The first mode gets halfway at $T_1=\log(99)/2\approx2.30$. At that time $c_2=0.02331$, only $11.66\%$ of $0.2$. The second mode reaches its own halfway point at $T_2=\log(19)/0.4\approx7.36$. A checkpoint between these times can make the learner look selective.

The gap grows as we reduce $c_0$. At $T_1$, the exponential in the second curve is $(c_0/(\alpha_1-c_0))^{\alpha_2/\alpha_1}$. For fixed $0<\alpha_2<\alpha_1$ this term tends to zero more slowly than $c_0$. Keeping the leading term in the denominator gives

$$c_2(T_1)\sim\alpha_1^{\alpha_2/\alpha_1}c_0^{1-\alpha_2/\alpha_1}\quad(c_0\downarrow0).$$

As we reduce the starting scale, the second mode is smaller at this checkpoint. Yet in every run with $0<c_0<0.1$ it eventually reaches half its own target.

#### What changes the final answer?

Ordinary weight decay with $\lambda\ge0$ adds $\tfrac\lambda2\|W\|_F^2$ to the loss. It subtracts $\lambda W$ from $\dot W$. A coverage penalty with $\gamma\ge0$ adds $\tfrac\gamma4\|C-\tau I\|_F^2$ instead, pulling the squared strengths toward $\tau>0$. Its contribution to $\dot W$ is $\gamma W(\tau I-C)$. Each mode now follows $\dot c=2c(a-bc)$ with the following constants.

| Penalty | $a$ | $b$ | Limit from $c_0>0$ |
|---|---|---|---|
| None | $\alpha$ | $1$ | $\alpha$ |
| Weight decay | $\alpha-\lambda$ | $1$ | $\max(\alpha-\lambda,0)$ |
| Coverage | $\alpha+\gamma\tau$ | $1+\gamma$ | $(\alpha+\gamma\tau)/(1+\gamma)$ |

For the two features above, predict the limiting coefficients with decay $\lambda=0.3$ and with coverage $\gamma=1$, $\tau=0.2$. Does either choice recover the original teacher?

<a id="figure-slow_modes"></a>

**[Figure 13.1 · Which penalty changes the destination?](../docs/ch13.html#fig-slow_modes)**

![Start both coefficients at 0.01. The limiting pairs are (1, 0.2) without a penalty, (0.7, 0) with decay 0.3 and (0.6, 0.2) with coverage γ = 1 and τ = 0.2.](figures/slow_modes.png)

The unpenalized and coverage runs approach the same weak coefficient, 0.2, at different speeds. Decay sends it toward zero. Coverage also shifts the strong target.

<details>
<summary><strong>Check the two limits and the boundary case</strong></summary>

Decay gives $(0.7,0)$ and coverage gives $(0.6,0.2)$. Both bias the stronger mode. Coverage preserves the weaker coefficient here because its target happens to equal $\tau$.

To check the limit, note the sign of $a-bc$. For $a>0$, a positive coefficient approaches $a/b$. For $a\le0$ it approaches zero. At $a=0$ the curve is $c_0/(1+2bc_0t)$, which decays more slowly than any exponential with positive rate.

</details>

In the aligned full-rank model, coverage with $\gamma,\tau>0$ yields $C_\infty=(D+\gamma\tau I)/(1+\gamma)$. Its smallest eigenvalue is at least $\gamma\tau/(1+\gamma)$. Even a direction absent from the teacher gets positive weight. This buys the ability to measure that direction at the cost of bias on the present task. A mode initialized at exactly zero in this diagonal model stays there under **all three** rules.

#### When does a shortcut reduce the gradient?

Suppose a scanner leaves a mark $S$ on an image. The actual target $G$ can be learned from the tissue, but the mark already predicts much of it. In each hospital $e$ take $S,G$ to have mean zero, variance one and correlation $\rho_e$. Average hospitals with nonnegative weights $\omega_e$ summing to one, and write $\bar\rho=\sum_e\omega_e\rho_e$.

Consider a learner that predicts $aS+(1-b)G$. The coefficient $b$ measures how much of the target remains to be learned. This simple model lets us ask what would happen if the scanner coefficient were easy to fit. For each fixed $b$ the residual is $r=aS-bG$. Complete the square to get

$$\sum_e\omega_e\mathbb E_e[r^2]=(a-b\bar\rho)^2+b^2(1-\bar\rho^2).$$

At the best scanner coefficient $a=b\bar\rho$, the gradient of half the mean square with respect to $b$ is $b(1-\bar\rho^2)$. Without the scanner term it would be $b$. When $\bar\rho=0.99$, only $1.99\%$ of this gradient remains. If we refit $a$ continuously to its optimum, reducing $b$ by a given factor takes about 50 times as long. At $\bar\rho=1$ the observed data cannot distinguish the two routes. This time the competing predictor changes the learning signal itself.

#### Can the hospitals disagree usefully?

For two equally weighted hospitals with correlations $+0.995$ and $+0.85$, even changing the weights cannot make the average zero. But look at the slope of the loss in each hospital separately. Set

$$g_e=\frac{\mathbb E_e[Sr]}{\mathbb E_e[S^2]}=a-b\rho_e.$$

When $b$ is large, those slopes disagree. Penalizing the variance of the slopes gives

$$\mathcal J=\tfrac12\sum_e\omega_e\mathbb E_e[r^2]+\tfrac\lambda2\operatorname{Var}_\omega(g_e).$$

The common $a$ drops out of the variance, so the best $a$ is unchanged. The minimum over $a$ becomes $b^2 C_{\mathrm{env}}/2$, with

$$C_{\mathrm{env}}=1-\bar\rho^2+\lambda\operatorname{Var}_\omega(\rho_e).$$

Here $\bar\rho=0.9225$ and the variance is $0.0725^2$. Choosing $\lambda=0.8/0.0725^2$ raises the coefficient from about $0.149$ to $0.949$. If all hospitals have the same correlation, the penalty adds nothing. With nearly equal correlations a large $\lambda$ can amplify estimation noise and require a smaller step size.

For samples, divide $S_i$ by the positive sample second moment of $S$ in its own environment to obtain $P_i$. Then $g_e=n_e^{-1}\sum_{i\in e}P_i r_i$ has derivative one with respect to $a$ in every environment. The penalty cannot favor one value of $a$ merely because sample scales differ. The correlation formula holds exactly for samples centered and standardized within each environment.

**A synthetic test.** In `SHORTCUT-CAP-03B` the learner had to find an unknown unit vector $w_*$ in 24 dimensions, up to sign. Take $X\sim\mathcal N(0,I_{24})$. The clean target is $G=((w_*^\top X)^2-1)/\sqrt2$. We added an independent baseline term and noise to $G$. On each fold we subtracted a baseline prediction fitted on other folds. We fitted the following predictor to the resulting residuals.

$$aS+\frac{(w^\top X)^2-\|w\|^2}{\sqrt2}.$$

We used 3,072 observations at each training correlation above. All three fits started at $a=0$ with the same random $w$ of length $0.04$. The step sizes were $0.8$ for $a$ and $0.10$ for $w$. After 80 updates we compared predictions with the clean $G$ on 12,000 fresh examples where the shortcut correlation was $-0.999$.

| Training objective | Fitted shortcut coefficient $a$ | Mean squared error after the shift |
|---|---:|---:|
| Pooled least squares | 0.9184 | 3.7704 |
| Equal weight per environment | 0.9184 | 3.7704 |
| Equal weight plus agreement | 0.0050 | 0.000132 |

The first two objectives coincide because the samples are already balanced. The agreement fit reached an absolute cosine of $0.99999$ with the true direction. Its error was about 28,500 times smaller in this run. The calculation of $C_{\mathrm{env}}$ explains the incentive in a scalar model. Predicting that error ratio would also require modeling the search for $w_*$ and the training budget.

#### What if the test shares the shortcut?

A register-tracking task asks a model to follow a sequence of assignments and report a final digit. In version 1 of our Qwen3-4B pilot the first printed digit predicted the answer on both the training examples and the reformatted test. We compared a looped model (`G3`) with a nonrecurrent model of equal parameter count (`B3`).

| Test | B3 accuracy | G3 accuracy |
|---|---:|---:|
| Original format, five hops (`confirm_id`) | 100% | 100% |
| New format (`shifted_format`) | 100% | 100% |
| Seven hops (`shifted_depth`, or `ShiftDepth`) | 0% | 0% |

The generator reused variable names cyclically via `vars_used[i % n_vars]`. With fewer hops than variables, the target inherited the first digit. At seven hops the chain reached the same variable again and overwrote it. Both scores fit the shortcut explanation. A different length-dependent error could also fit them.

**Design a test.** The first digit is 3 and a later assignment makes the correct answer 8. Which digit would you change to distinguish copying the first digit from following the assignments?

<details>
<summary><strong>Separate the two predictions</strong></summary>

Change the first digit to 6 while holding the final assignment at 8. A copier changes its answer from 3 to 6. A correct tracker gives 8 both times. Now leave the first digit at 6 and change the final assignment to 2. This second comparison checks that the model follows the final value. Use the same hop count throughout so length cannot distinguish the two tests.

</details>

In the pilot the original score alone could have hidden a shortcut. A failed test also leaves several explanations. Chapter 14 takes a model that has stopped naming digits and asks how much it still knows about them.

<a id="section-sources-and-contributions-for-chapter-13"></a>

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

- [LocalSymmetry / Gnomon (2026), SHORTCUT-CAP-03](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L693-L825). The [experiment code](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/neural_discovery_lab.py#L442-L642) defines the shift, objective and clean target. Case 3B records 3.770439 shifted MSE for both least-squares fits and 0.000132305 for the fit with agreement. The register pilot is a separate project report. The book does not include its run-level records.

---

<a id="chapter-14"></a>

## Chapter 14 · How to Know Whether a Hidden Signal Is Real
### *Reading, changing and testing a model's answers*

> **Badges:** `[PROVED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]` · `[FAILED GATE]`

[Sources and contributions](#sources-and-contributions-for-chapter-14)

<a id="section-the-answer-disappeared-did-the-distinction"></a>

#### The answer disappeared. Did the distinction?

A student writes a 7. Yesterday the network answered **seven**. Today it answers **odd**. If we ask whether the mark was a 1 or a 7, can the network still tell us?

Read the answer the model volunteers. Then keep its hidden state and fit a different reader. Finally, change the input while holding everything else fixed and follow the distinction through every route to the answer. The first experiment measures behavior, the second measures access, and the third can locate a loss.

The experiments in this chapter ask successively more of a hidden state. Choose a test by the claim you want to make.

| Question | Test |
|---|---|
| Can a new reader still name the digit? | [Fit it to the old scores.](#a-handwriting-experiment-with-a-failed-prediction) |
| Will that result hold for a new writer? | [Check which observations are independent.](#checking-the-evidence) |
| Can we teach a new task and protect some old answers? | [Preserve the odds inside a group.](#change-one-answer-and-keep-the-others) |
| Does an intermediate result travel to a different problem? | [Exchange one step of a lookup.](#section-can-we-read-a-decoder-s-intermediate-answer) |
| Can we move one fact without moving another? | [Give the donor a conflicting second fact.](#can-we-change-one-fact) |
| Do the same neurons explain and change a prediction? | [Compare recomputation with replay.](#can-the-same-neurons-explain-and-move-an-answer) |
| Did the model change its choice or just its spelling? | [Score each letter with and without a leading space.](#where-was-the-letter) |

##### Two features and a switch

Let $u,v$ be independent fair signs. The original log-odds are $1.2u+v$. Training now rewards $1.2u$. An encoder that sends $(u,v)$ to a reader with weights $(1.2,0)$ gives the same answer as an encoder that sends $(u,0)$ to a reader with weights $(1.2,1)$. Only the first can answer our old question about $v$.

**Why can training look like pruning?** For a positive target distribution $q$ and positive model probabilities $p$, the excess population log loss of supervised fine-tuning (SFT) is $D_{\mathrm{KL}}(q\Vert p)=\sum_iq_i\log(q_i/p_i)$. An idealized model of reinforcement learning from human feedback (RLHF) uses a positive reference policy $p_0$, reward $r$ and penalty $\beta>0$. Its objective and optimizer on the probability simplex are

$$J(p)=\sum_i p_i r_i-\beta D_{\mathrm{KL}}(p\Vert p_0),\qquad q_i=\frac{p_{0i}e^{r_i/\beta}}{\sum_j p_{0j}e^{r_j/\beta}}.$$

Substitute $\log q_i$ to obtain $J(q)-J(p)=\beta D_{\mathrm{KL}}(p\Vert q)$. Choosing $r_i=\beta\log(q_i/p_{0i})$ makes the unrestricted optima coincide. Notice the order of the arguments in the two divergences.

A relative penalty of $5\beta$ cuts one answer's odds against another by a factor of about 148. An answer can virtually vanish from ordinary samples without any requirement to delete a weight. A reward favoring a rare answer can increase diversity. The comparison holds for distributions over a specified outcome set. Real feedback pipelines add reward estimation, sampling and optimization effects. See [Rafailov et al., equations 4 and 5](https://arxiv.org/abs/2305.18290).

##### A prediction you can test before training

Make the encoder emit $av$ and the reader multiply by $b$. The new log-odds are $1.2u+abv$. Start two copies at $a=b=1$. In one, train the encoder four times more slowly than the reader. In the other, exchange the rates. **At which update will the predictions first differ?**

For simultaneous gradient descent in exact arithmetic, they never do. Write $g=ab$ and let $L$ be either excess loss above, with $\beta=1$. A step of size $h$ gives

$$a^+=a-h\eta_a bL'(g),\qquad b^+=b-h\eta_b aL'(g).$$

Swapping the factors and their rates swaps the next two factors. Induction preserves the product. This compares the two rate schedules within each objective.

The continuous-time limit explains where the signal goes. Both $a^2/\eta_a$ and $b^2/\eta_b$ have derivative $-2abL'(g)$. Their difference $D=a^2/\eta_a-b^2/\eta_b$ stays constant, even as the product changes.

$$\dot g=-(\eta_a b^2+\eta_b a^2)L'(g).$$

Write $\sigma$ for the logistic function. For the supervised loss, each example contributes $v[\sigma(1.2u+gv)-\sigma(1.2u)]$ to $L'(g)$. For the policy loss it contributes $g\sigma'(1.2u+gv)$. Both have the sign of $g$. Starting from 1, the product decreases to zero since a nonzero limit would keep the speed bounded away from zero.

With $(\eta_a,\eta_b)=(1/4,1)$, we have $4a^2-b^2=3$. This rules out $a\to0$. Thus $b\to0$ and the limiting encoder amplitude is $\sqrt{3}/2$. Reverse the rates and the encoder tends to zero. The prediction histories agree, yet the two hidden signals tolerate very different amounts of noise. The invariant describes gradient flow. Finite updates retain the swap symmetry but generally change $D$. This is a scalar application of [layer balance](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html).

<a id="figure-readers"></a>

**[Figure 14.1 · Where did the old answer go?](../docs/ch14.html#fig-readers)**

![Where did the old answer go?](figures/readers.png)

Follow the two gradient flows to g = ab = 0. Both predict log-odds 1.2u. The slower encoder still sends ±√3/2, while the faster encoder sends zero for either sign. Even before the limit, a disturbance of size 0.1 can hide the sign in the second run once its encoder amplitude falls to 0.1.

**How much noise would hide the sign?** A new reader sees $av+\delta$ with $|\delta|\le0.1$. For what positive $a$ can it recover $v$ on every trial?

<details>
<summary><strong>Draw the two possible intervals</strong></summary>

The intervals are $[-a-0.1,-a+0.1]$ and $[a-0.1,a+0.1]$. They are disjoint exactly when $a>0.1$. Then the sign of the observation works. At or below that threshold the observation zero can arise from either input. A noiseless reader still succeeds for every $a>0$.

</details>

##### A handwriting experiment with a failed prediction

We trained a 64-input network with 32 tanh units and ten digit logits. Then we distributed 98% of each training target uniformly over the five digits of the correct parity and the rest over the other five. In the frozen condition we updated only the output layer. To ask what survived, we fitted a fresh linear reader with an intercept to reproduce the old training logits from the adapted hidden states. No test labels entered that fit.

| Method | Parity accuracy | Parity log loss in nats | Raw digit accuracy | Digit accuracy after refit |
|---|---:|---:|---:|---:|
| Original model, group probabilities by parity | 98.91% | 0.030 | 97.82% | No refit |
| Full SFT | 91.29% | 0.207 | 36.35% | 78.64% |
| SFT with frozen hidden layer | 92.46% | 0.199 | 27.05% | 97.82% |

We predicted at least $80\%$ median digit recovery after full tuning. Only two of ten seeds reached it. The old head itself scored $17.76\%$ on the changed hidden states. Refitting recovered much of the gap. The frozen model gave the worst raw digit answers and the best recovery among the adapted models. Ranking hidden damage by the visible answer would have reversed the conclusion.

**What if we only need parity?** Add up the original probabilities of the odd digits. That costs no training. Even smoothing the grouped probabilities toward the prescribed target gave $98.91\%$ parity accuracy and $0.048$ nats. A requirement to hide within-parity preferences would call for a separate output rule, such as distributing each group mass uniformly.

These are medians over ten starts on one shared image split, 1,200 training and 597 test examples. No exact image occurred on both sides. Writer independence was not established. The experiment re-splits [scikit-learn's copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) of the [UCI handwritten digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak. It measures supervised adaptation in a small network. The RLHF discussion above is a mathematical comparison. [Run the experiment and inspect its controls](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

##### What does a failed reader rule out?

For $x\in\{-2,-1,1,2\}$, the state $(1,x^3)$ is invertible in $x$. Fit an affine function of $x^3$ to predict $x$ by least squares. Symmetry gives intercept zero. The slope is $\sum x^4/\sum x^6=34/130$. The minimum **total** squared error is $10-34^2/130=72/65$. A cube-root reader has zero error. Moving the linear reader to an earlier layer that stores $x$ would also solve the task.

To establish erasure of a bit on a finite deterministic domain, we can check that both values produce identical states for every fixed context at a **complete cut**. That means including every route to later computation, even skip connections, cached states and any input the model can read again.

### Checking the evidence

The handwriting test used 597 images. How many different writers produced them? Did any also supply training images? To measure performance on new writers, keep each writer’s images together and give the test its own writers.

#### Are fifteen pairs fifteen trials?

Six independent people give fifteen pair comparisons. Suppose their observed ranks are $(2,1,4,3,5,6)$ against a fixed ascending order. Thirteen pairs agree. At a one-sided 1% cutoff, would you reject random ordering?

<details>
<summary><strong>Count the permutations before choosing a test</strong></summary>

Treating the pairs as independent fair trials would give a binomial tail of $(1+15+105)/2^{15}\approx0.00369$. But each person appears in five pairs. Under a null in which all six ranks are exchangeable, count permutations with at most two inversions instead.

One order has no inversions. Five have one inversion, one for each adjacent swap. For exactly two inversions, build the order by inserting the numbers from smallest to largest. Inserting one number two places back gives four choices, 3 through 6. Inserting two numbers one place back gives $\binom52=10$ choices. Thus there are $1+5+4+10=20$ qualifying orders out of $6!=720$. The one-sided probability is $0.02778$. At 1% the permutation test does not reject.

</details>

There is a related error in splitting data. In `REL-PARENT-06`, each customer was assigned a random sign and each transaction inherited it. A lookup table memorized the sign for every customer seen in training and predicted zero for new customers. Splitting by transaction put $97.54\%$ of test rows in the first category. The squared errors were zero for a known customer and one for a new customer. Their mean was $0.0246$. With all test customers new, it was $1$. The first split answered a different question.

#### What if the explanation is too small?

Let $Z\sim\mathcal N(0,I_d)$ and let the signal be $Y=(\|Z\|^2-d)/\sqrt{2d}$. The $d$ terms in this sum are independent and each has variance $1/d$. Rotating the coordinates leaves the law and the target unchanged. A centered quadratic predictor $Z^\top BZ-\operatorname{tr} B$ with $B$ symmetric of rank $r$ uses just $r$ directions in an eigenbasis of $B$. The remaining $d-r$ contributions are independent of what it sees. Its mean squared error is at least $1-r/d$, attained by keeping the centered contribution of the first $r$ coordinates. Problem 4.4 gives the matrix calculation.

At $d=40$ the best rank-two quadratic can explain only $5\%$ of the signal variance. In `NEURAL-DISTILL-04` the full quadratic fit reached a centered $R^2$ of $0.9974$ on the clean signal after a change of environment. Its rank-two approximation reached $0.0478$. Requiring a short formula before testing the full model would have discarded most of what the model found.

#### What did the software count?

In a GGUF calibration test the log showed 4,096 input tokens in eight windows of 512 tokens each. The scoring program `llama-perplexity` counted 255 predictions per window, giving $8\times255=2{,}040$ positions. The reported top-choice agreements of $88.088\%$ and $89.265\%$ correspond to $1797/2040$ and $1821/2040$. About twenty scores lie in the upper 1% of this sample. For uncertainty, use the independent sampling unit. Eight windows from one document do not give eight independent documents.

A second example involved a three-way intervention in four layers of `Qwen/Qwen3.8-27B` (`EXT-13`). The intended change was about $0.004$ per element at one token. Near 1 the upward spacing of adjacent BF16 values is $0.0078125$. Even with **no perturbation**, the reported norm of the difference between two computations of a $104\times5120$ suffix was $0.677$. A change in reduction order is one possible source of the discrepancy. See [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

Recomputing the measured layers in FP32 while reusing the same BF16 prefix changed the numerical control called `Gate 3` from about $1.34$ to $0.0030$ on `M_9` and $0.0015$ on `M_8`. The reported interaction fell from $1.34$ to $8.3\times10^{-6}$. The BF16 result alone therefore gives no reliable estimate of the interaction. These older calibration and precision examples are project reports. The book does not include the per-run traces. Problem 4.3 lets you check the arithmetic independently.

#### How do we test a feature we searched for?

Suppose we tried hundreds of features to find one that orders pairs correctly. Reusing those pairs for a confidence interval would ignore the search. Instead, split by the unit that must be new at deployment. Use one group for discovery and a separate holdout for confirmation in several environments. Reserve a shifted population for a final utility check. Decide in advance how to form pairs, treat ties and score failures.

During discovery, fit preprocessing with the same care as the predictor. For whitening, estimate a training mean $\hat\mu$ and covariance $\widehat\Sigma$. Transform each input with $\widehat\Sigma^{-1/2}(X-\hat\mu)$ on the supported directions. A covariance eigenvalue of $0.0001$ would multiply deviations by 100. Choose any regularization for small eigenvalues inside the training folds. Leave the mean, scales and selected directions fixed for later data.

A useful statistic asks what two measurements share after accounting for a baseline $B$. Let $Y$ be the target and $A$ the proposed probe. Fit $F(B)$ to predict $Y$ and $H(B)$ to predict $A$. Compute $(Y-F(B))(A-H(B))$ on rows withheld from both fits. Repeating this operation with each fold held out is called *cross-fitting*.

<details>
<summary><strong>Why subtract two fitted means?</strong></summary>

Write $f_0=\mathbb E[Y\mid B]$ and $h_0=\mathbb E[A\mid B]$. Conditional on the fitted functions, use an independent evaluation row. Expand the product after adding and subtracting the true means.

$$\mathbb E[(Y-F)(A-H)]-\mathbb E[(Y-f_0)(A-h_0)]=\mathbb E[(F-f_0)(H-h_0)].$$

The two cross terms vanish because each true residual has conditional mean zero given $B$. By Cauchy–Schwarz the absolute bias is at most $\|F-f_0\|_2\|H-h_0\|_2$. Both errors enter as a product. Cross-fitting addresses dependence on the fitted means. It does not create independent writers or hospitals.

</details>

Before looking at confirmation outcomes, freeze the candidates, including any full models whose simpler approximations might fail. Conditional on discovery, the confirmation tests now address a fixed list. Allocate the error budget across the claims you will test on these new data.

The project uses four checks, called Gates I through IV. They concern predictive evidence. The numerical control in the BF16 example is a separate test.

| Check | Question | What to compare |
|---|---|---|
| I. Novelty | Can the candidate distinguish cases the baseline treats alike? | Pair cases with equal $B$. Any common term $f_0(B)$ cancels in the difference. |
| II. Concordance | Does the candidate point the right way? | Compare signs of predicted and observed differences. Require the adjusted lower confidence bound on agreement to exceed one half. |
| III. Stability | Does the result travel across the confirmation environments? | Compare the direction of the effect in each environment under a prespecified rule. |
| IV. Shifted utility | Is the improvement large enough to use? | Apply the fixed utility rule to an untouched shifted population. |

For independent Bernoulli trials with a common success probability, Gate II can use a one-sided Clopper–Pearson limit. With $Q$ candidates and one such claim per candidate, a simple Bonferroni rule uses tail probability $\alpha/Q$ to keep the chance of any false rejection at most $\alpha$. For overlapping pairs use an analysis justified by the sampling design, such as the rank permutation test above.

When comparing two predictors on the same independent examples, report wins, losses and ties. A sign test uses the direction of each nonzero difference. A Wilcoxon signed-rank test also uses the ranks of the absolute differences and assumes symmetry under its usual null. Name the test so a reader can reconstruct the comparison. Once results have suggested a change, use fresh data to confirm it.

**Can a prediction point the right way and still make things worse?** Suppose the observed difference is $+1$. A baseline predicts zero. A new model predicts $+3$. The new model gets the sign right but doubles the absolute error. A rule that rewards smaller error would count this as a loss.

For the quadratic experiment, compare the lower confidence limits for agreement in each confirmation environment with the interval for utility after the shift. The project used a threshold of $0.50$ for the utility lower limit.

| Candidate | Agreement, environment 1 | Agreement, environment 2 | Shifted utility interval |
|---|---:|---:|---:|
| Full quadratic | 0.9352 | 0.9396 | $[0.8774,0.9085]$ |
| Rank two | 0.5439 | 0.5352 | $[0.4950,0.5453]$ |

The full model passed all four checks. The rank-two model passed the first three. Its utility interval straddles $0.50$, so the shifted test leaves open whether the model helps.

The project report lists 51 of 51 exact checks passed and 46 of 46 empirical predictions met. Its 37 candidates in three environments had three metrics with two endpoints each, $37\times3\times3\times2=666$ Clopper–Pearson bounds. At a tail allocation of $0.00005$ per valid endpoint, the chance of missing coverage on any endpoint is at most $0.0333$ by the union bound. None of the 18 null candidates passed all four checks. Those 18 outcomes describe these simulations. They cannot certify a general false-positive rate.

### Change one answer and keep the others

Suppose your handwriting model must now answer a question about the paper. **Did the writer use a lot of ink?** You still want to ask if a mark looks more like a 1 or a 7.

With room for a second output we could keep the original digit reader. Suppose we have to reuse its ten outputs. Let their total probability on odd digits mean *high ink*. Within the odd group, keep the old odds of 1 against 7, 1 against 9, and every other pair. Do the same within the even group. Which comparisons have we given up?

##### What one extra number buys

Let $b_i>0$ be the original probability of answer $i$. Split answers into disjoint groups $g$, with old masses $B_g=\sum_{i\in g}b_i$. Give a new reader the job of predicting positive group masses $s_g$ summing to one. Leave the old conditional reader frozen. Return

$$p_i=s_g\,b_i/B_g,\qquad i\in g.$$

Dividing two entries cancels the new reader. Conversely, preserving every pair of odds in a group forces the probabilities to be proportional to the original ones, and their sum fixes the factor. This is the unique solution. It is a neural implementation of [Jeffrey conditioning](https://www.cambridge.org/core/books/abs/probability-and-the-art-of-judgment/conditioning-kinematics-and-exchangeability-1988/E06836F98796C52E0F49B0CB20868840). In logits, subtract the old group log-sum-exp and add $\log s_g$. Protect the whole path producing the old conditional scores. Freezing its last matrix while changing its input can still change the odds.

**Try four probabilities.** Start with $(0.54,0.06,0.36,0.04)$, grouped in consecutive pairs. Both winners have odds of nine to one. Give the first group mass $0.2$ and the second $0.8$. Will the old overall winner survive?

<details>
<summary><strong>Calculate the new probabilities</strong></summary>

The two conditional distributions are both $(0.9,0.1)$. The new probabilities are $(0.18,0.02,0.72,0.08)$. Both within-group winners survive, but the third answer replaces the first as the overall winner.

</details>

**Can you recover the original digit?** With the new ten probabilities alone, the old odd mass could have been 0.1 or 0.9. Either choice gives the same output if the two old conditional distributions and new gate are held fixed. Saving the old odd mass $B$ resolves that ambiguity. Divide each new group by its sum and multiply by $B$ or $1-B$. You recover the entire original distribution without knowing the true parity. This costs one real scalar per example for two groups, or you can recompute it if the old path remains available. Ten new probabilities plus one saved number take the same eleven slots as keeping the old ten probabilities and a separate ink output. Near zero, preserve log probabilities before rounding. A rounded zero can destroy this inverse.

##### Which part does training reward?

For a gold answer $i$ in group $g$, the log loss splits exactly.

$$-\log p_i=-\log s_g-\log p(i\mid g).$$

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

We predicted at least 75% ink accuracy and a gap of at most three percentage points behind full tuning. We met only the second condition, so the joint prediction failed. Adding a learned shift to the original odd logits also protected every conditional winner, but scored only 46.57% on ink. That reader had to work against the old parity odds.

**Follow-up after the miss.** We kept the gate training schedule and changed which features it could read. Centering uses training means only.

| Gate input | Ink accuracy |
|---|---:|
| Centered hidden units, 32 inputs | 63.74% |
| Same units duplicated, 64 inputs | 63.82% |
| Fixed random projection of centered pixels, 32 inputs | 88.44% |
| Scaled pixels without centering, 64 inputs | 70.18% |
| Centered pixels, 64 inputs | 98.49% |

Compare the last two rows. With a bias, subtracting a fixed mean changes neither the available affine functions nor the information in the pixels. The jump from 70.18% to 98.49% shows how much fitting can depend on coordinates under a fixed training budget. A poor result from a reader alone cannot certify erasure.

The original hidden gate reached 63.65% after ten times as many steps. Its 150-step score of 61.81% exceeded the median 52.44% expected if we shuffled ink labels within each true digit on the test set. A gate given just the standardized pixel sum reached 100%. On the follow-up fits, saving one old group mass restored every original digit decision. The largest absolute probability error was below $10^{-14}$.

The centered pixel reader has direct access to the measurements that define the label. The raw and centered pixel fits do not depend on the digit initialization, so each counts as a single fit. These follow-ups reuse one split. They leave open whether another reader could recover the ink level from the hidden units. [Reproduce the experiment](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/conditional_digits.py).

<a id="section-how-much-loss-buys-a-change-of-rank"></a>

#### How much loss buys a change of rank?

Return to $q=(0.54,0.06,0.36,0.04)$ in consecutive pairs. Each winner has odds of nine to one. **Which winner is cheaper to dislodge?** The second. The same conditional gap is easier to overturn in a group with less mass. We can calculate exactly how much easier.

Here $q$ is any positive comparison distribution on a finite answer set, and $p$ is the new distribution. Write $D$ for KL divergence in nats. To translate the calculation into excess training loss, use the supervised target for $q$ in $D(q\Vert p)$, or the optimal tilted policy for $q$ in $\beta D(p\Vert q)$. Using the old model for $q$ instead measures change from that model.

For one group and one rival, the forward calculation is the mode-estimation boundary in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Here we ask how far several ranks can move at once, and in either direction of KL.

<a id="theorem-14-1"></a>

> **Theorem 14.1 · The cost of losing a rank.** Select disjoint groups of answers. In each selected group, let $a$ be its unique winner under $q$. Specify how many other entries $k$ must reach or exceed $p_a$, with $1\le k<|g|$. The value of $k$ can differ by group. Minimize over positive distributions satisfying all these demands.
>
> Sort each group's rivals from largest to smallest under $q$. Pool the winner with rival $k$. Visit rivals $k-1,k-2,\ldots,1$ in that order. Add a rival if its original probability lies below the current pool mean, recompute the mean and continue. Otherwise stop. Compute the pools separately for the two directions.
>
> For $D(q\Vert p)$ use the arithmetic mean $A_C$ in each pool $C$. For $D(p\Vert q)$ use the geometric mean $H_C$. The exact minima are
>
> $$\min_p D(q\Vert p)=\sum_C\sum_{i\in C}q_i\log(q_i/A_C),$$
> $$\min_p D(p\Vert q)=-\log Z,$$
> where $Z$ replaces each pool’s original mass by its size times its geometric mean,
> $$Z=1-\sum_C\left(\sum_{i\in C}q_i-|C|H_C\right).$$
>
> Replace each pooled entry by its mean and leave every other entry alone. In the geometric case divide **all** entries by the same $Z$. These distributions attain the bounds.

**First place.** With $k=1$ only the winner $a$ and runner-up $b$ enter the pool. In the first group of our four-answer example the arithmetic solution replaces $(0.54,0.06)$ by $(0.30,0.30)$. Its forward cost is $0.54\log(1.8)+0.06\log(0.2)\approx0.221$ nats. The second group costs only $0.147$ nats. Losing both strict leads costs the sum, about $0.368$ nats.

In the reverse direction the contribution of a pair to $1-Z$ is $(\sqrt{q_a}-\sqrt{q_b})^2$. In the opening example these contributions are 0.24 and 0.16. For both winners to lose their strict lead costs at least $-\log(0.60)\approx0.511$ nats in the reverse direction. Adding two separately normalized costs would give the wrong answer. [Chapter 17](#section-when-can-a-lower-kl-hide-a-wrong-answer) uses the forward case to explain how a model with better average fidelity can lose multiple-choice accuracy.

**A budget for lost winners.** To lose a strict lead in at least $m$ groups, choose the $m$ cheapest arithmetic costs in the forward direction. In the reverse direction choose the $m$ smallest deficits, add them, subtract from one and take the negative logarithm. This works because every group contributes a nonnegative amount and the final function increases with the total deficit. The two directions need not select the same groups.

**Try a deeper rank.** For $q=(9,4,1)/14$, require both rivals to catch the winner. The arithmetic mean of 9 and 1 is 5, so 4 joins the pool. The optimum is uniform. The geometric mean is 3, so 4 stays outside. Normalizing gives $(3,4,3)/10$. The first answer ties for last. If both rivals must strictly beat it, move an arbitrarily small mass from the first to the last. The same cost is then an infimum.

<details>
<summary><strong>Why the recipe is optimal</strong></summary>


**Proof of Theorem 14.1.**

**Choose the rivals.** If $q_i\ge q_j$ for two rivals but $p_i<p_j$, exchange their new probabilities. The forward loss falls by $(q_i-q_j)\log(p_j/p_i)$ and the reverse loss by $(p_j-p_i)\log(q_i/q_j)$. Both are nonnegative. This rearrangement leaves the number catching the winner unchanged. Thus it suffices to impose $p_i\ge p_a$ on the first $k$ rivals.

**Check feasibility.** Work with $q_i$ for the arithmetic calculation and $\log q_i$ for the geometric one. Each newly admitted rival lies below the old mean but at least as high as the previously admitted rivals. The new mean stays above them all. On stopping, the remaining required rivals are already at or above the mean. Rescaling everything by the same positive number preserves all comparisons.

**Check optimality.** Call the constructed distribution $p^*$. Both objectives are convex in $p$ since their second derivatives along coordinate $i$ are $q_i/p_i^2$ and $1/p_i$. It is enough to show that the gradient at $p^*$ has nonnegative dot product with $p-p^*$ for every feasible $p$ with the chosen rivals. We may subtract any constant from all gradient entries since both distributions sum to one.

Subtract $-1$ for the forward direction and $1-\log Z$ for the reverse. Outside the pools the remaining weights vanish. Inside each pool they are $w_i=1-q_i/A_C$ or $w_i=\log(H_C/q_i)$. They sum to zero and are nonnegative on the pooled rivals. Since $p^*$ ties everyone in that pool,

$$\sum_{i\in C}w_i(p_i-p_i^*)=\sum_{i\in C\setminus\{a\}}w_i(p_i-p_a)\ge0.$$

This proves optimality. Substitution gives the forward sum directly. For the reverse loss the log ratios in each pool have a common $-\log Z$ term and a remainder with zero sum weighted by equal fitted probabilities. Only $-\log Z$ survives. $\square$

**What if we already measured the group masses?** Include unselected groups in the partition and keep their entries unchanged before normalization. Let $Q$ be the group masses under $q$, and let $W$ be the group masses of the normalized geometric solution. If the measured positive group masses $s$ are required, add $D(Q\Vert s)$ to the forward minimum or $D(s\Vert W)$ to the reverse minimum. Rescale the corresponding optimizer group by group to have masses $s$. Within each group the same inequalities hold and the gradient only needs to be checked against changes summing to zero there. Equivalently, split KL into its group term and its conditional terms as in the log-loss calculation above.


</details>

These are sharp bounds for one unrestricted distribution. A network sharing parameters across prompts can pay more. An average loss over prompts cannot certify every prompt separately. Ties count here even when a program would return the old answer by its tie rule.

The pooling argument is related to [order-restricted estimation](https://doi.org/10.1080/01621459.1972.10481216). For one group covering all labels and $k=1$, compare the order-one limit of the Rényi bound in [Li et al., Lemma 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/335cd1b90bfa4ee70b39d08a4ae0cf2d-Paper.pdf). [Try both directions on your own distribution](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/rank_cost.py).

#### Does the model prefer the answer or its seat?

Ask for $2+3$. The options are 4, 5 and 6. The first set of scores is $(6,-4,-2)$, so **4 wins**. Move the first option to the end. Now the scores for 5, 6 and 4 are $(8,-8,0)$, so **5 wins**. The first position won both times.

Put the second scores back in the original **answer** order before comparing anything. We get $x=(6,-4,-2)$ and $y=(0,8,-8)$. Their average $(3,2,-5)$ still selects 4. We have a second measurement. What exactly did it reveal?

The identification step is a [connected block design](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4). Remove the mean from each presentation and join every answer to each position it occupies. A cyclic shift makes one connected cycle. The question we pursue is how much error reaches a specified pair of answers.

<a id="theorem-14-2"></a>

> **Theorem 14.2 · Two orders and the price of noise.** Index $k\ge 2$ choices around a circle. Suppose the score is a content value $f_i$ plus a position effect $b_j$ plus a constant shared by that presentation. Score once in the original order and once with choice $i$ moved to position $i-1$ modulo $k$. Two such passes determine every difference $f_i-f_j$.
>
> If each of the $2k$ reported scores has an arbitrary error of magnitude at most $\varepsilon$, the reconstruction below has sharp worst-case error
>
> $$\left|\widehat{f_i-f_j}-(f_i-f_j)\right| \le \frac{4h(k-h)}{k}\,\varepsilon, \qquad h=(i-j)\bmod k.$$
>
> This is a bound for a specified pair. The errors attaining it may differ from pair to pair.

**Do it by hand.** Subtract the two score rows in answer order. Remove the mean of that difference. What remains is $d_i=b_i-b_{i-1}$. Choose an arbitrary starting value for $b_0$, add $d_1,d_2,\ldots$ in sequence and subtract the reconstructed effects from $x$. Center the result to remove the arbitrary constant.

Here $d=(6,-12,6)$. Starting at zero gives $(0,-12,-6)$ for the position effects. Subtracting those from $x$ gives $(6,8,4)$. Centering gives **$(0,2,-2)$**, so **5 wins**. No answer key was used to compute that ranking.

<details>
<summary><strong>Why a single cycle works and how large the error can be</strong></summary>


**Proof of Theorem 14.2.** In original answer order, $x_i=f_i+b_i+c$ and $y_i=f_i+b_{i-1}+c'$. The cyclic differences of $b$ sum to zero. Hence the mean of $x-y$ is $c-c'$, and the centered differences recover $b$ up to one constant. A permutation with several cycles leaves one free constant per cycle. In that case cross-cycle comparisons require further information.

Walk from $j$ to $i$ in the positive direction. Let $I$ contain the $h$ indices visited after leaving $j$, including $i$. The estimate is

$$x_i-x_j-\sum_{r\in I}(x_r-y_r)+\frac{h}{k}\sum_r(x_r-y_r).$$

In the $x$ row, the coefficient is $-1+h/k$ on the $h$ indices obtained by replacing $i$ with $j$ in $I$, and $h/k$ elsewhere. In the $y$ row it is $1-h/k$ on $I$ and $-h/k$ elsewhere. Each row has absolute coefficient sum $2h(k-h)/k$. Multiply their sum by $\varepsilon$. Giving every error the sign of its coefficient and magnitude $\varepsilon$ attains equality.


</details>

**How to use the bound.** With four options, the score difference between opposite seats can move by $4\varepsilon$. If a recovered winner leads each rival by more than its respective bound, that winner survives every allowed perturbation. If you lack a defensible error bound, collect another order. Any two observed rows admit an exact fit with this single cycle. Fitting them perfectly supplies no evidence for additivity. For $k\ge3$, predict the centered scores for an unused permutation and measure the discrepancy. With only two options every order is already used. A separate test is then essential. Related work on selection bias includes [Zheng and colleagues' PriDe](https://arxiv.org/abs/2309.03882).

##### When reward encourages a position effect

[Zeng et al., §4.1.2](https://openreview.net/notes/edits/attachment?id=VJ78wIm5pm&name=pdf) use this binary cancellation in pairwise ranking. For two options, write the logit advantage of the correct answer in the two orders as $s+b$ and $s-b$. A strict win in both requires $s>|b|$. An order-averaged win requires only $s>0$. A change from $(s,b)=(1,2)$ to $(1,0)$ repairs the first measure while leaving the second unchanged.

Let $p$ and $q$ be the two probabilities of choosing correctly, obtained by applying the logistic function to these margins. For two independent choices use the reward

$$R_w=(1-w)(p+q)/2+wpq,\qquad 0\le w\le 1$$

in expectation. Here $w$ is the share of reward placed on the pair. The first term pays for each success. The second pays for getting both right. With $t=e^s$ and $D=1+2t\cosh b+t^2$, substitution gives $R_w=((1-w)t\cosh b+t^2)/D$. Differentiating at fixed $s$ gives

$$\frac{\partial R_w}{\partial b} =\frac{t\sinh b}{D^2}\left[(1-w)-(1+w)t^2\right].$$

If the content margin is negative, the ordinary mean reward can rise as the model leans harder on a position. It rescues one of two likely mistakes. Giving half the weight to joint success moves the threshold from $0$ to $-\log(3)/2$. Below that new threshold the incentive still exists. Pure joint reward favors smaller $|b|$ for every finite margin and nonzero $b$.

This derivative isolates one reward term with the content margin held fixed. A KL penalty and shared network weights can change the training direction. Even a large increase in strict wins cannot establish that the network learned mathematics or pruned neurons. Record both margins, then test on new problems in a different format. [Run the arithmetic](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/cyclic_readout.py).

<a id="section-can-we-read-a-decoder-s-intermediate-answer"></a>

### Can we read a decoder's intermediate answer?

Start with D and look it up twice. The first table sends D to E. The second sends E to C. You ask the model only for the final answer. **Did it use E?**

Make four versions of the problem. In the other first table D goes to F. The second table can change too. Here is the first group in our test set.

| First lookup | Second table 0 | Second table 1 |
|---|---|---|
| D becomes E | G | C |
| D becomes F | D | F |

[Try the recorded decoder swaps](../docs/labs/decoder-bridge.html) for all 64 groups.

Use the top right problem as the recipient and the bottom left as the donor. Move the donor's proposed intermediate state into the recipient. If the state carries F and the recipient still runs its own second lookup, the new answer is **F**. Copying the donor's answer gives D. Keeping the original gives C. Mixing the tables the other way gives G.

This is an interchange intervention. A decoder-only transformer can revisit earlier tokens through attention. The residual vector at the last position is one possible carrier. The earlier keys and values are another. Patching that vector tests a particular route through the network. A successful linear probe by itself would only establish that a reader could extract information.

##### An attention head with a testable job

Give the decoder two marked table spans. In span $t$, retain the contextual key $h_i$ at every occurrence of a letter, including both sides of every arrow. Let $v_i$ be the visible letter there. Learn one query $w_s$ for each possible input letter $s$. Use the same queries in every span.

$$P_t(s,y)=\sum_{i:v_i=y}\frac{\exp(w_s^\top h_i)}{\sum_{j\text{ in span }t}\exp(w_s^\top h_j)}.$$

Both sums run over eligible letter positions in that span. Starting from a one-hot row $e_x$, predict with $e_x P_1 P_2$. The intermediate row $e_x P_1$ is available for inspection, substitution or reuse. The input $x$ enters this head only after the tables have been encoded. The second table's keys may still contain information about the first table because the encoder is causal.

For a fixed start, swap two first-table keys while the visible letters $u,v$ stay in their original slots. Their attention weights $a,b$ trade places. The change in the final distribution is exactly

$$(a-b)\big(P_2(v,\cdot)-P_2(u,\cdot)\big).$$

This separates two reasons an intervention can fail. The first reader may give both slots the same weight. The next reader may give both letters the same consequence. Test the two factors separately.

##### How much room does the message need?

Fix the tables. Suppose every one of $n$ starts has a different correct destination. Number the destinations by their correct starts. A message with $r$ possible symbols has an encoder $H$ with $n$ rows and $r$ columns and a reader $R$ with $r$ rows and $n$ columns. Each row is a probability distribution. All dependence on the start must go through the message.

<a id="theorem-14-3"></a>

> **Theorem 14.3 · A nearly exact finite message.** With uniform starts the mean correct probability is at most $\min(1,r/n)$. Suppose $r=n$ and every diagonal entry of $HR$ is at least $1-\varepsilon$, with $0\le\varepsilon<1/2$. There is a permutation $\pi$ of the symbols such that, for every $i$,
>
> $$R_{\pi(i),i}\ge1-\varepsilon,\qquad H_{i,\pi(i)}\ge1-\frac{\varepsilon}{1-\varepsilon}.$$
>
> The encoder bound is sharp for every $n\ge2$.

<details>
<summary><strong>Why near-perfect answers force a code</strong></summary>

Summing over starts gives $\sum_i (HR)_{ii}=\sum_m\sum_i H_{im}R_{mi}\le\sum_m\sum_i R_{mi}=r$. For the second assertion each diagonal entry is a weighted average of a column of $R$. Choose a row $\pi(i)$ attaining at least $1-\varepsilon$. A probability row cannot put more than half its mass on two different answers. The chosen rows are therefore distinct and exhaust all $n$ symbols.

Every other row puts at most $\varepsilon$ on answer $i$. Thus $1-\varepsilon\le H_{i,\pi(i)}+(1-H_{i,\pi(i)})\varepsilon$. Rearranging proves the claim.

For sharpness put $a=\varepsilon/(1-\varepsilon)$ and use

$$H=\begin{pmatrix}1-a&a\\0&1\end{pmatrix},\qquad R=\begin{pmatrix}1&0\\\varepsilon&1-\varepsilon\end{pmatrix}.$$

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

The learned head had 197 more correct answers than the same-context two-step completion, a difference of 77.0 percentage points. Its paired 95% bootstrap interval was 71.5 to 82.4 points. Against the separate-chat control in a follow-up, the difference was 30.9 points (23.4 to 38.7). These intervals condition on one fitted head. Only the learned readers received task training. A parser is the simplest solution for clean tables.

**Did the native state transfer?** We selected block 30 from five candidates on 32 separate groups. A last-position transplant produced the desired crossed answer on 40 of 256 prompts, below our planned $60\%$ threshold. Replaying the unchanged state through the cache changed six predictions. Repeating the experiment with identical full-forward shapes reproduced every unpatched prediction and still gave 40 crossed answers.

How many of those 40 were actual changes? Keep the crossed target fixed and count both directions of change in the full-forward comparison.

| Before the transplant | Target after | Other answer after | Total |
|---|---:|---:|---:|
| Crossed target | 23 | 7 | 30 |
| Other answer | 17 | 209 | 226 |
| Total | 40 | 216 | 256 |

The intervention gained 17 matches and lost seven. Counting final matches alone would include 23 that were already there. The corresponding single-prompt chat intervention gave 39 crossed answers. With so few correct original pairs, these results give little evidence about how successful native computations work.

**Did the designed state transfer?** All 256 crossed answers were correct. Exchanging the relevant first-table key with the key at the next letter's output slot redirected all 256 answers as predicted. An irrelevant exchange preserved all 256.

Across all eight starts in each of the 256 fixed contexts, the reported smallest probability of the correct final answer was about $0.9482$. Theorem 14.3 then puts the lower bound on internal symbol mass near $1-0.0518/0.9482\approx0.9454$. The lab displays the conservative value $0.9453$. We checked the symbols against the actual intermediate letters. They agreed in all 2,048 cases.

In a separate test, we took the encoder’s top letter and merged adjacent pairs of letters into four symbols. The reader also chose its top answer. The rows of $H$ and $R$ now contain only zeros and ones, so the mean correct probability in Theorem 14.3 is exactly the fraction of correct choices. We got 1,024 of 2,048, attaining the $r/n=4/8$ ceiling.

**What broke?** The same head solved 64 of 64 four-map trials. On a follow-up it solved 62 of 64 handoffs written as “A handed the parcel to B” and only 7 when the same events were written as “B received the parcel from A.” Transposing each table and normalizing its rows restored 56 of 64 when told the orientation. The key at a token can encode earlier words. If a destination comes first, its key cannot yet see the source that follows.

**Can examples tell us the direction?** In a fresh test we allowed each of the two rounds to run either way. We chose among the four possibilities by the likelihood of the final answers on three demonstrations. The fourth example used fresh tables with the same language convention. With “handed” and “received,” the score rose from 47 to 117 out of 128. With “sent” and “got,” it rose from 49 to 116 out of 128. This repair uses more examples and assumes the orientation stays fixed within each episode.

[Inspect the study, controls and checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge). This pilot tests a structured readout on generated tasks. It leaves open whether a model can learn the spans, alphabet and order from ordinary prose.

<a id="section-can-we-change-one-fact"></a>

#### Can we change one fact?

Take two lines of text.

> Box 1: A
>
> Box 2: A

The donor says B in both boxes. We want its **first** letter and the original **second** letter. A clean prompt containing B and A gets three answers right on our frozen decoder. Box 1 contains B. Box 2 contains A. The letters differ.

Can we make the decoder answer the same way by copying positions of its memory? In 32 of the 128 possible edits it reported **B** for Box 1 and **A** for Box 2. In all 128 it said **Yes** when asked if the letters matched.

[Try every edit in the two-box lab.](../docs/labs/two-boxes.html) Start with the newline selected. Each question begins from the same edited memory, so the model never sees its answers to the other two questions.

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

Could a better choice of positions rescue every pair? In the second complete grid, we advanced **both** donor letters by one and tried every subset again. Eight of 16 pairs had no successful subset, even if an oracle could choose a different one for every pair. Copying just the newline recovered both letters on all 16 pairs. The joint shift preserves equality, so every edit gave the original comparison. Why exactly eight failures? Mark the pairs for which changing the first letter ought to change the comparison.

<a id="figure-box_grid"></a>

**[Figure 14.2 · Which comparisons must change?](../docs/ch14.html#fig-box_grid)**

![Fix the second letter and advance only the first, with D followed by A. Four pairs lose equality and four gain it. The two sets never overlap.](figures/box_grid.png)

Advancing both donor letters preserves equality. The recorded decoder kept its old comparison on all 16 pairs, so no combination of switches could solve the eight marked cells.

Write the original letters as $a,b$ and the new first letter as $c$. The target flips the comparison in four cases with $a=b$ and four with $c=b$. These sets are disjoint because $a\ne c$. Comparing the reported letters outside the decoder repairs all eight failures for the newline edit.

Across the two grids, a short rule reproduces every top choice. Let $a,b$ be the original letters, $c,d$ the donor letters, $u$ the newline switch and $v$ the last-position switch. The first choice selects $a$ or $c$ by $u$. The second selects $b$ or $d$ by $v$. The comparison selects “$a=b$” or “$c=d$” by $v$. Check that against [all 12,288 recorded choices](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). How far does this rule travel? The four failures of mask 3 to preserve the second letter in the matched confirmation all occurred in the reverse order. The rule describes these two grids of choices only.

The distinction matters when we design a network. If we transfer a fact, which derived answers must we recompute? [Chapter 15](#section-which-facts-can-we-move-separately) turns this question into a rank calculation for a specified class of linear edits.

#### What does the signal carry?

The first notebook says *A is red, B is blue*. We ask for A. The second says *A is gold, B is green*. We ask for B. We take a small part of the second computation and give it to the first.

**Which color would you predict if only the address moved?** Write down an answer before changing the table.

| What the edit replaces | Table used | Address used | Predicted color |
|---|---|---|---|
| Nothing | First | A | Red |
| Address | First | B | Blue |
| Table | Second | A | Gold |
| Both | Second | B | Green |

A blue response fits moving the address. A green response has two explanations even here. Copying just the chosen answer would give the same color as replacing the table and address together. We need a further question to tell them apart.

Goodfire's Shilov and colleagues found seven neurons involved in copying. They measured the effect of keeping subsets of those neurons. That gives us a particular group to try. We used these four predictions on a different model. Testing this particular Llama group remains open. In a real model compare each edit with all four ordinary runs. If the model gives two ordinary runs the same distribution, that example cannot separate those two explanations.

Try an earlier cut too. Store the edited notebook **before** revealing the question. Ask for A, for B and for an unrelated fact in separate continuations from that same state. A faithful edit must give the right changes and leave the right things alone. Ma and colleagues already use later questions to find reusable interfaces. We will use the set of questions to ask when the evidence forces a particular conclusion.

##### How many questions separate the explanations?

For each proposed explanation, write one row of predicted answers to the available questions. A **separating question** for two rows is a column where they differ. Mark those columns for each pair of rows. The smallest fixed set of questions that hits every marked set is called a minimum hitting set. If up to $t$ answers can be wrong, every pair must differ in at least $2t+1$ chosen columns. Otherwise one can split their differing columns into two groups of size at most $t$, leaving a possible observation within $t$ errors of either row. In the other direction the triangle inequality rules this out. This is [Theorem 5.1](#chapter-5) with questions as measurements. If up to $s$ chosen answers can also be missing, require $2t+s+1$ differences.

[Try four questions in the switchboard lab.](../docs/labs/probes.html) Imagine two switches in series. Each permutes three tracks numbered 0, 1 and 2. Call the permutations $A$ and $B$. We control the starting track $s$ and can insert a bridge $b$ between the switches. We see only the final track $B b A(s)$.

| Bridge | Start | Distinct answer lists so far |
|---|---:|---:|
| Straight | 0 | 3 |
| Straight | 1 | 6 |
| Swap 0 and 1 | 0 | 18 |
| Swap 1 and 2 | 1 | 36 |

The first two answers determine the whole permutation $Q=BA$. For each remaining answer, apply $Q^{-1}$ to the track we saw. That tells us what $A^{-1}bA$ does at one point. A swap of two out of three tracks is determined by its action on a single point, even when that point stays still. The fixed point of the first conjugated swap is the track that $A$ sends to 2. The fixed point of the second is the track it sends to 0. The third track is forced. Now $B=QA^{-1}$. Three questions could never distinguish 36 pairs because $3^3=27$.

##### What makes a code travel?

Put six switches on a ring. Each performs one of the six permutations of three tracks. A writer sees every switch and stores one of six symbols at each site. Only afterwards do we choose two neighbors, in order, to play the roles of $A$ and $B$. A single reader gets their two symbols and must give the four answers from the table above. We call this ordered list the *transcript*. No switch names, positions, original input or other memory reach it. Could the writer and reader agree on a private convention for each pair of neighbors?

<a id="theorem-14-4"></a>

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

The strict inequality matters. Use correct codes and change the reader's answer at exactly one input to a transcript it already gives elsewhere. The error is $1/n^2$. A full transformer can also escape the theorem by reading a position, another cache slot or a real number carrying more than $n$ possible values.

**A prediction on new data.** On the six-switch ring, sample a random neighbor in either direction, independently of the stored values. For the path in the theorem keep walking in the same direction. Once the reader is identified, mark the switches with incorrect codes. A pair fails precisely when it touches a mark. On *any* new distribution of worlds, the error on uniform pairs two steps apart is at most $4/3$ times the error on uniform neighbors **on those same worlds**.

<details>
<summary><strong>Counting pairs touched by a mark</strong></summary>

For $0<k<6$ marks in $t$ circular runs there are $k+t$ failed neighbor edges. At distance two at most $\min(2k,6)$ edges fail. This gives the claim for $k=1,2,4,5$ and for $k=3$ with at least two runs. Three consecutive marks contain a distance-two edge, so at most five such edges fail, against four neighbor failures. Zero and six are immediate. Two adjacent marks attain the factor $4/3$. Both orientations double every count. Average the pointwise bound over worlds.

</details>

What if we train with just one partner per switch? For each matched pair, exchange the symbols if both belong to a fixed set of two symbols. The reader undoes the same exchange. Every familiar pair is correct. For independent uniform values a local label is right $17/18$ of the time. Yet take two switches from different pairs whose true values are the two distinct special symbols. The reader can succeed only if **both** old partners supplied the opposite special value. That happens with probability $1/36$.

##### What can no question settle?

Here are two different circuits that agree on every question. For ordinary examples let $U=T=V=a$ with $a$ a sign. A question supplies a second sign $q$. Each circuit has a branch $D$ that is always zero in ordinary use.

$$D_A=U-V,\quad Y_A=q(T+D_A),\qquad D_B=T-V,\quad Y_B=q(U+D_B).$$

Even if we replace any or all of the three stored signs, both answers equal $q(T+U-V)$. No adaptive sequence of replacements and questions at this cut can identify the circuit. Equal histories give the same next observation by substitution. With equal prior odds a forced guess is right half the time.

Now flip $U$, hold the **internal branch** $D$ at zero and ask with $q=1$. Circuit A gives $a$. Circuit B gives $-a$. We gained access to one more place to intervene. The question became answerable.

This separates three claims a feature description can blur. We can read a fact, use an edit to change an answer, or show which route an ordinary computation takes. Each needs its own evidence. The [twelve probes and their controls](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Probes.md) include a harder version where every small set of coordinates even has the right distribution after the misleading edit.

### Can the same neurons explain and move an answer?

The prompt lists O and M. We ask for entry 2. The model answers M. A second prompt lists H and N and asks for entry 1. The same model answers H. If a group of neurons explains the M, what happens when we give it the values it had while answering H?

**It still answers M.** The group consisted of 66 neurons across layers 21 through 28 in Qwen3-4B. At the last prompt position we tried three edits, leaving the rest of the model running. The table shows $D_{\mathrm{KL}}(p_{\mathrm{original}}\Vert p_{\mathrm{edited}})$ over the full vocabulary. Smaller values mean a closer match.

| What ran inside those layers | KL in nats | Required by the community test |
|---|---:|---:|
| Everything except the 66 neurons | 1.139 | At least 0.7 |
| Only the 66 MLP neurons, each computing its new value | 0.019 | At most 0.2 |
| No MLP neurons | 9.317 | At least 0.7 |

Now silence the same surrounding neurons but force all 66 survivors to the **original M run's own recorded values**. KL jumps to 1.031. Even the top token changes. We had allowed the later neurons to respond to the earlier edits. Playing back a recording took that freedom away. When we leave the surrounding neurons active and write the H run's values, KL is only 0.00061 and M stays on top.

Only two of 1,024 copying prompts produced any passing interval for the original communities. We tried the replay on all nine passing intervals, several of which overlap. With the rest of the model active, switching both the table and the question moved the answer in zero of the nine. The nine intervals share just two inputs. We cannot use them to estimate how often this happens across a model.

**The distinction can be exact.** Suppose two neurons both hold a sign $x$ and the reader also has access to $x$ through another path. Let $s$ be their average. One reader uses $s$. Another uses $x|s|$. When we zero any subset of the neurons, the two readers agree. When both neurons receive the opposite sign, the first reader changes its answer and the second keeps its answer. The [construction and proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/community/Transfer.md) give the logits and show that both readers pass the three numerical tests.

**How did our alternatives fare?** We adapted Shilov and colleagues' procedure to a smaller study. We kept each group's size in each layer fixed and tried choosing its members again, using either positive contributions to the original prediction or contribution magnitudes. On 1,536 new WikiText excerpts from 50 articles, we gave all three methods the same 2,542 eligible prompt and group pairs. These pairs covered 619 excerpts. We counted an excerpt once at each width if any group passed. All 1,536 stayed in the denominator.

| Expanded search, twelve groups per method | At least one layer | At least four | At least twelve |
|---|---:|---:|---:|
| Original community method adapted to Qwen | 4 | 3 | 1 |
| Signed reselection | 6 | 4 | 0 |
| Absolute reselection | 6 | 4 | 0 |

Two extra prompts amount to $100(2/1536)\approx0.13$ percentage points. Our decision rule required simultaneous lower bounds above one percentage point against both alternatives. Even the observed difference fell short. When each method chose its own eligible pairs, the signed method covered 13 prompts and tried nearly four times as many pairs as the original. With just the paper's six clustering resolutions, all three methods scored zero under both the paper's one-hit screen and the released code's two-hit screen. Our model, discovery sample and layer range differ from Goodfire's. The [experiment and records](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) separate these results from a test of their particular Llama neurons.

**Try this on a circuit you find.** Take its strongest passing interval. Let its surviving neurons compute. Then replay their recorded values. Then supply a different answer's values with the rest of the model active. Write down three predictions before running the edits. The first test asks whether the group can do the work in a changed network. The last asks whether you can move the answer with it.

<a id="section-where-was-the-letter"></a>

#### Where was the letter?

Giving the 66 neurons the values from the H prompt left the answer at M. What happens if we give them **the same values on every prompt**?

Consider card 9011611 from the Qwen3-4B experiment.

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

<a id="figure-drawers"></a>

**[Figure 14.3 · Which part of the answer changed?](../docs/ch14.html#fig-drawers)**

![Which part of the answer changed?](figures/drawers.png)

At −2.5, the first tokens for drawers 1 and 2 were ␠K and ␠H. At +2.5, they were K and H. The chance of a bare capital rose from 15.4% to 86.3% for drawer 1 and from 42.1% to 98.2% for drawer 2. Given a bare capital, the right letter had over 99% probability at all four settings.

Compare the two settings for each drawer. The mark **␠** stands for a space. At −2.5 the model gives a space followed by the right letter in a single token. At +2.5 it gives the bare letter. A grader that demands exactly K or H counts two repairs. A grader that ignores initial spaces counts none.

For either setting the 66 numbers are identical on the two prompts. The outputs differ. Somewhere else in the computation, a difference between the two requests must still be getting through. The original activations were free to vary. Could we predict the letter from them?

##### What happens on the other cards?

We fitted a linear classifier to the 66 unedited activations from one question format and tested it on another, then reversed the roles. On displays containing both candidate letters, it picked the right one **175 times in 256**. We also gave the model another prompt's values while keeping its other neurons active. The donor letter won **0 of 2,048** swaps between opposite answers. A different set of 128 coordinates produced 459 donor wins in that test. The second set was selected for transfer and covered more layers. This comparison cannot isolate the effects of the selection method, size or layer range.

Now silence the surrounding neurons again. On a fresh set of 512 prompts we required the correct top token **and** KL divergence from the original distribution of at most 0.2 nats. Silencing all the MLP coordinates in the interval left 6 successes. Writing one fixed recording selected on earlier data raised that to **147**, covering 23 different letters.

The space on the card suggests a simpler check. On a separate sample of 512 prompts, how much of the change survives if we accept the same letter with a space?

| How we score the first token | −2.5 | +2.5 |
|---|---:|---:|
| Require the bare letter | 143 | 369 |
| Trim whitespace from the winning token | 400 | 369 |
| Sum the probabilities of each letter's spellings, then compare the 26 letters | 480 | 488 |

The first two rows grade the **same predictions**. A gain of 226 becomes a loss of 31. Of the 226 new bare-letter hits, 210 were already right after trimming. The last row asks which letter wins if we restrict the choice to capitals and combine spellings before choosing.

Why might the last two rules disagree? Suppose K and ␠K each have probability $0.30$ and H has $0.40$. Trimming the winning token gives H. Summing letter probabilities gives K. The order in which we group and choose matters, just as it did for the digit and ink outputs.

We also tried keeping the other 65 numbers at **each prompt's own values**. We predicted that letting coordinate 138 recompute under suppression would improve the trimmed score compared with replaying its original value. It fell from 459 to 401, even as exact hits rose from 5 to 401. Among the 26 letters the count went from 501 to 502. In a separate 512-prompt test with the surrounding network intact, setting that coordinate to either fixed value changed no top choices.

[Try the recorded drawer experiment](../docs/labs/feature-role.html). Compare K and H as you change the request. Then leave the request alone and change the coordinate. How much probability goes to the bare letter H?

##### How many answers can a recording leave undecided?

Try this version on paper. Each row is a prompt. A tick means that substituting that column's recording lets the model answer the row correctly.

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

Take a fixed finite menu of recordings, each available on every row and reusable. Allow an oracle to choose a recording for each row, possibly at random. The observer knows the rule and the two possible answers and sees only the chosen recording. If the observer's best guessing accuracy may be at most $g$, the largest fraction of successful rows is

$$S^*(g)=\min\{C/(2m),\,g+M/(2m)\},\qquad 1/2\le g\le 1.$$

At chance in our table this gives $1/2+1/4=3/4$. Each matched pair lets us keep one extra success without giving away which answer was requested.

<details>
<summary><strong>Why a maximum matching gives both bounds</strong></summary>


By König's theorem for bipartite graphs, a set of $M$ rows meets every edge. To see why, start from the unmatched rows on the left. Follow unmatched edges to the right and matched edges back to the left. No unmatched row on the right is reachable, since reversing the matched and unmatched edges on such a path would enlarge the matching. Take the unreached left rows and the reached right rows. They meet every edge and include exactly one endpoint of each matched edge.

Remove those rows. Each column now has successful rows of at most one answer, so the observer can guess that answer. Success outside the removed set costs at most $g$ in total probability. The removed rows add at most $M/(2m)$. Only $C$ rows can ever succeed.

Conversely give each matched pair a shared successful recording. Among the remaining rows, pair as many solvable rows as possible with opposite unsolvable rows, then pair the leftovers across answers. Each pair shares a recording that solves at least one member whenever possible. A pair of remaining solvable rows has no common tick, so it loses one success. If the remaining solvable counts are $a,b$ on sides of size $m-M$, there are $\max(0,a+b-(m-M))=\max(0,C-m-M)$ such losses. Every recording is equally likely for each answer. Switching a failed row to a successful recording raises success by $1/(2m)$ and raises optimal guessing by at most that much. Randomize the last switch for a fractional budget.


</details>

For the first 512 Qwen prompts, take the eight recordings in each group as its menu. When we replaced the whole residual stream entering layer 29, all 512 prompts were solvable. We required chance guessing separately in each of 64 groups of eight. Their matchings contained 164 pairs altogether, allowing **256 + 164 = 420** successes. Using recordings of the 66 recomputed coordinates under suppression allowed only 208 successes even with unrestricted guessing. All 208 survived the chance constraint. The low ceiling in that case already applied before we restricted the observer to chance.

[The complete account](../docs/feature-roles.html) gives the graded version, the failed predictions, the scope of the Lean checks and the results on unfamiliar letters.

#### What would count as evidence of loss?

Return to the handwritten 7. A reader trained only to say *odd* can make a 1 and a 7 sound identical. In the frozen network we could recover the old digit accuracy by fitting a new reader. With full fine-tuning we could recover only part of it that way.

Suppose one student says, “The missing digits are gone.” Another says, “A different reader might find them.” What observation would settle the argument for a particular pair of images?

<details>
<summary><strong>Compare the states at a complete cut</strong></summary>

Hold the outside context fixed. If the two images produce exactly the same state at a complete cut, every deterministic reader downstream gives the same answer. If the states differ, some reader on that pair can distinguish them. For example, project both onto the line through the two states and threshold halfway between them. This argument says nothing about unseen handwriting. To test a reader on new writers, fit it without their data and evaluate on their examples.

</details>

The decoder experiments add another question. If a particular set of coordinates differs, can we write new values there and keep the answers to other questions fixed? In the two-box task, an edit that seemed to work destroyed the second letter as soon as the donor disagreed. Chapter 15 asks when a network can support independent changes and how much space they require.

<a id="section-sources-and-contributions-for-chapter-14"></a>

#### Sources and contributions for Chapter 14

**What we contribute.** Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The project uses four checks for predictive evidence. The swapped-rate example and the digit and ink experiments include both confirmed and failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

The matching argument draws on [optimal transport and robust classification](https://proceedings.neurips.cc/paper/2019/file/02bf86214e264535e3412283e817deaa-Paper.pdf) and [privacy-preserving signals](https://kaihaoyang.com/wp-content/uploads/2024/09/Privacy-Preserving-Signals.pdf). The intervention questions build on [Shilov et al.](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf), [Gong et al.](https://arxiv.org/abs/2607.01940) and [the previous Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/12b8fae242b26f95a9d2e5a00f23e0434de5a0c2/labs/community).

[Recorded examples and scoring rules](../docs/records.html#qwen-and-the-four-row-problem). The proof for two answers assumes equal class sizes and allows randomized choices within a fixed menu of recordings.

##### Earlier and related work

- [Elazar et al. (2021), Amnesic Probing](https://aclanthology.org/2021.tacl-1.10/). They remove linearly decodable information from a representation and measure the effect on prediction. Our transfer experiment asks what happens when we replace a recording with one from another prompt.
- [Sharma, Dawes and Raval (2026), Dissociating Decodability and Causal Use in Bracket-Sequence Transformers](https://arxiv.org/abs/2604.22128). Their models encode several facts about a stack of brackets. Masking attention to the top of the stack hurt long-distance accuracy more than removing the tested low-dimensional signals from the residual stream.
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
- [LocalSymmetry / Gnomon (2026), NEURAL-DISTILL-04](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2314-L2350). The dense experiment reports shifted centered R² of 0.99741 and 0.04783. The full and rank-two fits illustrate the population bound. The [gate outcomes and confidence limits](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2349-L2494) distinguish concordance from utility.
- [LocalSymmetry / Gnomon (2026), REL-PARENT-06](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json#L919-L926). The [lookup code](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L1646-L1657) uses a random sign shared by all rows of one parent.
- [LocalSymmetry / Gnomon (2026), Neural Signal Discovery Theory](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md#L239-L258). Sections 6 and 8 describe the test budget and the laboratory outcomes. The [summary](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md#L26) reports the 51 exact checks and 46 predictions. The result files alone cannot establish the timing of the protocol.

---

<a id="practice-iv"></a>

## Part IV Practice Problems & Worked Solutions
### *Two learning curves, the effect of a gate, and tests of a discovery*

The problems use the methods and sources in [Chapter 12](#section-sources-and-contributions-for-chapter-12), [Chapter 13](#section-sources-and-contributions-for-chapter-13) and [Chapter 14](#section-sources-and-contributions-for-chapter-14). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-4-1"></a>

#### Problem 4.1 (★ Calculation) · How far behind is the second mode?

Two orthogonal quadratic modes have teacher coefficients $\alpha_1=1$ and $\alpha_2=0.25$. Both start at $c_0=10^{-4}$. The Riccati equation $\dot c_j=2c_j(\alpha_j-c_j)$ has solution

$$c_j(t)=\frac{\alpha_jc_0}{c_0+(\alpha_j-c_0)e^{-2\alpha_jt}}.$$

**(a)** Find the time $T_1$ at which $c_1$ reaches $0.5$. What fraction of the target has mode 2 learned by then? Compare the exact $c_2(T_1)$ with the approximation $c_0^{1-\alpha_2/\alpha_1}$ for this unit-strength first mode.

**(b)** Find the two limiting coefficients with weight decay $\lambda=0.30$. Repeat with a coverage penalty $\frac{\gamma}{4}\|C-\tau I\|_F^2$, where $\gamma=0.20$ and $\tau=1$. What lower bound does coverage give for the limiting strength of a mode whose starting coefficient is positive and teacher coefficient is nonnegative?

<details>
<summary><strong>Worked solution to Problem 4.1</strong></summary>

**(a)** Set $c_1(T_1)=1/2$. Then $e^{-2T_1}=1/9999$, so $T_1=\tfrac12\log(9999)\approx4.60512$. Hence

$$c_2(T_1)=\frac{0.25\times10^{-4}}{10^{-4}+(0.25-10^{-4})9999^{-1/4}}\approx0.00099639.$$

Dividing by $0.25$ gives about $0.399\%$ of the target. The approximation $(10^{-4})^{3/4}=0.001$ is within $0.4\%$ of the exact coefficient.

**(b)** Decay shifts the growth parameters to $0.70$ and $-0.05$. The first coefficient approaches $0.70$, the second approaches zero. Coverage gives

$$c_{1,\infty}=\frac{1+0.20}{1.20}=1,\qquad c_{2,\infty}=\frac{0.25+0.20}{1.20}=0.375.$$

Every such mode has limiting strength at least $\gamma\tau/(1+\gamma)=1/6$. The second coefficient overshoots its target. The extra coverage has a cost.

</details>


<a id="problem-4-2"></a>

#### Problem 4.2 (★★ Proof) · A tilted gate and a noisy chain

**(a)** A SwiGLU unit learns the cubic target $H_3(w_*^\top X)$ with $X\sim\mathcal N(0,I_d)$. With the notation of Chapter 12, its negative correlation loss is

$$\mathcal J(v)=-3c_2\alpha z^2-D_\sigma h z^3,\quad z=v^\top w_*,\quad h=u^\top v,\quad \alpha=u^\top w_*.$$

Take $v_0\perp w_*$, all vectors of unit length, and $v(\theta)=v_0\cos\theta+w_*\sin\theta$. Find the first two derivatives of the loss with respect to $\theta$ at zero. Compute the curvature for $\alpha=0.7$ and $c_2\approx0.35084544$. Does a negative curvature move the gate if it starts exactly at $z=0$?

**(b)** Each of six successive stages passes on $70\%$ of its incoming signal. How much remains? How many times as many independent observations would restore the original signal-to-noise ratio of a sample mean with fixed per-observation variance?

**(c)** For samples in environment $e$, write $P_i=S_i/\widehat{\mathbb E}_e[S^2]$, assuming a positive denominator. Show that $n_e^{-1}\sum_{i\in e}P_i S_i=1$. In the standardized population model take equally weighted environments with $\rho_1=0.99$ and $\rho_2=0.80$. Compare $C_{\mathrm{env}}$ at $\lambda=0$ and $\lambda=100$.

<details>
<summary><strong>Worked solution to Problem 4.2</strong></summary>

**(a)** Along the circle $z=\sin\theta=\theta+O(\theta^3)$ and $h=(u^\top v_0)\cos\theta+\alpha\sin\theta$. The term $h z^3$ contributes nothing through second order. Thus

$$\mathcal J(v(\theta))=-3c_2\alpha\theta^2+O(\theta^3),\qquad \mathcal J'(0)=0,\qquad \mathcal J''(0)=-6c_2\alpha.$$

At $\alpha=0.7$ the curvature is about $-1.47355$. The slope is zero at the starting point. In fact every term in the gradient has a factor of $z$. A small seed or disturbance is needed for motion.

**(b)** The retained fraction is $0.7^6=0.117649$. Standard error falls as $1/\sqrt n$, so the sample multiplier is $0.7^{-12}\approx72.25$. Halving the signal at each stage would cost $4^6=4{,}096$ times as many observations.

**(c)** The denominator is constant within the environment, so

$$\frac{1}{n_e}\sum_{i\in e} P_i S_i=\frac{n_e^{-1}\sum_{i\in e}S_i^2}{\widehat{\mathbb E}_e[S^2]}=1.$$

The mean correlation is $0.895$ and the variance is $(0.99-0.80)^2/4=0.009025$. Thus $C_{\mathrm{env}}(0)=1-0.895^2=0.198975$ and $C_{\mathrm{env}}(100)=0.198975+100(0.009025)=1.101475$. The coefficient grows by a factor of $5.54$. This ratio concerns the minimized quadratic objective. A trained network's prediction error need not improve by the same factor.

</details>


<a id="problem-4-3"></a>

#### Problem 4.3 (★★★ Data analysis) · Which observations count?

**(a)** An evaluation reads eight windows of 512 tokens. It scores 255 next-token predictions in the second half of each window. The report says “99th percentile of KL over 4,096 tokens” and treats all tokens as independent. How many observations entered the percentile? How many lie above it under the nearest-rank rule without ties? When could you resample whole windows to estimate uncertainty?

**(b)** BF16 stores seven explicit fraction bits. For normal positive numbers in $[2^k,2^{k+1})$ the upward spacing is $2^{k-7}$. Compute it at 1 and 4. Add $0.004$ to each and round to nearest. Could a measurement of interaction be affected even if the underlying changes were additive?

**(c)** At three training hospitals the scanner mark has correlation $0.95$ with the target. At a fourth hospital it has correlation $-0.95$. What does the agreement penalty add to $C_{\mathrm{env}}$ in training? What can these training correlations tell you about the change?

<details>
<summary><strong>Worked solution to Problem 4.3</strong></summary>

**(a)** The scored denominator is $8\times255=2{,}040$. The nearest-rank percentile is observation $\lceil0.99\times2{,}040\rceil=2{,}020$ in ascending order, with 20 observations above it. For independent, identically sampled windows, resample whole windows. Eight clusters give little information about uncertainty in such a far tail. If the windows share documents, the independent units may be documents or a larger sampling unit.

**(b)** The spacings are $2^{-7}=0.0078125$ and $2^{-5}=0.03125$. A change of $0.004$ is $51.2\%$ of the first and $12.8\%$ of the second. Rounding gives $1.004\mapsto1.0078125$ but $4.004\mapsto4$.

As a concrete example, let either of two switches add $0.004$ to 1. Compute each setting in high precision and round the result once to BF16. Both single-switch values and the joint value $1.008$ round to $1.0078125$. The interaction contrast is then $1.0078125-2(1.0078125)+1=-0.0078125$ even though the true interaction is zero. Repeat the computation at higher precision and include an unchanged-input control.

**(c)** All the training correlations are equal. The variance term is zero, leaving $C_{\mathrm{env}}=1-0.95^2=0.0975$ at every penalty strength. Those training correlations give no warning of the sign reversal. A shifted test can expose it.

</details>


<a id="problem-4-4"></a>

#### Problem 4.4 (★★★★ Study design) · Does a shorter formula deserve the only test?

**(a)** Let $Z\sim\mathcal N(0,I_d)$ with $d=30$. The target is $Y=(\|Z\|^2-d)/\sqrt{2d}$. A team will only test candidates that can be written as $\widehat Y=Z^\top BZ-\operatorname{tr}B$ for a symmetric matrix $B$ of rank at most 3. Use the Eckart–Young theorem to find the smallest population mean squared error and the largest $R^2$ for this class. Give a matrix attaining both.

**(b)** A fraud study has 250,000 transactions from 10,000 customers across four regional banks. It will test five frozen candidates, including a dense neural network and several simpler models. Design the discovery, confirmation and shifted splits. Assume a single valid one-sided concordance test per candidate for Gate II. Give the Bonferroni threshold for a familywise error rate of $0.05$. If all comparisons succeed, how many independent comparisons from the same population would suffice for the adjusted one-sided binomial check? Why include the dense model?

<details>
<summary><strong>Worked solution to Problem 4.4</strong></summary>

**(a)** Write $A=I_d/\sqrt{2d}$. For symmetric $M$, the Gaussian identity in Chapter 13 gives $\operatorname{Var}(Z^\top MZ)=2\|M\|_F^2$. Hence $\operatorname{Var}(Y)=1$. Every singular value of $A$ is $1/\sqrt{2d}$. For a rank bound $r\le d$, Eckart–Young gives

$$\mathbb E[(Y-\widehat Y)^2]=2\|A-B\|_F^2\ge2\sum_{j>r}\sigma_j(A)^2=1-\frac rd.$$

Choose any rank-$r$ orthogonal projector $P$ and take $B=P/\sqrt{2d}$. The error attains the lower bound. At $d=30$, $r=3$ the smallest mean squared error is $0.90$ and the largest $R^2$ is $0.10$.

**(b)** Reserve Bank 4 before fitting anything. Exclude its customers from the other splits, resolving customer identities across banks. Among the remaining customers at Banks 1 through 3, assign about $60\%$ to discovery and $40\%$ to confirmation by a fixed random split of customer IDs. Keep every transaction for a given customer on the same side. Fit and choose candidates entirely within discovery. Check direction and agreement across the three confirmation environments, then evaluate shifted utility at Bank 4.

Use $0.05/5=0.01$ per candidate. With independent, identically distributed Bernoulli comparisons, require a one-sided 99% Clopper–Pearson lower bound above $0.5$. Do not reuse customers across pairs in that binomial calculation. If tests or sampling units differ, revise the multiplicity and dependence analysis accordingly.

With $n$ wins in $n$ trials the one-sided lower limit $p_L$ solves $p_L^n=0.01$. For six wins it is about $0.464$. For seven it is about $0.518$, so seven successes in seven trials would suffice for that check at a fixed sample size. Repeatedly testing until the limit clears $0.5$ would require a different procedure.

The dense candidate gets one of the five tests. Part (a) shows why an unsuccessful short approximation could hide a useful predictor. The full model still has to pass the same checks as the others.

</details>


---

# Part V · How to Change a Neural Network Without Losing What Matters

Two networks agree on every input. Round their weights to the nearest available value and their predictions can diverge. Even before rounding, changing one stored fact may affect a different answer in each network. In this part we compare networks by what happens when we edit, compress or reuse them.

---

<a id="chapter-15"></a>

## Chapter 15 · Different Parameters, the Same Computation
### *Changing coordinates, editing facts and tracing a signal through a network*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-15)

For the route to quantization, start with [changes of coordinates](#which-weights-would-you-round) and try the two-coordinate calculation in Theorem 15.1. For the handwriting example in Chapter 14, go to [two readers](#two-readers-one-protected-bank). For the two boxes, start with [editing a fact](#which-facts-can-we-move-separately).

The rest of the chapter follows a memory through three tests. How many numbers must the machine [keep for the next edit](#what-does-one-division-buy)? How much [noise](#how-fragile-is-one-layer) can it tolerate? If we can ask enough [different questions](#can-a-task-force-a-residual-stream), can we tell how the machine stores the answers?

### Which weights would you round?

Two networks return the input $x$ by computing $w_2(w_1x)$. The first uses weights $1{,}000$ and $0.001$. The second uses $1$ and $1$. Suppose the equipment adds $0.05$ to each weight. Predict the larger error before working out the new outputs at $x=1$.

| Weights | New output at $x=1$ | Relative error |
|---|---:|---:|
| $1{,}000,\ 0.001$ | $51.00255$ | $5{,}000.255\%$ |
| $1,\ 1$ | $1.1025$ | $10.25\%$ |

In the first row $1{,}000.05(0.051)=51.00255$. The first weight multiplies the error in the second by a thousand. We specified an *absolute* error. If both weights instead grow by 5%, both networks return $1.1025$. For a third test, return to the original weights and round each to the nearest tenth. The first network now returns zero for every input because $0.001$ rounds to zero. The second still returns $x$. A preference for one coordinate system needs a model of the errors.

#### Where can we change coordinates?

Write $Y=W_2\mathcal A(W_1X)$. If $M$ is an invertible change of hidden coordinates and $\mathcal A(Mv)=M\mathcal A(v)$ for all relevant $v$, then
$$(W_2 M^{-1})\mathcal A(MW_1 X)=W_2 M^{-1}M\mathcal A(W_1 X)=Y.$$
This is a **gauge symmetry**. When the change can be folded into the two weight matrices, it adds no operations at inference. Check each intermediate operation and every other use of a shared weight.

| Location | Allowed change | What must change with it? |
|---|---|---|
| Attention values | Any invertible $M$ on a value vector, with attention weights fixed | Replace $W_V$ by $MW_V$ and each corresponding output block $O$ by $OM^{-1}$. All heads sharing values use the same $M$. |
| RMSNorm output | Rescale the learned gains by a positive diagonal matrix | Undo the scaling in every consuming projection. Rescaling the input instead can change the common denominator. |
| SwiGLU | Permute both the gate and linear branch together, or scale the linear branch by an invertible diagonal matrix | Undo the change in the down projection. A nonlinear gate generally does not commute with scaling. |
| Rotary position encoding (RoPE) | On an isolated plane with rotation angle outside $\pi\mathbb Z$, a positive scaling times a rotation commutes with the rotation | Use inverse transpose changes on queries and keys to preserve dot products. Check normalization separately. Repeated frequencies can also mix. For angles in $\pi\mathbb Z$, every linear map in the plane commutes with the rotation. |

For the first row, pull $M$ out of the weighted sum. With values $v_i=W_V x_i$ and attention weights $p_i$,
$$(OM^{-1})\sum_i p_i Mv_i=O\sum_i p_i v_i.$$

#### Which directions can we afford to lose?

Consider the vector $v$ entering a linear map $W_2$. Let $P=\mathbb E[vv^\top]$ be its second moment. Measure the cost of an output error $y$ by $y^\top\Gamma y$ for a fixed positive semidefinite $\Gamma$. Then a change $e$ at $v$ costs $e^\top Q e$, where $Q=W_2^\top\Gamma W_2$. In new coordinates,
$$\widetilde P=MPM^\top,\qquad \widetilde Q=M^{-\top}QM^{-1}.$$
A rescaling that makes a signal twice as large divides the cost of a unit error in that coordinate by four. The product $\widetilde P\widetilde Q=M(PQ)M^{-1}$ has unchanged eigenvalues. Order their square roots $\sigma_1\ge\cdots\ge\sigma_d$ from largest to smallest. These are the **Hankel singular values** of this pair of matrices. In a linear dynamical system the two matrices measure how easily one can reach a state and observe it. Here they measure how much a direction varies and how strongly it affects the output.

Two noise models give two costs. For uncorrelated, centered errors, let the variance in each coordinate equal its signal second moment, or give every coordinate the average variance instead. We omit a common scale factor. The respective costs are
$$J_{\rm chan}=\sum_j\widetilde P_{jj}\widetilde Q_{jj},\qquad J_{\rm row}=\frac{\operatorname{tr}(\widetilde P)\operatorname{tr}(\widetilde Q)}{d}.$$
These are continuous models. Chapter 16 will restrict the choice of stored numbers.

<a id="theorem-15-1"></a>

> **Theorem 15.1 · Balancing and truncation (`Q.3` and `Q.3b`).** Suppose $P,Q$ are positive definite and every invertible real change of coordinates is allowed. Both costs have the same minimum, attained simultaneously.
> $$\min_M J_{\rm chan}(M)=\min_M J_{\rm row}(M)=\frac{1}{d}\left(\sum_{j=1}^d\sigma_j\right)^2.$$
> First choose coordinates in which $\widetilde P=\widetilde Q=\Sigma=\operatorname{diag}(\sigma_j)$. Then mix the coordinates by an orthogonal matrix that makes the new diagonal entries equal. To reduce the width to $r$ instead, drop the last $d-r$ coordinates **before** mixing. The mean squared error in the specified output metric is $\sum_{j>r}\sigma_j^2$.

**A calculation with two coordinates.** Take $P=\operatorname{diag}(9,1)$ and $Q=I$. The singular values are 3 and 1. Multiplying the first coordinate by $1/\sqrt3$ balances the pair. Then replace the two coordinates by their sum and difference, each divided by $\sqrt2$.

| Coordinates | Diagonal of $\widetilde P$ | Diagonal of $\widetilde Q$ | $J_{\rm chan}$ | $J_{\rm row}$ |
|---|---|---|---:|---:|
| Original | $(9,1)$ | $(1,1)$ | 10 | 10 |
| Balanced | $(3,1)$ | $(3,1)$ | 10 | 8 |
| Balanced and mixed | $(2,2)$ | $(2,2)$ | 8 | 8 |

Suppose we can store just the first coordinate. Should we mix before deleting the second?

<details>
<summary><strong>Compare the two deletion costs</strong></summary>

Setting coordinate 2 to zero gives cost $\widetilde P_{22}\widetilde Q_{22}$. Before mixing, that is $1\cdot1=1$. After mixing, it is $2\cdot2=4$. Mixing spreads the sensitive direction across both channels. This helps when both are noisy and hurts when one must disappear. Chapter 20 applies the distinction to stored attention values.

</details>

<details>
<summary><strong>Construct the coordinates and prove the bound</strong></summary>

Factor $Q^{1/2}P^{1/2}=(Q^{1/2}M^{-1})(MP^{1/2})$. Its singular values are the $\sigma_j$. Expand the product as a sum of outer products, one per coordinate. The sum of singular values is a norm, called the nuclear norm. For an outer product this norm is the product of the two vector lengths. The triangle inequality gives
$$\sum_j\sigma_j\le\sum_j\sqrt{\widetilde Q_{jj}\widetilde P_{jj}}.$$
Apply Cauchy–Schwarz first against the all-ones vector, then to the vectors of square roots of the two diagonals. The square of the right side is bounded by both $dJ_{\rm chan}$ and $dJ_{\rm row}$.

Diagonalize $P^{1/2}QP^{1/2}=U\Sigma^2U^\top$. Direct substitution shows that $M_{\rm bal}=\Sigma^{1/2}U^\top P^{-1/2}$ balances the pair. In that basis deleting coordinate $j$ incurs error $\sigma_j^2$, and the costs add because the sensitivity matrix is diagonal. This truncation is optimal among rank-$r$ linear reconstructions. Indeed, a map $B$ of rank at most $r$ leaves cost $\|Q^{1/2}(I-B)P^{1/2}\|_F^2$. The Eckart–Young theorem bounds this below by the same squared singular-value tail.

A normalized Hadamard matrix $H_d$ has entries of magnitude $1/\sqrt d$. When one exists, $M=H_d M_{\rm bal}$ sets every diagonal entry of both transformed matrices to the average singular value. At any width, one can instead rotate two coordinates whose diagonal entries bracket that average. By continuity one entry reaches the average. Leave it fixed and repeat on the remaining coordinates, which have the same average. Either construction attains both bounds.

</details>

An orthogonal change alone preserves both traces and hence $J_{\rm row}$. A diagonal scaling alone preserves each product in $J_{\rm chan}$. The example needs both steps. With singular data the inverses in the proof can fail. Check the supported directions and the output metric before reducing the problem.

### Two readers, one protected bank

Return to the [handwriting exercise](#section-the-answer-disappeared-did-the-distinction). An old reader needs to distinguish **1 from 7**. Another needs **1 from 9**. Both distinctions can disappear behind the single word *odd*. If we want to preserve them, should we store two independent scores, a common representation, or nothing extra?

A **bank** is a short vector of features saved at a chosen boundary. A **reader** maps that vector to the desired scores. Width counts coordinates. Energy is the sum of squared feature values in a specified metric. Halving the stored values forces a linear reader to double its weights. It then doubles the effect of any fixed additive error in storage.

#### First decide which layer can supply each distinction

Put examples in columns and scores in rows. For example, let $T$ be target logits minus original logits, with each column centered across classes. Adding a constant to a whole column cannot change a softmax. Each row of $T$ is a pattern across examples.

Let $B_0$ be the row space available to an unrestricted final reader. Let $B_1$ add one earlier layer's features, $B_2$ add a second tap, and so on. The spaces are nested because we concatenate features. The layers of a network need not themselves be nested. Write $P_j$ for the orthogonal projector onto $B_j$. At level $j>0$ we may add $r_j$ scalar channels, each a linear combination of available features with its own vector of output weights.

<a id="theorem-15-2"></a>

> **Theorem 15.2 · Placement.** Exact fitting on this table is possible precisely when $T=TP_L$ and
>
> $$
> d_j=\operatorname{rank}\big(T(I-P_{j-1})\big)\le\sum_{i=j}^L r_i
> \quad (1\le j\le L).
> $$

**Proof.** Project away $B_{j-1}$. Only later banks in this list can contribute, each channel adding rank at most one. Conversely, let $W$ be the row space of $T$. Extend a basis of $W\cap B_0$ through the nested intersections $W\cap B_j$. Exactly $d_j$ basis vectors first become available at or after level $j$. Start with the most restricted vectors and give each one any unused channel at an eligible level. The displayed inequalities guarantee enough places. Expanding $T$ in this basis gives the output weights. The columns of weights are centered when $T$ is centered, by independence of the basis rows. $\square$

**Try it.** If $d_1=2$ and $d_2=1$ with all target rows in $B_2$, where should two channels go? One at each tap works. Both at the most inclusive tap work too. Both at the first tap fail. The latter choice cannot carry the second distinction, whatever optimizer we use.

**Hard anchors.** Suppose the edit must vanish on certain examples. Let $Z$ be the sample vectors that vanish there. Intersect every $B_j$, including the free space, with $Z$ **before** dropping anchor columns. For every attainable anchored output its row space $W$ is inside $Z$. Thus $W\cap B_j$ is unchanged by the intersection. The theorem now supplies a representation in which each term separately vanishes on anchors, even when the original terms canceled. This preserves feasibility. It gives no promise about unseen neighbors or the cost of storing a signal before subtraction.

#### A width calculation misses the cost of noise

For the next result, let $T_1,T_2$ be real matrices with the same number of columns. They may describe responses on the same examples or maps of the same whitened input. A common bank $F$ must admit two readers $W_i$ satisfying

$$
W_i F=T_i,\qquad \|W_i\|_{\mathrm{op}}\le \ell_i,\qquad \ell_i>0.
$$

In these coordinates the energy is $\|F\|_F^2=\operatorname{tr}(F^\top F)$. The operator norm is the largest gain on a unit input. A disturbance of length $\epsilon$ in the bank changes reader $i$ by at most $\ell_i\epsilon$. Assume arbitrary linear combinations in the accessible target span. Put $A=T_1^\top T_1/\ell_1^2$ and $B=T_2^\top T_2/\ell_2^2$. For a symmetric matrix $D$, write $D_+$ for the matrix obtained by replacing negative eigenvalues by zero. In $\operatorname{tr}(D_+)$ take the positive part first.

<a id="theorem-15-3"></a>

> **Theorem 15.3 · Two protected readers.** The minimum width is the rank of the vertically stacked targets. At that same width the minimum energy and the unique optimal bank Gram matrix are
>
> $$
> E_*=\operatorname{tr}B+\operatorname{tr}\big((A-B)_+\big),\qquad
> F^\top F=B+(A-B)_+.
> $$

The trace minimum is the binary state-discrimination dual behind the [Holevo–Helstrom theorem](https://cs.uwaterloo.ca/~watrous/TQI/TQI.3.pdf). For $\operatorname{tr}(A+B)>0$, divide both matrices by that trace to get two weighted states, then rescale the optimum. A zero matrix can be given weight zero. If both vanish the answer is zero. We use this value to construct a bank at the minimum width and lift it to the available features.

No shared eigenbasis is required. The bank itself can rotate. The formula selects a minimum-trace upper bound. It need not be smaller than every other upper bound in the positive semidefinite order.

**Proof.** Put $G=F^\top F$. We need $G\succeq A,B$, where $G\succeq A$ means $v^\top Gv\ge v^\top Av$ for every $v$. This follows from the gain limits. Conversely, the inequalities make $Fv\mapsto T_i v$ well defined and bounded by $\ell_i$ on the image of $F$. Extend each map by zero on its orthogonal complement. This is the finite-dimensional [Douglas factorization argument](https://doi.org/10.1090/S0002-9939-1966-0203464-1).

Write $Y=G-B$ and project with $P$ onto the positive eigenspace of $A-B$. Since $Y\succeq0$ and $Y\succeq A-B$,

$$
\operatorname{tr}Y\ge\operatorname{tr}(PY)\ge\operatorname{tr}(P(A-B))=\operatorname{tr}\big((A-B)_+\big).
$$

Taking $Y=(A-B)_+$ attains both bounds. Equality in the first forces the positive semidefinite $Y$ to vanish off the range of $P$. Equality in the second fixes its compression there to $(A-B)_+$. The optimal $G$ kills exactly the vectors killed by both targets. Its positive eigenvalues and eigenvectors give a square-root factor with one row per necessary direction. $\square$

<a id="section-can-sharing-save-energy-without-saving-a-coordinate"></a>

#### Can sharing save energy without saving a coordinate?

Two unit score rows meet at an angle $\theta$ between $0$ and $\pi/2$. Cap both gains at one. For a positive angle, choose axes in their plane so the first row is $(1,0)$ and the second is $(c,s)=(\cos\theta,\sin\theta)$. Then
$$A-B=\begin{pmatrix}s^2&-cs\\-cs&-s^2\end{pmatrix}.$$
The trace is zero and the determinant is $-s^2(s^2+c^2)=-s^2$. The eigenvalues are therefore $\pm s$. Theorem 15.3 gives a shared energy of $1+\sin\theta$, compared with 2 for separate storage.

At $30^\circ$ the cost is 1.5, yet two coordinates are still necessary. At zero angle the two rows coincide, so one coordinate and one unit of energy suffice. Width can jump while the energy changes continuously.

<a id="figure-reader_angle"></a>

**[Figure 15.1 · What does the angle between two scores cost?](../docs/ch15.html#fig-reader_angle)**

![For two unit rows at 0°, 30° and 90°, the minimum energies under unit gain are 1, 1.5 and 2. Projecting onto the bisector instead loses 0%, 6.7% and 50% respectively.](figures/reader_angle.png)

Two distinct lines require two channels for exact recovery. At 30°, a single line loses only about 6.7% of each row’s squared length.

Suppose we can tolerate losing 10% of each row’s squared length. How large an angle permits one shared line?

<details>
<summary><strong>Find the largest angle</strong></summary>

The line halfway between the two rows is within $\theta/2$ of each. Any other line is at least that far from one of them. Projecting onto the halfway line loses a fraction $\sin^2(\theta/2)$ of each squared length. The limit is therefore $\theta=2\arcsin\sqrt{0.1}\approx36.87^\circ$. At $30^\circ$ one coordinate suffices under this error allowance.

</details>

In [Chapter 18](#section-when-can-two-passes-share-a-smaller-reader) the same calculation will help us fit two readers with several rows.

**Where is the signal stored?** Suppose the final reader can use the first coordinate for free and the only raw feature is $(1,1)$. Both readers want $(0,1)$ with unit gain. Storing the residual would cost 1. Storing the actual available feature costs 2, then the free reader cancels its first coordinate.

There is an exact repair. Let $R$ project off the common free space, $U$ be the allowed raw row space, and $L$ take each vector in $R(U)$ back to its shortest preimage in $U$. Write the residual targets as $T_iR$. If their rows lie in $R(U)$, lift each row by $L$ and apply Theorem 15.3 to $T_iR L^\top$. Project any stored row off $U\cap\ker R$. Its residual stays fixed, its norm cannot increase, and the new row is the unique shortest lift. Linearity makes the same statement true of every reader combination. Conversely, projecting a lifted solution recovers the required residuals. This assumes both tasks have the same free space and can use it without restriction. If each task gets a different free coordinate, the single row $(1,1)$ can supply either coordinate by subtraction.

#### Test the cheaper rival

On the frozen handwriting model in Chapter 14, divide each old score difference by its training root mean square. Storing those two numbers directly costs 2 in mean squared norm. The shared construction cost a median of 1.807 at unit gain. At matched energy 2, its median worst reader gain was 0.9505 instead of 1. We measured the two score errors on fresh images. Neither exceeded $10^{-8}$ in any run.

Did the extra machinery help a decision? For an additive disturbance of length at most 0.25, certify a binary answer only if its signed margin exceeds 0.25 times that reader's gain. Both designs certified a median 242 out of 242 eligible pair decisions. Some images enter both questions. For this use, save the two direct scores. A tighter bound had no median decision benefit.

[The bank lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/protected_bank.py) constructs the factors. [The constrained-storage lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/raw_bank.py) checks the lift. The proofs of Theorems 15.2 and 15.3 concern the given score tables. Generalization to fresh images is a separate measurement.

<a id="section-which-facts-can-we-move-separately"></a>

### Which facts can we move separately?

A reader can report the contents of either of two boxes. A third reader reports whether the contents match. All three always answer correctly. You want to replace the first fact and leave the second alone. **What should happen to the third answer?**

If you replace A by B in the pair (A,A), the answer must change from Yes to No. If you replace A by B in (A,C), the answer must stay No. So we need to know how a change combines with the surrounding facts. In [the two-box lab](../docs/labs/two-boxes.html), the comparison followed the last position even when the reported letters changed. Those answers leave open how the decoder computes equality.

#### Keep the boundary visible

Take a small piece of a computation. Label every connection across its boundary. For a finite system, record a number for every combination of those labels. This array is a **tensor**. A boundary label might select a value in memory, a question, a setting of an experimental switch or a possible response.

As an example, let $T(a,b,c)$ be 1 for the four even-parity binary triples and 0 otherwise. Fix any two bits and the third follows. Sum over any one bit and you get a table of ones. Every two-bit marginal of the uniform distribution on those four triples looks independent. The three-way constraint is essential.

A deterministic operation $y=f(x)$ has a tensor $\mathbf 1\{y=f(x)\}$. To join two operations on a shared index, multiply their entries and sum over that index. For example,

$$
C(a,c)=\sum_b A(a,b)B(b,c).
$$

This is **contraction**. With more exposed indices we use the same rule. If a value feeds three consumers we must enforce equality of its copies. Grouping several operations into one larger tensor leaves every external contraction unchanged. This is just distributivity over finite sums. A reverse query can have several solutions or none. Deciding where we may intervene still requires the directed computation and a rule specifying what the intervention replaces.

A transformer has continuous states. We can form a finite tensor by *running* a grid of interventions, keeping one axis for each switch and one for the measured responses. All claims about that table are relative to the measured grid. An exact contraction of local finite operations and a table of responses sampled from a nonlinear network have different justifications.

#### A spectrum needs a cut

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

#### Can a determinant find separate blocks?

Take a nonzero real tensor with at least three ports. Fix an inner product on each port and use orthonormal coordinates. Ask whether every port has two perpendicular sets of directions, with one part of the tensor using only the first set on every port and the other part using only the second. First remove unused directions on each port by restricting to the column space of the unfolding with that port on the row side.

Choose a symmetric matrix $X_i$ on each port. Let $X_i^{(i)}T$ mean that we apply the matrix on that port alone. Build a linear system $L$ requiring all these answers to agree. The common identity tuple $\iota$ always solves it. If a split exists, its projectors give a solution linearly independent of $\iota$. Conversely, take such a solution and diagonalize each $X_i$. Every nonzero entry of the tensor must meet the same eigenvalue at every port. Grouping by that value gives a split.

Thus $\det(L^\top L+\iota\iota^\top)>0$ means there is only one block. In practice compute a rank. [The full proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Structure.md) shows that the nullity of $L$ counts the finest blocks. Adding $\iota\iota^\top$ to $L^\top L$ removes just the identity direction.

For a tree we can write the equations at each small tensor separately. Include every exterior port. Each internal edge must leave exterior ports on both sides when cut. At each small tensor, every unfolding with one port on the row side must have full row rank. Use symmetric matrices on the exterior ports. Allow an arbitrary matrix at one end of each internal bond and use its transpose at the other end.

In the worked example, 98 small tensors form a chain with 100 binary exterior ports. The expanded table would contain $2^{100}$ numbers. The local system uses **688 unknowns**. Change the internal coordinates and the count stays at two blocks. Change the computation at just one junction and it drops to one.

#### What a fixed linear edit can do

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

<a id="theorem-15-4"></a>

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

#### The cost of comparing two letters

Let $e_a$ denote the one-hot vector of a letter. Compare the following two records.

| Record | First fact alone can move | Second fact alone can move | Shared dimension |
|---|---:|---:|---:|
| $(e_a,e_b)$ | 3 directions | 3 directions | 0 |
| $(e_a,e_b,\mathbf1\{a=b\})$ | 4 directions | 4 directions | 1 |

There are four possible letters. In the second record, take the change from A to B once with the other letter A and once with the other letter B. Subtracting the two changes cancels the letter coordinates and leaves twice the comparison coordinate, up to sign. Either fact can move that coordinate alone in its span. It is the only shared direction.

A rank-three projection copies the first letter exactly, preserving the second. The single remaining coordinate can be repaired by recomputing $e_c^\top e_b$. That bilinear operation combines the transferred and retained facts. A fixed linear edit of the second record cannot do the whole job. A larger hidden state could contain other useful features.

#### Finding the pieces before naming them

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

Now try sliding the distinction between zero and one along a single internal edge, as we did for trees. A candidate matrix $Z$ would have to satisfy $ZM_0=xM_0$ and $ZM_1=yM_1$. Both matrices are invertible. Hence $Z=xI=yI$ and the local test sees only one block. It missed the cancellations around the triangle. To recover the split, keep the third bit as a column index and the first two as a row index. With rows $00,01,10,11$ the matrix and its row Gram matrix are
$$F_{12}=\begin{pmatrix}2&0\\0&0\\0&0\\0&2\end{pmatrix},\qquad G_{12}=F_{12}F_{12}^\top=\operatorname{diag}(4,0,0,4).$$
Only $00$ and $11$ occur. The same is true of the pair $2,3$. Applying the same diagonal matrix at any one bit gives the same result. The two diagonal entries can vary independently.

<a id="theorem-15-5"></a>

> **Theorem 15.5 · A test that survives loops.** Take a nonzero real tensor on at least three exposed axes and remove the unused directions on each axis. Choose any connected graph on those axes. For each edge $ij$ let $F_{ij}$ be the unfolding with that pair as rows and let $G_{ij}=F_{ij}F_{ij}^\top$. The dimension of the solution space in symmetric matrices $X_i$ of
>
> $$
> (X_i\otimes I-I\otimes X_j)G_{ij}=0
> $$
>
> is the number of finest simultaneous orthogonal blocks. Even a path of pairs suffices.

<details>
<summary><strong>How pairs detect a global block</strong></summary>

The column spaces of $F$ and $FF^\top$ agree over the reals, since $\|F^\top z\|^2=z^\top FF^\top z$. Each equation therefore tests equality of two actions on the full tensor. Equality propagates along the comparison graph.

Why do we need a third axis? Write $X_i,Y_i$ for two solutions acting on axis $i$, suppressing the action superscripts. On $T$ we can move each action to a different axis. Operators on distinct axes commute. Choose $i,j,k$ distinct. Then
$$X_iY_iT=X_iY_jT=Y_jX_iT=Y_jX_kT=X_kY_jT=X_kY_iT=Y_iX_kT=Y_iX_iT.$$
We removed unused directions, so the unfolding on axis $i$ has full row rank. Thus $X_iY_i=Y_iX_i$. On each axis, simultaneously diagonalize a basis of the symmetric solutions. A nonzero tensor entry can connect only coordinates with identical lists of eigenvalues. Each list gives a block, and the projector onto each block solves the equations. Every solution is scalar on each block, so the number of blocks equals the dimension of the solution space. Any other valid split groups some of those blocks together.

</details>

These are **reduced Gram matrices**. They retain inner products of whole rows, including off-diagonal terms. Ordinary two-variable marginals of a probability table cannot replace them. On a ring of fixed local dimensions we can compute all adjacent Grams and solve the path equations in linear arithmetic time. On a general network obtaining even one Gram may be expensive.

A nearly shared action raises a second question. If we round it to two groups, how much of the tensor falls between them? The [stability bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Stability.md) controls that mass. It also explains how a very small group can produce a convincing spectral signal. [The complete ring argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Rings.md) includes an exact algorithm and the failure of single-edge tests.

### What does one division buy?

Consider two memories, $10$ and $01$. A reader reports only the number of ones. Its answer is one in either case. Write zero into the first slot of each. Now the answers are zero and one. Keeping only the previous answer leaves no way to perform this update.

Call two states **future equivalent** if they give the same answers after every allowed sequence of edits, including the empty sequence. If there are $K$ such classes, any distinguishable pair can be separated by at most $K-2$ edits. To see this, group states first by their current answers. Then refine the groups according to the groups reached by each possible next edit. If there is a distinguishable pair, we start with at least two groups. Every strict refinement adds at least one group, and once nothing changes no longer sequence helps. The [formal proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Future.lean) distinguishes predicting all future answers from updating the record itself.

Now store $n$ bits and allow writing either value into any slot. Give an attention head $n$ fixed positions of score zero and value one, plus $n$ positions of score $x_i\log 2$ and value zero. Each fixed position contributes 1 to both numerator and denominator. Each variable position contributes only to the denominator, with weight $e^{x_i\log 2}=1+x_i$. The answer is

$$
f(x)=\frac{n}{2n+\sum_i x_i}.
$$

With two bits, the four outputs are $1/2,\,2/5,\,2/5,\,1/3$. Could a fixed linear reader of $(1,x_1,x_2)$ return all four?

<details>
<summary><strong>Fill the missing corner</strong></summary>

The first three outputs determine the affine rule $1/2-(x_1+x_2)/10$. It predicts $3/10$ at $11$, short by $1/30$. A fourth feature $x_1x_2$ with coefficient $1/30$ repairs the answer. Setting bit 1 to zero replaces this feature by zero, while setting it to one replaces it by $x_2$. Both writes are linear on the four stored coordinates. The extra product disappears if the reader can divide.

</details>

[Try the fourteen-bit example](../docs/labs/one-division.html). You can make two memories agree, change the same bit in both, and compare three ways of answering.

<a id="theorem-15-6"></a>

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

<a id="theorem-15-7"></a>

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

A group of size $a$ costs $2^a-1$ beyond the constant. Moving a bit from a group of size $a$ to one of size $b\le a-2$ saves $2^{a-1}-2^b>0$. Thus the minimum requires balanced groups and no extra terms. Conversely, splitting any monomial across the groups realizes it with at most $d$ factors. Finally every function within error less than one of parity has positive correlation with parity. Under uniform independent bits, every term missing even one bit has zero correlation with parity.

</details>

Each layer of binary products can double the degree. For twelve bits the sequence of minimum widths is $4096,127,29,17,13$ at depths zero through four. This counts stored coordinates. Evaluating an arbitrary polynomial on them can still take a great deal of work.

If a particular switch changes much more often than the others, isolating it can be worth the extra storage. The [full argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Depth.md) gives a way to choose the groups from write frequencies. It also asks what changes if we only need correct answers for the next few edits.

### How fragile is one layer?

[Flip a bit in the attention lab](../docs/labs/head-gain.html). Begin with eight switches. All three circuits agree on every input. Now let each head make an error of at most one ten-thousandth. Two of the circuits can give the wrong sign.

In the first two circuits each head takes a weighted average. Its query is fixed. Each visible slot reads at most one bit and has value between $-1$ and $1$. Flipping that bit multiplies the slot's positive weight before normalization by at most $\kappa$ in either direction. The list of slots is fixed. The answer is a constant plus a linear combination of head outputs.

If the output weights are $w_j$, errors of size $\delta$ at the head outputs can add up to exactly $\delta\sum_j|w_j|$. Call the sum of absolute weights the **gain**. We are testing the worst error signs and treating the final mixing as exact.

<a id="theorem-15-8"></a>

> **Theorem 15.8 · The price of an exact answer.** For $n\ge2$ and a finite $\kappa>1$, the smallest possible gain for exact signed parity in this model is
>
> $$
> G_*=2^{n-1}\prod_{j=1}^{n-1}\left(1+\frac{n}{j(\kappa-1)}\right).
> $$
>
> If each head can choose which bit value to favor at each position, this gain takes at least $2^{n-1}$ heads and that many suffice. With no constraint on gain, $n$ heads suffice and are necessary.

<details>
<summary><strong>How the best single head determines the best layer</strong></summary>

Let $\chi=(-1)^{\sum_i x_i}$. The largest possible $|\mathbb E[h\chi]|$ for one head under uniform bits is $1/G_*$. To see why, pool the slots that read the same bit. Assign constant slots to any pool. If a bit is absent the correlation vanishes. Call the bit value with the larger pooled weight $x_i=1$, breaking ties either way. Reversing a bit only changes the sign of the correlation. Normalize the lower weights $a_i$ to sum to one. The weight for bit $i$ is then $a_i+d_ix_i$, with $0\le d_i\le(\kappa-1)a_i$.

Write $h=\sum_i N_i(x_i)/D$, where $D=1+\sum_j d_j x_j$ and $|N_i(x_i)|\le a_i+d_ix_i$. Insert $1/D=\int_0^\infty e^{-uD}\,du$ and sum over the bits. In the term for bit $i$, the two possible numerators combine as $N_i(0)-e^{-ud_i}N_i(1)$. Each other bit contributes a nonnegative factor $1-e^{-ud_j}$. Thus for fixed weights the largest magnitude is attained by slot values $+1$ at zero and $-1$ at one. This maximizes each numerator difference and makes all terms nonnegative.

Now add one to the head output. This leaves its parity correlation unchanged because $\mathbb E[\chi]=0$. Its numerator simplifies to $2\sum_i a_i(1-x_i)$. The term for bit $i$ now contributes $2a_i$ times the factors from the other bits. Increasing each $d_j$ to its allowed maximum can only increase those factors. For each $u$ write $g(a)=1-e^{-(\kappa-1)ua}$. Averaging over the $2^n$ inputs gives the bound

$$
2^{1-n}\int_0^\infty e^{-u}\sum_i a_i \prod_{j\ne i}g(a_j)\,du.
$$

Averaging any two masses $a,b$ increases both $g(a)g(b)$ and $a g(b)+b g(a)$, by monotonicity and concavity. At equal masses substitute $y=e^{-(\kappa-1)u/n}$ and write $b=n/(\kappa-1)$. This gives $2^{1-n}b\int_0^1 y^{b-1}(1-y)^{n-1}\,dy$. Repeated integration by parts yields $2^{1-n}\prod_{j=1}^{n-1}j/(j+b)=1/G_*$. Equality gives, up to sign and bit flips, the head with weights $1,\kappa$ and values $+1,-1$.

The whole answer must have correlation one. At minimum gain every head must therefore maximize this correlation in the required direction. Each maximizing head is a translated copy of the same function on the cube, after transferring its sign to the output weight. Every nonconstant Walsh coefficient of that function is nonzero. To cancel all the intermediate interactions, the combined weights on translations $t$ must be of the form $2^{-n}(C+G_*\chi(t))$. At most half can vanish. Choosing $C=G_*$ uses only even flips. The output constant removes the mean.

For the independent head count, clearing the positive denominators gives a polynomial whose degree is at most the number of heads. It has the sign of parity, so its degree is at least $n$. Conversely, $n$ distinct reciprocal functions of the count together with a constant interpolate all $n+1$ answers. The [complete proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/AttentionGain.md) includes the equality conditions and the case of inexact answers.

</details>

At eight bits and $\kappa=3$ the best gain is $42{,}240$. The resulting error can be $4.224$. Now require every position in a head to use the same two weights and values, one slot per bit. The optimum rises to about $2{,}879{,}082$, and eight heads attain it. We can even calculate which eight settings to use. They occur at the alternating peaks and troughs of a rational Chebyshev function.

The difference grows exponentially with the number of bits. At any fixed ratio cap above one, the $n$th root of the ratio of these two optimal gains tends to a number strictly above two. The [design formula and proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Tied.md) give both growth rates. These are optima over all head counts. At a common head budget the comparison is still open here.

#### Can another layer protect the answer?

In a **routed binary tree**, each pair of children sends its signs to a parent. If the signs agree, it should send $+1$. If they disagree, it should send $-1$. Give each parent time to pull its answer close to a sign before it goes any further. An error that stays within the same small interval at every parent stays there all the way to the root.

For example, two fixed-query heads can combine the incoming values $u,v$ into

$$
y=1-2d\,\frac{\tanh(d/2)}{\tanh(1/2)},\qquad d=(u-v)/2.
$$

When $u=v$ this gives $+1$. Opposite signs give $d=\pm1$ and the answer $-1$. Another head can apply $y\mapsto\tanh(y/2)/\tanh(1/2)$. That map fixes both signs and contracts errors near them. Sixteen repetitions return the error to at most $0.01$ even with the same $0.0001$ error budget after every head. The weight ratio stays below three.

<details>
<summary><strong>Where do the two heads and sixteen repetitions come from?</strong></summary>

Let $A=\tanh(1/2)$ and $m=(u+v)/2$. Give one head scores $(u/2,v/2)$ and the other $(-u/2,-v/2)$. Both use values $(u,v)/1.05$. Their weighted averages are $h_\pm=(m\pm d\tanh(d/2))/1.05$. The combination $1-1.05(h_+-h_-)/A$ is the desired $y$.

If each child is within $0.01$ of its sign, then $|d|\le1.01$. Differentiating $y$ with respect to $d$ gives a slope bounded in magnitude by $2(1.01)/A$. Including both head errors puts $y$ within $0.01(2.02)/A+2.1(0.0001)/A<0.045$ of the right sign.

Use scores $(y/2,-y/2)$ and values $(1,-1)$ for the next head and divide its output by $A$. Within $0.05$ of either sign, the derivative magnitude is at most $1/(2A\cosh^2(0.475))<0.88$. Thus each repetition sends an error $e$ to at most $0.88e+0.0001/A$. After sixteen repetitions the bound is below $0.88^{16}(0.045)+0.0001/(0.12A)<0.01$. Each score has magnitude at most $0.525$, so the ratio of weights is bounded by $e^{1.05}<3$.

</details>

At eight bits this construction uses 126 head evaluations over 51 sequential stages. The flat design at minimum gain uses 128 heads in one stage. The tree pays for routing and extra time. It also gives us a precise way to update an answer. Keep the children, edit one leaf, and recompute only its path to the root.

The [composition proofs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Gates.md) give versions with multiplication, gated activations and RMS normalization. They also show when a change at one token can be hidden by noise throughout an entire attention graph. A trained decoder may use other routes, scales or operations. Finding which route carries a particular edit remains an experimental question.

#### Why do shortcuts help?

Think of a single fact needed twice. A sentence gives the name of a city. A much later sentence asks for its country. In between, the model processes several unrelated details. Two things must go right. The city must remain distinguishable from other cities. The later question must also be able to find it.

A **residual connection** gives a direct way to carry a state across depth. **Attention** gives a way to fetch information across positions, with the source selected by content. A transformer uses both. Neither alone guarantees reliable composition.

For a plain chain $h_{j+1}=F_j(h_j)$, small changes pass through a product of derivatives. If each stage retains 95% of a small change along its path, after a hundred stages the fraction left is $0.95^{100}\approx 0.00592$. An orthogonal map preserves length. A chain of a hundred such maps preserves it too.

A residual block writes $h_{j+1}=h_j+f_j(h_j)$. With a clean shortcut, setting the correction to zero reproduces the earlier computation. The derivative is $I+D f_j$. Both the signal going forward and the gradient going backward have an identity path. The learned branch can still cancel it. This is one reason to control the size of the updates and where normalization is applied.

Gradient size alone can mislead. In the original [ResNet experiments](https://arxiv.org/pdf/1512.03385), the authors saw healthy gradient norms in the deeper plain network, yet it had higher training error than the shallower one. A large gradient may point in an unhelpful direction.

#### Which question is each layer answering?

Carry a small change $v_j$ forward through one derivative $A$. Pull the final question back through the same operation. If $q_{j+1}$ is the gradient of the answer at the next state,

$$
v_{j+1}=Av_j,\qquad q_j=A^\top q_{j+1},\qquad
q_j^\top v_j=q_{j+1}^\top v_{j+1}.
$$

The last number is the effect of our change on the answer. If we want an effect of one and the change shrinks to length $.001$, the reader must grow to length at least $1{,}000$. Even when the change stays large, the reader can grow by pointing across it. That extra component reads disturbances that were never part of the intended change.

<a id="theorem-15-9"></a>

> **Theorem 15.9 · Reading one distinction through a stack.** In a linear stack, let $v_j$ be the nonzero state at stage $j$ produced by a unit task input, with suffix map $Q_j$ from there to the final state. Add errors after each stage, including the last, with $\sum_j\|e_j\|^2\le1$. Over arbitrary real task inputs, the smallest worst-case squared error in recovering that input is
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

The extra cost is zero precisely when each map between measured layers sends directions perpendicular to the current signal into directions perpendicular to the next signal. The [matrix version](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) treats several facts at once. For a nonlinear model the formula applies to a linearization at one example. A finite change of fact needs its own test.

#### Same blocks, different order

[Move one disturbance through two networks](../docs/labs/composition.html). Each block adds or subtracts half of the second coordinate from the first. Both networks have 32 additions and 32 subtractions. They return every input unchanged. On the two inputs $(1,0)$ and $(-1,0)$, the hidden states also agree at every depth across networks.

The first network frequently reverses direction. The second makes long runs. An error arriving in the middle of a run misses the earlier steps that would have canceled its effect.

<a id="theorem-15-10"></a>

> **Theorem 15.10 · When two answers can collide.** Let block $j$ send $(x,z)$ to $(x+d_jz,z)$, with $\sum_jd_j=0$ and $s_j=\sum_{i\le j}d_i$. Now bound every coordinate error separately by $\delta$ after every block. Starting from $(1,0)$ and $(-1,0)$, the first error budget at which two runs can end at the same point is
>
> $$
> \delta_*=\frac{1}{L+\sum_{j=1}^L|s_j-t|},
> $$
> where $t$ is any median of the partial sums $s_j$.

<details>
<summary><strong>How to force a collision and prove it is the first</strong></summary>

The remaining coefficients after block $j$ sum to $-s_j$. Read $x+t z$ at the end. An error at block $j$ therefore enters with coefficients $(1,t-s_j)$. The maximum possible change is $\delta$ times the denominator above. A median minimizes that denominator. Below the threshold the original sign survives.

For the positive input, subtract $\delta_*$ in the first coordinate after each block. In the second coordinate subtract $\delta_*$ at the lower half of the sorted heights and add it at the upper half, ordering tied heights arbitrarily. For odd $L$ use zero at the middle rank. The second-coordinate errors sum to zero. Their effects on the reader all push toward zero. The final state is exactly the origin. Opposite errors take the negative input to the same point.

</details>

<a id="figure-shear_paths"></a>

**[Figure 15.2 · Which ordering amplifies a disturbance?](../docs/ch15.html#fig-shear_paths)**

![For 64 steps of height ½ in runs of 1, 8 or 32, the median heights are 0.25, 2 and 8. The sums of absolute deviations are 16, 64 and 256.](figures/shear_paths.png)

All three paths return to zero. The longest runs give a total deviation of 256. Two answers can then collide at a quarter of the noise needed for alternating steps.

For alternating steps the heights are $1/2,0,1/2,0,\ldots$. Choose the midpoint $t=1/4$. All 64 deviations are $1/4$, so the first collision occurs at $1/(64+16)$. For runs of 32 the heights climb to 16 before descending. Grouping equally distant heights about 8 gives a total deviation of 256.

These are the two default orderings in the lab. Changing the order also changes the condition number on the positive spectrum of the training loss Hessian from $1.125$ to $22.375$ when every matrix entry is trainable and the model fits a specified squared-error task exactly. The [derivation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) gives the hypotheses and explains why this local calculation cannot predict an entire training run.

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

Write a table with the settings of one branch on the rows and all possible completions on the columns. Two settings may be identified precisely when their rows agree. In a tree of bilinear merges, the span of the columns gives the functions of those settings that the message has to carry. A rank-one table needs one coordinate. The two possible unmatched bits give independent rows and need two.

Now let every message have expected squared length at most one on clean inputs. Add independent centered noise with covariance $zI$ after every message, including the leaves. The root reports its answer without an extra disturbance. Choose the best possible weights for each tree, requiring the exact clean answer. [Change the noise and watch the best tree change](../docs/labs/selectivity.html).

<a id="theorem-15-11"></a>

> **Theorem 15.11 · When to finish a pair.** Among all bilinear binary trees on these four inputs, finish both pairs separately when $0<z<(\sqrt{17}-1)/8$. Above this threshold, finish one pair and read the other two bits one at a time. Both arrangements are optimal at the threshold. Their difference in mean squared error, chain minus balanced, is $z(1-z-4z^2)$.

<details>
<summary><strong>How to compare every tree</strong></summary>

For this task a cut splitting $b$ pairs has rank $r=2^b$ and equal nonzero singular values after probability weighting. Each complete pair contributes a rank-one factor. Each split pair contributes a scaled identity. The [proof for general trees](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) shows that the optimal allocation on such a cut divides the unit power evenly among its $r$ required directions. In coordinates where the clean second moment is the identity, a disturbance then contributes $rz$ times the identity. The two children are independent. Their second moments multiply at a normalized merge, which has orthonormal rows.

So each leaf starts at $q=1+2z$. Multiply the child numbers at a merge and add $rz$, except at the root where we just multiply. Subtract the clean second moment, one, to get the squared error. Joining a matched pair gives $A=q^2+z$. Joining unrelated bits gives $q^2+4z$ and increases the cost. A triple always splits one pair. There are just two shapes, giving best errors $A^2-1$ and $(Aq+2z)q-1$. Subtraction gives the claim.

</details>

<a id="figure-message_trees"></a>

**[Figure 15.3 · When does a deeper tree give a smaller error?](../docs/ch15.html#fig-message_trees)**

![In a bilinear tree on four independent bits, compare two completed pairs, a chain starting with one completed pair, and two crossed pairs. The answer is 2 when both comparisons hold and 0 otherwise.](figures/message_trees.png)

Finishing both pairs first wins at z = 0.1. The chain wins at z = 0.5. Splitting both pairs in the first merges requires width four and loses at both noise levels.

For example, at $z=0.1$ the leaf factor is $q=1.2$. Completing a pair gives $A=1.54$. The first tree has error $1.54^2-1=1.3716$. At $z=0.5$, $q=2$ and $A=4.5$. Now the chain gives $(4.5\cdot2+1)2-1=19$, $0.25$ less than the first tree.

The deeper tree has to keep an unfinished comparison alive. What does it gain? Errors from parallel branches can multiply when they meet. An error on an ancestor of another noisy node adds to the earlier error, without multiplying it. Thus any one product of errors uses a set of nodes in which no node is above another. Such a set is called an **antichain**. A chain has fewer places for products of errors to arise, at the cost of carrying the unfinished comparison.

With $m$ pairs the first change happens at a variance asymptotic to $\log(11/6)/(5m)$. Even a small disturbance per message can matter on a large task. A second example in the [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) needs only width two for exact computation. A different tree using width four beats every width-two tree under noise.

#### What can we learn from a network we already have?

Consider two messages $(u,a)$ and $(v,b)$, with $a=b=0$ on every clean input. The reader returns $uv+2ab$. If you change $a$ alone, nothing happens. The same goes for $b$. Change them together and you discover an interaction that none of the clean examples revealed.

<a id="theorem-15-12"></a>

> **Theorem 15.12 · The sibling test.** In a bilinear tree computing a nonzero finite task exactly, assume independent, full-support inputs and independent centered isotropic disturbances of positive variance at every nonroot message. For each message, project its clean coordinate functions onto the required task functions using the input probabilities. Call the span of the resulting message vectors its active space. The excess noise cost from reading outside those spaces vanishes exactly when every sibling pair passes one test. Replacing the two messages by arbitrary vectors must give zero output whenever either replacement is perpendicular to its active space, for every clean outside setting.

<details>
<summary><strong>Why testing neighbors can detect distant interactions</strong></summary>

Expand the output in the added errors. Each product involves branches with no ancestor relation. Different products are orthogonal in expectation because some centered disturbance occurs in only one of them. In each product the part of its coefficient tensor outside the product of the active spaces contributes a separate squared norm, weighted by the corresponding variances.

Vanishing of all those terms implies the sibling test. Conversely, passing each sibling test also places each single-message reader in its active space, by inserting the other sibling's clean value. These readers span the active space by the task rank at that cut. Thus pulling any active reader back through a merge puts it in the tensor product of the two child spaces. Begin with the entire output space and repeat down the tree. Every product coefficient has the required support. The [full derivation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) gives a second-moment calculation that avoids listing the products.

</details>

An audit can separate three costs. Did the message leave power unused or spend it on an irrelevant function? Did it distribute the remaining power poorly among the necessary functions? Did a later merge read noise from an extra direction? In this model a minimum-width network can remove all three costs at once. Weight sharing, extra paths and nonlinear decisions can change the answer.

#### Which heads can share keys?

A query decides between two visible keys using their score difference. That difference equals the log ratio of the two attention probabilities, with any fixed bias accounted for. What would it cost to have two heads use the same keys?

Pick a reference key $k_0$. A **key contrast** is a difference $k_i-k_0$. In each head $h$, make a table with one row for each possible query $x$ and one column for each contrast $i$, ordered the same way across heads. Enter every dot product before the usual division by $\sqrt d$. Assign positive probabilities $p_h(x)$ to all queries and positive probabilities $p(i)$ to all contrasts, using the same contrast probabilities in every head. The weighted table is
$$M_h[x,i]=\sqrt{p_h(x)p(i)}\,q_h(x)^\top(k_i-k_0).$$
The matrix $M_h^\top M_h$ records how the different comparisons vary together across queries. If we include all pairs instead, the differences must agree with one another. For example, the score for $i$ against $j$ must equal the score for $i$ against 0 minus the score for $j$ against 0.

<a id="theorem-15-13"></a>

> **Theorem 15.13 · Sharing keys without an extra noise cost.** Fix width $d$, positive head weights and the product grid just described, with common contrast probabilities. Allow arbitrary query and key tables that preserve the clean scores of these comparisons. Give the query and key difference independent centered isotropic noise with fixed positive variances, common across heads. A group can share keys exactly if its vertically stacked score table has rank at most $d$. Among feasible groups, the optimal average squared error in log attention odds equals the separate optimum exactly when all $M_h^\top M_h$ agree.

<details>
<summary><strong>What is forced on the key side</strong></summary>

Choose positive head weights $a_h$ summing to one. Stack the tables $\sqrt{a_h}M_h$ vertically to form $M$. Sharing gives $M=QK^\top$ with $d$ columns per factor, so the rank is at most $d$.

Conversely, at rank at most $d$ use a singular value decomposition, padding the factors with zero columns if necessary. Divide the query rows of $Q$ by $\sqrt{a_h p_h(x)}$ and the contrast rows of $K$ by $\sqrt{p(i)}$. With the reference key set to zero, the latter rows give the keys themselves. For an all-pairs table the columns of this $K$ lie in the row space of $M$, so after undoing the weights they obey the same difference identities as the scores. Thus we can again recover the keys from the contrasts against 0.

For query and key-difference variances $z_q,z_k$, the mean squared error is

$$
z_q z_k+\frac{z_k\|Q\|_F^2+z_q\|K\|_F^2}{d}.
$$

This follows by expanding the noisy dot product and averaging the three uncorrelated error terms. The balanced singular value factorization minimizes the numerator. Every minimizing key factor satisfies $KK^\top=\sqrt{z_k/z_q}(M^\top M)^{1/2}$, as shown by [completing squares](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md). A tie with separate heads requires a common factor optimal for each head, forcing equal right Gram matrices. Conversely when the Grams coincide the stack has that same Gram, so the balanced factorization gives a tie.

</details>

[Try three heads](../docs/labs/selectivity.html#sharing). One reverses every strict preference of the first head. Those two can share for free under the stated measure. A third head merely swaps which comparison is strong. It has the same singular values as the first and costs more to pair with it.

This is a test for the choice of source. The value read from that source still needs a separate test. The calculation allows arbitrary vectors at the dot product. A fixed position rule or projection layer can restrict which vectors a model can produce. A real quantizer can also change its noise when we change the size of the signal. The [code and proofs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) include the approximate solution when a clean score table cannot fit.

### Can a task force a residual stream?

Give a machine three numbers, say $(3,5,2)$. A command asks it to double one number and leave the others alone. The machine has two paths. A **shared path** does the same calculation for every command. The other gets to send **one real number** through a continuous encoder that can inspect all three inputs. A decoder turns that number into a correction, which the machine adds to the shared result.

Ask it to double the first number. One solution copies $(3,5,2)$ and adds $(3,0,0)$. Another starts at $(6,10,2)$ and subtracts $(0,5,0)$. The first machine reads the requested number. The second reads its neighbor. Both can handle either of the first two commands on every input.

[Try the third command](../docs/labs/overlap.html). For the second machine to produce $(3,5,4)$ it needs the correction $(-3,-5,2)$. As the input varies, those three numbers vary independently. One continuous number cannot carry them all.

Could a more ingenious shared calculation survive all three commands?

<a id="theorem-15-14"></a>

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

Fix the other blocks. The map from the two requested blocks to their pair of codes is a continuous injection in dimension $2r$. The invariance of domain theorem says that a continuous injection between open sets of the same Euclidean dimension has open image. Here each code pair therefore has a neighborhood of attainable code pairs. Vary the remaining blocks a little. The resulting code pair is still in the original slice's image. Since the two requested blocks are determined by that code pair, its preimage on the original slice must be the original point. Thus the code pair is unchanged. Connectedness extends this conclusion to every setting of the other blocks.

Now pair $i$ first with $j$ and then with a third index $k$. The code $E_i$ depends only on $(x_i,x_j)$ and only on $(x_i,x_k)$. It must depend on $x_i$ alone. The difference $H(x)-x$ can therefore be calculated from any one block alone. The blocks vary independently, so the difference is constant. The anchor makes it zero. The correction recovers the requested block, proving the last assertion.

</details>

The three commands identify the function computed by the common path in every exact implementation with these resources. An identity function could still be implemented by several operations. Without the anchor, a constant can move between the branches. On a finite input list a lookup table can defeat the dimension argument.

If the small reader is a weighted average of the original blocks, with nonnegative weights summing to one and the same allowed range in every block, try an input where all blocks equal $z$. The reader has to return $z$. Since it depends only on the requested block, it must return that block on every input. When that block lies outside the convex hull of all the others, the entire weight has to land on it. We can identify the retrieved value more often than we can identify the weights.

[The general three-task test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) uses ranks of observable differences to decide whether an arbitrary common function is unique for three feasible linear tasks. It also gives a stability estimate for imperfect doubling.

#### What changes if each block is one bit?

Run all eight binary inputs through the same three commands. Give each branch two possible messages. Subtract the answers to commands 1 and 2. The common calculation cancels, leaving $(x_1,-x_2,0)$. The two messages must identify all four possibilities for $(x_1,x_2)$. There are only four message pairs, so changing $x_3$ cannot change either message.

Repeat with commands 1 and 3. The first message is now independent of $x_2$ as well. It can only rename $x_1$. The same holds for the other two messages. The shared calculation must copy the input, up to a constant offset that disappears if we require $H(0)=0$.

<details>
<summary><strong>Finite alphabets and a bound when some answers are wrong</strong></summary>


Form $X=(X_1,X_2,X_3)$ by drawing each block independently and uniformly from a finite set of $q_i$ vectors. Distinct values in each block have distance at least $d>0$. Write $P_i x$ for the vector retaining only block $i$. Suppose the output for command $i$ is

$$Y_i(x)=H(x)+D_i(E_i(x)),$$

where $H$ is shared, $E_i$ sees all three blocks, and $E_i$ can send at most $q_i$ different symbols. There are no continuity or linearity assumptions. On a common set $G$ of probability at least $1-\delta$ assume all three Euclidean errors satisfy

$$\|Y_i(x)-x-P_i x\| \le \varepsilon < d/4.$$

Then, padding unused symbol sets if needed, there exist bijections $\pi_i$ and one constant vector $b$ such that

$$\Pr(G\ \text{and}\ E_i(X)\ne\pi_i(X_i))\le\delta,$$

$$\Pr(\|H(X)-X-b\|>3\varepsilon)\le \min(1,5\delta,3\delta+9\delta^2).$$

For zero error on the whole product, each code is exactly a renaming of its addressed block and $H(x)=x+b$. With errors, $\delta$ bounds the probability of missing at least one command on a common example. Three separately reported accuracies give a union bound on that probability. The theorem is deterministic on the specified distribution. Fitting a finite sample alone gives no guarantee on unseen inputs.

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

#### What one extra symbol buys

With only commands 1 and 2, take $H(x)=x+P_1x+P_2x$. A branch reads the other block and subtracts it. On the binary cube, command 3 would then require eight different correction values.

With three commands on binary inputs and just **one extra symbol per branch**, take $H(x)=x$ except at $(1,1,1)$ where $H(1,1,1)=(0,0,0)$. Each branch sends its addressed bit on ordinary inputs and symbol 2 on the exception. At symbol 2 the decoder returns $(1,1,1)$ plus a unit vector in the requested coordinate. This gives the correct answer even on the exception. The shared calculation now differs from the identity despite the anchor $H(0)=0$. A branch with two bits of physical storage can implement this example. The [binary check](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/recordings/cube.py) uses the same construction with its exception at the origin. There $H(0)=(1,1,1)$, and the third symbol subtracts that vector.

A vector of 128 floating-point numbers has far more than two possible values. Applying the conclusion to a neural cache would require a separate bound on distinguishable messages. The same program enumerates the necessary two-message condition on all 255 nonempty subsets. Passing that condition alone does not construct decoders.

[Check the eight inputs and the message counts](../docs/records.html#three-finite-commands).

#### What if we never specified two paths?

Give the same block a register $x$ and a command $a$ at each step. The command supplies an increment $v(a)$. We only inspect the raw register after a fixed number of steps. Could the block be doing something else in the middle?

<a id="theorem-15-15"></a>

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

Call the difference between the actual step and its intended update its error. We can arrange for any two chosen transitions to be the first and last steps of a word of length $L+1$. Fix the first transition. Set all middle increments to zero except the last middle increment. The first $L$ steps give a continuous map of that free increment within a bounded distance of a translation. To see why this reaches every state, write the map as $z\mapsto z+c+e(z)$, with $\|e(z)\|\le\varepsilon$. For any target $y$, the continuous map $z\mapsto y-c-e(z)$ carries the closed ball of radius $\varepsilon$ about $y-c$ into itself. Brouwer's fixed point theorem gives a point with $z+c+e(z)=y$. Aim it at the start of the chosen last transition.

Subtract the error sums on the two overlapping windows of length $L$. The middle errors cancel. Any two step errors are therefore within $2\varepsilon$ of each other. Comparing one step with the average along a word starting there gives the bound $(2-1/L)\varepsilon$. This settles $L=2$ and shows that varying one increment can reach any next state by the same fixed point argument.

For $L\ge3$ let $h$ be the error on a chosen step from $x$ to $y$, $c$ on a return to $x$ and $t$ on a loop at $x$. The three sums $A=h+(L-1)t$, $B=2h+c+(L-3)t$ and $C=c+(L-1)t$ each come from a legal word of length $L$. Use $Lh=A+(L-1)(B-C)/2$ and the triangle inequality. The [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) constructs examples attaining the bounds.

</details>

At zero error the update must add the requested increment. The task can specify that increment by giving the address of a packet and asking the machine to add or subtract its contents. The theorem uses every starting state and arbitrary real increments. Neither a single prompt nor successful training at one sequence length establishes those hypotheses.

#### What crosses overlapping paths?

Suppose a reader gets two averages of packets $u$ and $v$. The first is $3u/4+v/4$. The second is $u/4+3v/4$. Multiply the first reading by $1.5$ and subtract half the second. The unwanted packet cancels.

Now add disturbances of size at most $0.05$ to the two reads. If each can change separately, the worst error in that calculation is $0.10$. If both inherit the very same disturbance, the two coefficients combine to one and the error is $0.05$.

The rule for a linear graph is to **give each original packet or disturbance one column**. At a merge add the incoming coefficient rows with their local weights. A copied value keeps its column on every path. Only after the paths have met do we measure its effect. A pair of indistinguishable inputs can then certify that a proposed reader is optimal.

For nonlinear merges we can instead ask which possible future answers the entire live state must determine. Advancing a step restricts the list to futures beginning with that step. This one rule explains why the timing of a question matters. To return $x+v_j$ or $x-v_j$ after the sign arrives, the state must support both answers. Their half-sum gives the old register $x$, and their half-difference gives $v_j$. For independently variable $d$-dimensional packets, continuous encoding needs $2d$ coordinates at that cut if the address is known. If any of $n$ addresses could still be requested, it needs $(n+1)d$. Count every bypass and cache that can still supply the answer.

The [composition note](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Channels.md) gives the full rule for finite controls, a test for a prescribed graph and a path bound that does not deteriorate with depth. The rule distinguishes a value traveling along several paths from several independently chosen values.

#### Can two heads do what one cannot?

[Change the number of packets, the allowed weight ratio and the noise](../docs/labs/overlap.html#pool). Keep the old register intact. An **addressed read** must deliver a requested packet using only weighted averages of the original vectors. Each packet is free to range throughout the closed unit ball. Within each head the largest weight is at most $R$ times the smallest. Each reading can be disturbed separately by a vector of length at most $\eta$.

<a id="theorem-15-16"></a>

> **Theorem 15.16 · The price of reading an address.** Allow arbitrary continuous softmax weights within that ratio budget, even weights depending on packet contents. Let $n\ge2$, $R>1$, $A=R/(R+n-1)$ and $B=1/(1+(n-1)R)$. For one head the smallest worst-case error over all such readings and decoders is
>
> $$\min\left\{1,\frac{1-A+\eta}{A}\right\}.$$
>
> With two or more heads the minimum is
>
> $$\min\left\{1,\frac{\eta(2-A-B)}{A-B}\right\}.$$
>
> The decoder can know the address but receives no extra information about the packets.

<details>
<summary><strong>Why extra heads cannot beat this bound</strong></summary>

With one head put weight $A$ on the target and divide the result by $A$. With two heads give the target weights $A$ and $B$, sharing the remaining weight equally among the distractors in each. If the readings are $Y_A,Y_B$, the estimate $((1-B)Y_A-(1-A)Y_B)/(A-B)$ cancels the distractors. These constructions give the stated bounds. Guessing zero costs at most one.

For a matching lower bound call the claimed error $t$. Put the requested packet at $tu$ for an arbitrary unit direction $u$. With one head sweep all distractors together from $-u$ to zero. The coefficient along $u$ starts at most $At-(1-A)\le\eta$ and ends nonnegative, so somewhere a disturbance can bring the reading to zero.

With two or more heads put every distractor at $-tu(A+B)/(2-A-B)$. These vectors fit in the ball since $A+B\le1$. Every possible head has target weight between $B$ and $A$. Thus every reading has length at most $t(A-B)/(2-A-B)\le\eta$. All can be erased. Opposite unit directions now give identical observations and opposite targets of length $t$.

</details>

With no noise and a finite ratio greater than one, two heads can recover the exact packet even though neither head puts all its weight on the target. They can do it by subtraction. With noise the price of that subtraction matters. The [proofs and tests](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) cover different budgets per head and specify when optimal heads must take opposite extremes. Actual Transformers also learn value projections and share parameters across positions. Those additional constraints need their own tests.

<a id="section-can-we-find-the-shared-path-without-drawing-it-first"></a>

#### Can we find the shared path without drawing it first?

Give the machine an old value $x$ and three numbers $a,b,c$. Let it fill four cells with any continuous functions of those four numbers. Ask for B. The machine can open two cells. It can choose the second after seeing the first. **Only then** do we tell it whether we want $x+b$ or $x-b$. The other cells are now out of reach.

If $x=10$ and $b=3$, the possible answers are 13 and 7. Their average is 10. Half their difference is 3. So before the sign arrives those two cells must already determine both values.

Draw a dot for each cell and an edge for each pair the machine reads. [Try a star, a chain and a triangle](../docs/labs/cells.html). Where did we tell the machine which dot should be the old value?

<a id="figure-read_graphs"></a>

**[Figure 15.4 · Which two cells can a request use?](../docs/ch15.html#fig-read_graphs)**

![The requests need (x, a), (x, b) and (x, c). A star has a center shared by all three. A chain has two shared cells. A triangle has three.](figures/read_graphs.png)

Exact recovery forces a private cell for each requested value. With four cells and three requests, only the star has a private end on every edge.

<a id="theorem-15-17"></a>

> **Theorem 15.17 · Two reads force a star.** Let $x,v_1,\ldots,v_n$ be independently variable real vectors of dimension $d$, with $n\ge2$. A continuous encoder fills $n+1$ cells of $d$ coordinates each. Given $i$, a deterministic reader may inspect at most two cells before learning the sign. Its only data come from those reads. If it always returns $x\pm v_i$ exactly, the pairs are fixed across inputs. After renaming cells, request $i$ always reads cells $0$ and $i$. Cell $0$ depends only on $x$. Cell $i$ can depend only on $(x,v_i)$.

<details>
<summary><strong>How two reads leave only one possible graph</strong></summary>

The two possible answers recover $(x,v_i)$. Together the requests recover the entire input. By invariance of domain, storage is a homeomorphism onto an open region of the cell space.

Fix an input and one request. Vary all the unread cells slightly, keeping the read values fixed. The reader takes exactly the same steps. Inverting storage gives inputs with the same $(x,v_i)$. At most $(n-1)d$ coordinates can vary independently there. So the reader must open two distinct cells. The dimensions now match. Invariance of domain again says these variations cover a neighborhood within the set of inputs fixing $(x,v_i)$.

Thus the entire read transcript is locally constant on that set. The set is connected, so the transcript is constant there. Why must the *pair of indices* also stay fixed when $(x,v_i)$ changes? For each unread cell we just found a change of the other inputs that moves it. By continuity the same change still moves it at nearby inputs. A read cell could never move that way. Hence all unread cells remain unread nearby. Connectedness gives one pair throughout.

Now a cell shared by two requests can depend only on their common input $x$. No edge can have two shared ends, since then it could never supply its own $v_i$. Choose one private end per edge. These consume $n$ distinct cells. Every other end must be the one remaining cell.

</details>

The graph alone leaves room to mix the stored values. Both $(x,a+x,b+x,c+x)$ and $(2x,a,b,c)$ work. Can the task rule out the mixing? Add a request for $a\pm b$ and one for $b\pm c$, each with the same timing. Every value now appears with at least two different partners. A cell used with two partners can depend only on that one value. The [general proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) shows why the same renaming of cells works across every request. This is one way to design tasks that make individual features identifiable.

The same argument leads to a practical test for more general linear requests. Count how many independent real numbers each request needs. Suppose the read budget equals that count for every request. If a continuous encoding with adaptive reads can solve them all exactly, a suitable **linear encoding with fixed read sets** can do it too, even with extra cells. The storage map may have to change. The [rank test and construction](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) use intersections of the spaces of requested measurements. The [technical proof for extra cells](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Adaptive.md) explains how to remove the assumption of smoothness.

#### When can a chain imitate a star?

Allow a small error. Put the following four numbers along a chain, with $|x|,|a|,|b|,|c|\le1$ and $0<\delta\le1/2$.

$$
a,\qquad x+\delta b,\qquad x-\delta b,\qquad c .
$$

Read consecutive pairs for A, B and C. At the ends, use the inner cell as an estimate of $x$. The error is at most $\delta$. In the middle, average the readings to obtain $x$ and divide their difference by $2\delta$ to recover $b$ exactly. If each reading can be disturbed separately by $\eta$, that last operation can turn $\eta$ into $\eta/\delta$.

<a id="theorem-15-18"></a>

> **Theorem 15.18 · The cost of avoiding the center.** Keep the continuous encoder, two reads and late sign of Theorem 15.17. Allow extra cells, fix one pair per address and ignore unused cells. For vectors in the closed unit ball, the graphs permitting arbitrarily small positive worst-case error are precisely the forests. Exact solutions require a disjoint union of stars. If an edge has two shared ends and the encoder and answer maps have Lipschitz constants $K$ and $L$ in the maximum over block norms, the uniform error satisfies
>
> $$
> \varepsilon\ \ge\ \frac{1}{1+KL}.
> $$

<details>
<summary><strong>Why a cycle fails and a chain must amplify</strong></summary>

Any $s$ requests together must approximate $x$ and their $s$ values, by the average and half-difference trick. A cycle gives only $s$ cells. Borsuk–Ulam on the boundary of the product of $s+1$ unit balls gives opposite inputs with identical readings. At least one block has norm one, ruling out error below one. Conversely, choose a root in each tree, store $x$ there and add a tiny multiple of the next packet as you move along each edge. The difference recovers that packet. The parent's accumulated error can be made arbitrarily small on a finite tree.

At zero error a fixed read pair determines $(x,v_i)$. Fixing all other packets gives a continuous injection of the two open balls into a space of the same dimension. The open-image argument of Theorem 15.14 makes those two cells independent of the other packets, first in the interior and then by continuity on the boundary. A cell shared by two requests depends only on $x$. No request can have two shared ends and still recover $v_i$. This leaves disjoint stars. Conversely, store $x$ at each center and the corresponding packet at each leaf.

For the gain bound, change the middle packet between two opposite unit vectors with everything else zero. Each endpoint is used by another request. That other request has exactly enough space for its own two blocks. The [collision argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) bounds each endpoint's movement by $2K\varepsilon$. The answer to the middle request must move by at least $2-2\varepsilon$ and can move by at most $2LK\varepsilon$. Rearranging gives the bound.

</details>

The chain above has $K=1+\delta$ and $L=1/\delta$. It attains the leading constant as $\delta$ tends to zero. A useful experiment is to test accuracy again after a controlled perturbation of the stored values.

#### Can we force the update itself?

There is a different way to expose a hidden computation. Run a fixed sequence of commands and read the result. Run it again with **one more command**. In both runs the machine starts from the same input. Suppose we can do this for every initial value. We never observe the intermediate states inside either run.

<a id="theorem-15-19"></a>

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

Put the two experiments together. A command supplies fresh values, selects an address and eventually reveals a sign. At zero error, Theorem 15.19 identifies an additive update in the reader's coordinates. If the machine prepares the step in the cells of Theorem 15.17 before seeing the address and has no other data path, the late sign also identifies which cells it must read. The only addition we specified was in the answers. The internal arithmetic, the encoding of each value and the physical implementation of the reads were left open.

These guarantees concern the stated continuous models. A cache accessible outside the counted cells, a reader that can inspect every key for free, or an experiment limited to a finite set of prompts changes the argument.

#### Which changes can the reader detect?

Think again of the two networks at the start of this chapter. Observing the output for every input told us their product, but it could not tell us the middle scale. In the two-box problem we gained information by transferring one fact and keeping the other fixed. In the cell problem we gained information by withholding the sign. Each experiment placed an extra demand on the same stored state.

For a proposed coordinate change in a trained network, first compare logits *before* rounding on the same inputs. Record the largest absolute logit difference, the mean KL divergence and how often the winning token changes. A discrepancy here calls for checking normalization, position rotations and shared weights, especially whether the output matrix still shares the input embeddings. Passing these tests on a sample cannot establish an algebraic identity on all inputs.

Now round the two models. In the first example, undoing the scale of $1{,}000$ could never restore a weight rounded to zero. [Chapter 16](#chapter-16) asks when a rounding rule respects the same changes of coordinates as the network.

<a id="section-sources-and-contributions-for-chapter-15"></a>

#### Sources and contributions for Chapter 15

**What we contribute.** The chapter uses balancing to choose coordinates at a transformer layer (15.1). It gives a placement rule for nested feature spaces and a minimum-energy construction for two readers (15.2–15.3), including how to recover the cost of storing the raw features. In the handwriting experiment the improved gain bound certified no additional median decisions.

The edit theorem counts directions of unavoidable error (15.4). The companion notes give the tree test and the example with integer coefficients. The loop test uses the exposed axes of a tensor (15.5). The write results (15.6–15.7) compare readout rules for a memory with exact linear updates.

For 15.8, the head count is due to Rajaraman, Sundaram and Tesfaye. We calculate the largest parity coefficient, the resulting gain, optimal settings and error budgets for a tree. The stack results (15.9–15.10) apply estimation and reachability to readers and residual updates. The tree and attention results (15.11–15.13) concern wiring, a local test for unwanted responses and the cost of sharing keys under specified noise models.

The last group (15.14–15.19) asks when commands force a common path, an additive update or a particular read pattern. The finite version after 15.14 uses a product distribution and a common set of successful inputs. The formal checks cover future equivalence, distinguishing words, the combinatorial covering bound and the finite star count after the topological step. Priority for the specific formulations is unsettled.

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

<a id="chapter-16"></a>

## Chapter 16 · Quantization Is a Discrete Decision Problem
### *Rounding a weight, compensating for the error and deciding where to spend a bit*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-16)

#### What moves when a weight doubles?

A file format offers three values, $-1,0,1$. Round $0.4$ to the nearest one. Now multiply $0.4$ by two, round, then divide the result by two. The first calculation gives zero. The second gives $1/2$. Doubling the weight moved it past the boundary at $0.5$.

What would happen if we doubled the permitted values too?

<a id="figure-quantizer_grid"></a>

**[Figure 16.1 · What happens to the rounding boundaries?](../docs/ch16.html#fig-quantizer_grid)**

![On the grid {−1, 0, 1}, 0.4 rounds to 0. Doubling the point gives 0.8, which rounds to 1 and returns to 0.5. Double the grid too and 0.8 rounds to 0 again.](figures/quantizer_grid.png)

Rescaling the point and the grid together preserves which codeword wins. Rescaling only the point can change the decision.

Try $w=0.25$ and then $w=0.26$. The figure sends ties to zero, so the first two rows agree at $0.25$. On the next step doubling only the weight crosses the boundary. For every $1/4<w\le1/2$, the original grid returns zero and the rescaled calculation returns $1/2$.

A **codebook** $\mathcal C$ lists the vectors a quantizer may store. For a finite nonempty codebook in $\mathbb R^n$ and positive definite matrix $M$, let
$$P_{\mathcal C,M}(w)=\arg\min_{c\in\mathcal C}(w-c)^\top M(w-c).$$
This is the set of all nearest codewords. For an invertible change of coordinates $G$, use $M'=G^{-\top}MG^{-1}$ so that corresponding displacements have equal cost.

<a id="theorem-16-1"></a>

> **Theorem 16.1 · When rounding respects a coordinate change (`Q.DISC-A`).** The equality
> $$P_{\mathcal C',M'}(Gw)=G P_{\mathcal C,M}(w)$$
> holds for every $w$ if and only if $\mathcal C'=G\mathcal C$.

**Proof.** If every codeword moves with the input, the two lists of costs agree entry by entry because
$$(Gw-Gc)^\top M'(Gw-Gc)=(w-c)^\top M(w-c).$$
Conversely, take $w=c$ for any $c\in\mathcal C$. Its only nearest codeword is itself. The equality then forces $Gc\in\mathcal C'$. For any $c'\in\mathcal C'$ take $w=G^{-1}c'$ and reason in reverse. This gives both inclusions. $\square$

Even with equal sets, a program that returns one value must make corresponding choices at ties. On our three-level grid the reflection $G=-1$ maps the codebook onto itself. Would choosing the larger codeword at each tie respect reflection?

<details>
<summary><strong>Test the two midpoints</strong></summary>

The larger nearest codeword at $0.5$ is 1. At $-0.5$ it is 0. Reflecting the first answer gives $-1$, so this tie rule breaks the symmetry. Choosing the codeword closest to zero resolves both ties consistently on this grid.

</details>

<a id="section-what-happens-in-a-model-file"></a>

#### What happens in a model file?

In the [llama.cpp block layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h), `IQ2_XS` stores 256 weights together using a shared half-precision scale, packed subscales and discrete vector codes. Permuting hidden units can change which weights share a scale. A rotation can also introduce correlations that diagonal `imatrix` statistics omit. A format with a fixed set of encodings need not contain the transformed codebook.

The following results come from the `Qwen/Qwen3-4B` study. Each column reports the change in WikiText-103 perplexity relative to the stock encoder for that format. Positive numbers mean higher perplexity. The unquantized BF16 model scored 14.0373. That score is a reference, separate from the controls used to compute the percentages.

| Change before native quantization | `IQ2_XS` | `IQ3_XXS` | Additional issue |
|---|---:|---:|---|
| SwiGLU permutation | +7.84% | +2.10% | Grouping can change |
| Weight RMS equalization (F1) | +0.43% | +0.038% | Small changes in both tests |
| AWQ-style scaling (F2) | Unreported | +2.62% | One format reported |
| Norm folding | +288.7% | +88.8% | Untying added 0.778 GB |
| Signed Paley | +283.3% | +66.4% | File grew by 0.778 GB |
| Block Hadamard | +1362.6% | +137.7% | File grew by 0.778 GB |

In a separate PyTorch comparison at 3.0 bits per weight, an orthogonal Hadamard transform with one-dimensional `PA-GPTQ` reduced perplexity from 13.569 to 13.030, a 3.97% decrease. This comparison has its own control. The three largest increases above also came with a larger file. The theorem gives a mechanism by which rounding can change. These measurements alone cannot isolate the effect of the rotation, and the native control perplexities are needed for comparisons across formats.

#### Can the next weight repair the first one?

Consider a linear response $w_1x_1+w_2x_2$ with centered inputs of unit variance and correlation $0.99$. If the inputs were identical, adding the entire rounding loss of $w_1$ to $w_2$ would preserve the response. How much should we add when they differ slightly?

Set $\delta_1=w_1-q_1$ and change the second weight to $w_2+\Delta_2$. The residual is $\delta_1 x_1-\Delta_2 x_2$. Write $H=\mathbb E[xx^\top]$. Completing the square gives
$$\mathbb E[(\delta_1 x_1-\Delta_2 x_2)^2]=H_{22}\left(\Delta_2-\frac{H_{12}}{H_{22}}\delta_1\right)^2+\underbrace{\left(H_{11}-\frac{H_{12}^2}{H_{22}}\right)}_{S_1}\delta_1^2.$$

| Increment to the second weight | Squared error in units of $\delta_1^2$ |
|---|---:|
| $0$ | $1$ |
| $+0.99\delta_1$ | $1-0.99^2=0.0199$ |
| $-0.99\delta_1$ | $1+3(0.99)^2=3.9403$ |

The **Schur complement** $S_1$ measures the variance left after the best *linear* prediction of $x_1$ from $x_2$. This need not equal the conditional variance. The second weight is still free. If we round it too, the first square returns, with a useful interpretation.

Suppose both weights are $0.4$ and our codebook is still $\{-1,0,1\}$. Direct rounding gives $(0,0)$. Which pair does sequential rounding with compensation choose?

<details>
<summary><strong>Work out the second rounding decision</strong></summary>

First set $q_1=0$. The new second weight is $0.4+0.99(0.4)=0.796$, so $q_2=1$. The second rounding residual is $-0.204$. The total error is
$$0.0199(0.4)^2+(-0.204)^2=0.0448.$$
Direct rounding leaves $0.4(x_1+x_2)$, with mean square $0.16(2+2\cdot0.99)=0.6368$. For a separate check, the compensated pair leaves $0.4x_1-0.6x_2$, with mean square $0.16+0.36-2(0.4)(0.6)(0.99)=0.0448$.

</details>

#### How does compensation work across a matrix?

GPTQ rounds one weight at a time, adjusting unrounded weights to reduce reconstruction error on calibration inputs. The two-sided version also compensates across output rows. [Chen, Hoefler and Alistarh](https://arxiv.org/abs/2607.27042) give a two-sided adaptive rounding algorithm. Here we calculate the loss for a specific order of updates (`Q.2`).

Write $W$ for the original $m\times n$ weights and $Q$ for their rounded values. Let $H$ weight errors across input columns and $\Gamma$ across output rows, both positive definite. We measure
$$L(Q)=\operatorname{tr}\big(\Gamma(W-Q)H(W-Q)^\top\big).$$
Take upper triangular inverse Cholesky factors $U^\top U=H^{-1}$ and $V^\top V=\Gamma^{-1}$. Define $S_j=U_{jj}^{-2}$ and $\widetilde S_i=V_{ii}^{-2}$. The name Kronecker-GPTQ comes from the shape of this metric. If we stack the columns of $W-Q$ into a single vector, its quadratic cost uses the **Kronecker product** $H\otimes\Gamma$. Block $j,k$ equals $H_{jk}\Gamma$, so it couples columns $j$ and $k$. A pivot $S_j$ is the remaining cost after the later columns have done all they can to compensate for column $j$. The same interpretation applies to $\widetilde S_i$ for rows.

1. Begin with a working copy of $W$. When starting row $i$, save its current values as $b$. Copy $b$ into a separate working row $a$ and process columns from left to right.
2. At column $j$ round the current $a_j$ to $Q_{ij}$. Set $\delta_{ij}=a_j-Q_{ij}$ and subtract $\delta_{ij} U_{jk}/U_{jj}$ from each later $a_k$.
3. After completing the row, subtract $(V_{i\ell}/V_{ii})(b-Q_{i,:})$ from each later working row $\ell$. Move on to the next row.

The $\delta_{ij}$ measure errors against *updated* entries. For any choices of rounded values under this feedback rule,
$$L(Q)=\sum_{i,j}\widetilde S_i S_j\,\delta_{ij}^2.$$

<details>
<summary><strong>Why the row and column pivots multiply</strong></summary>

Set $E_{ij}=\delta_{ij}/(V_{ii}U_{jj})$. Each earlier column $j$ contributed $\delta_{ij}U_{jk}/U_{jj}$ to the difference between $b_k$ and the value at rounding. Including the final error at $k$ gives $b-Q_{i,:}=V_{ii}E_{i,:}U$. Each earlier row $a$ contributed $V_{ai}E_{a,:}U$ to the difference between the original row and $b$. Summing gives $W-Q=V^\top E U$. Now $UHU^\top=I$ and $V\Gamma V^\top=I$, so
$$L(Q)=\operatorname{tr}\big((V\Gamma V^\top)E(UHU^\top)E^\top\big)=\|E\|_F^2.$$
The two sets of pivots follow by substituting for $E_{ij}$.

</details>

On 15 synthetic problems with $24\times32$ weight matrices at 3 bits, the project reported a maximum relative discrepancy of $1.26\times10^{-14}$ in double precision. The reported quadratic loss was 56% lower than for one-dimensional GPTQ and 84% lower than for rounding to nearest. The identity accounts for the loss of a given sequence of choices. A different sequence could do better.

#### Which layer gets the extra bit?

Every pivot satisfies $0<S_j\le H_{jj}$. Two matrices can have identical diagonal entries and quite different pivots, as the correlation example shows. The product $\prod_j S_j=\det H$ does not determine the sum. A diagonal matrix can have arbitrarily small determinant and still satisfy $\sum_j S_j=\operatorname{tr}H$.

In the `Q.2b` example two layers with identical weights both had trace 64. Their pivot sums were 2.95 and 64. The two allocations below used the same average of 2.5 bits per weight.

| How the layers were priced | Bits for the correlated layer | Bits for the isotropic layer | Measured GPTQ loss |
|---|---:|---:|---:|
| Errors before compensation | 3 | 2 | 4.6586 |
| Errors after compensation | 2 | 3 | 1.0354 |

Reversing the allocation cut the loss by a factor of 4.50 in this example. Equal traces alone would give no reason to choose either allocation.

#### Can a rotation change the pivots?

Return to $P=\operatorname{diag}(9,1)$ and $Q=I$ from Chapter 15. Here $Q$ again denotes the downstream metric. In the original basis the two pivots of $P$ sum to 10. A rotation can produce
$$\widetilde P=\begin{pmatrix}7&\sqrt{12}\\\sqrt{12}&3\end{pmatrix}.$$
Check its trace and determinant. The eigenvalues are still 9 and 1, but the pivots are now $7-12/3=3$ and $3$. Their sum is 6. With product 9 they cannot have a smaller sum.

<details>
<summary><strong>The minimum in any dimension (Q.8)</strong></summary>

For positive definite $P,Q$ under unrestricted invertible changes of coordinates, define
$$J_{\rm comp}=\frac{\operatorname{tr}(\widetilde Q)}{d}\sum_j S_j(\widetilde P).$$
Apply the arithmetic–geometric mean inequality to the eigenvalues of $\widetilde Q$ and the pivots of $\widetilde P$. Their respective products are the two determinants, so
$$J_{\rm comp}\ge d\det(\widetilde P\widetilde Q)^{1/d}=d\det(PQ)^{1/d}.$$
Take $M=RQ^{1/2}$. This makes $\widetilde Q=I$ for every orthogonal $R$. The geometric mean decomposition of Jiang, Hager and Li provides a rotation $R$ giving equal triangular diagonal magnitudes in the required elimination order, hence equal Schur pivots. Both inequalities are then equalities.

Chapter 15's minimum for $J_{\rm row}$ divided by this minimum equals $(\operatorname{AM}(\sigma)/\operatorname{GM}(\sigma))^2$, where the two means use the Hankel singular values. A rotation chosen to equalize pivots after balancing can leave $\widetilde Q$ nonscalar. In that case it misses the second equality condition.

</details>

In this example the lowest cost for the marginal noise models was 8. The compensated model reaches 6 because the second weight is allowed to respond to the first error. The two numbers refer to different procedures.

There is a further cost when a continuous repair must be rounded again. In the `PA-AM` test, projecting a ridge correction on the SwiGLU `down_proj` back onto the discrete two-bit GGML codebook raised validation KL from 0.35524 to 0.39048. A local quadratic loss by itself has no way to say how much the final token probabilities will change. In the next chapter an encoder improves reconstruction on every one of 252 tensors. What happens to the model’s predictions?

<a id="section-sources-and-contributions-for-chapter-16"></a>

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

<a id="chapter-17"></a>

## Chapter 17 · The Token That Was Almost Invisible
### *How calibration weights affect attention, token probabilities and answer choices*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

[Sources and contributions](#sources-and-contributions-for-chapter-17)

#### Where did the reconstruction test go wrong?

We compressed `Qwen/Qwen3-4B` twice in the `IQ2_XS` format. Both files used 1,348,143,104 bytes. Both encoders saw the same 32,768 calibration tokens from five domains. The stock encoder, `L`, used `llama-quantize --imatrix`. Our encoder, `encE`, adjusted later weights to compensate for earlier rounding errors, using blocks of 256, a rank-32 Woodbury correction and subgroup refinement.

For a matrix of weight errors $E$, the usual calibration test averages squared output errors over input vectors $x_t$. The second-moment matrix $H_0$ makes this calculation inexpensive.
$$\frac1N\sum_t\|Ex_t\|^2=\operatorname{tr}(EH_0 E^\top),\qquad H_0=\frac1N\sum_t x_t x_t^\top.$$

Which file would you use? First look only at the reconstruction tests.

| Test | Result for `encE` relative to stock |
|---|---|
| Calibration (`C`) | Error fell 52.7%. All 252 tensors improved. |
| Held-out reconstruction (`V_short`) | Error fell 46.9%. All seven tensor types improved. |

Now ask the model to predict words. On `V_short` the mean KL divergence from the teacher rose 18.4%, from 0.57246 to 0.67791. WikiText-103 test perplexity rose from 20.82 to 32.55. The reconstruction error fell on unseen examples even as both measures of word prediction got worse. Where did the extra errors occur?

We changed one family of tensors at a time. Key projections (`attn_k`) accounted for about 1.5% of the weights. Changing only those to `encE` increased `V_short` KL by 26.52%. In a separate test on the longer validation set `V`, using `encE` everywhere except the keys reduced KL by 21.09%, from 0.55493 to 0.43787. The two tests point to the key projections. They use different evaluation sets, so their percentages cannot be subtracted to estimate the effect of a single change.

#### How much weight did the first token receive?

Look at layers 32 through 35. Away from sequence starts, relative key error before normalization fell from 0.233 to 0.179, and cosine similarity after normalization rose from 0.9697 to 0.9820. At the start of a sequence the cosine similarity fell from 0.982 to 0.849.

There were 13 sequence starts in 32,768 tokens, about 0.04%. That counts tokens. The trace of $H_0$ counts **squared input lengths**. Suppose the root mean square of a starting vector is one tenth that of an ordinary vector, as estimated here. What fraction of the trace belongs to those 13 positions?

<details>
<summary><strong>Compare the two denominators</strong></summary>

In units where an ordinary vector has squared length one, a starting vector contributes about $0.1^2=0.01$. The share is
$$\frac{13(0.1)^2}{32{,}755+13(0.1)^2}\approx3.97\times10^{-6}\approx0.0004\%.$$
Counting the positions alone overstates their share of the trace by a factor of about 100. The trace share describes the calibration metric. It says nothing directly about attention probabilities.

</details>

A position that repeatedly attracts a large fraction of attention is called an **attention sink**. A single poorly reconstructed key there can affect many later predictions. To see when this happens, hold the query and the values fixed. For a head with scores $q_u^\top k_t/\sqrt d$, probabilities $\alpha_{ut}$ and output $o_u=\sum_{t\le u}\alpha_{ut}v_t$, the derivative for $t\le u$ is
$$\frac{\partial o_u}{\partial k_t}=\frac{\alpha_{ut}}{\sqrt d}(v_t-o_u)q_u^\top.$$
Indeed, increasing one score increases its own weight and takes weight from every other position. The net change points from the current average toward $v_t$. Even a high-weight key has zero first-order effect if $v_t=o_u$, or if its perturbation is perpendicular to the query.

Chapter 10 gives the RMSNorm derivative $DN(k)=I/r(k)-kk^\top/(d\,r(k)^3)$ before learned gains. A tangential change scales by $1/r(k)$. Here the key entering normalization is the *projected* vector, whereas the trace above measures the projection's *input*. A small input norm alone does not determine this amplification.

<details>
<summary><strong>From a local weight change to token KL (Q.2-PULLBACK)</strong></summary>

Let $e=\operatorname{vec}(E)$ and let $z_u$ denote the logits at position $u$. Write $p_u=\operatorname{softmax}(z_u(W))$ for the teacher probabilities. At the teacher logits the gradient of the forward KL vanishes and the Hessian is $F_u=\operatorname{diag}(p_u)-p_up_u^\top$. This follows by differentiating the log of the sum of exponentials. With locally bounded third derivatives and fixed nonnegative weights $w_u$, Taylor expansion gives
$$\sum_u w_u D_{\rm KL}\big(p_u\Vert\operatorname{softmax}(z_u(W+E))\big)=\tfrac12\sum_u w_u(J_u e)^\top F_u (J_u e)+O(\|e\|^3).$$
For a shared linear layer the logit Jacobian satisfies $J_u e=\sum_t B_{ut}Ex_t$, where $B_{ut}$ carries a local output change at $t$ to the logits at $u$ through the rest of the network. The quadratic metric on $e$ is therefore $\sum_u w_u J_u^\top F_u J_u$. Substitution produces cross terms between uses of the same weight. The reconstruction test adds separate squares and ignores those terms. The expansion is local, so at low precision the higher-order remainder also deserves attention.

</details>

#### How can we give sequence starts a larger share?

Split the original calibration tokens into three groups. The body begins at position 4, the start is position 0, and the early prefix consists of positions 1 through 3. In group $g$, compute $H_g=N_g^{-1}\sum_{t\in g}x_t x_t^\top$. Assume each group has positive trace. Scale all three matrices to the body trace $\tau=\operatorname{tr}H_{\rm body}$, then choose positive weights $\omega_g$ summing to one.
$$H_\omega=\sum_g\omega_g\,\frac{\tau}{\operatorname{tr}H_g}H_g.$$
The mixture has trace $\tau$. Each group receives exactly its assigned share. In particular,
$$\operatorname{tr}(E H_\omega E^\top)=\sum_g\omega_g h_g(e),\qquad h_g(e)=\tau\frac{\sum_{t\in g}\|Ex_t\|^2}{\sum_{t\in g}\|x_t\|^2}.$$
This is trace normalization (`Q.2-SINK-A`). How should we choose the shares?

Suppose we can bound the effect of each group on the output we care about. Write $A_g e$ for its contribution to the linearized response. The constant $L_g$ measures how large that response can be relative to the group's reconstruction error.

<a id="theorem-17-1"></a>

> **Theorem 17.1 · A bound for a weighted calibration loss (`Q.2-SINK-B`).** Suppose $Ae=\sum_g A_g e$ and $\|A_g e\|\le L_g\sqrt{h_g(e)}$. Then
> $$\|Ae\|^2\le\left(\sum_g\frac{L_g^2}{\omega_g}\right)\left(\sum_g\omega_g h_g(e)\right).$$
> If every $L_g>0$, the first factor has unique minimum $(\sum_gL_g)^2$ at $\omega_g=L_g/\sum_j L_j$.

**Proof.** Bound $\|Ae\|$ by the sum of the group norms. Apply Cauchy–Schwarz to the vectors with entries $L_g/\sqrt{\omega_g}$ and $\sqrt{\omega_g h_g(e)}$. For the minimum, apply it again with second vector $\sqrt{\omega_g}$. Equality now requires $L_g/\omega_g$ to be constant. $\square$

Minimizing the first factor need not minimize the whole bound. In the experiment we chose the weights $(0.65,0.25,0.10)$ for body, start and early prefix without measuring optimal $L_g$. The `Gnomon v2.1` encoder also shrank off-diagonal terms by 20%, using
$$H_{\rm reg}=0.80H_\omega+0.20\operatorname{diag}(H_\omega),$$
where $\operatorname{diag}$ keeps just the diagonal in a matrix of the same size.

With this change restricted to `attn_k`, validation KL on `V` was 0.46670, down 15.90% from 0.55493. WikiText-103 perplexity fell 6.46%. Applied across all 36 layers, the block and rank-32 Nyström approximation with Woodbury updates gave KL 0.35524. The full matrix gave 0.32951. Thus the smaller method recovered $(0.55493-0.35524)/(0.55493-0.32951)\approx88.59\%$ of the full matrix's improvement. The reported ratio of full to approximate metric memory ranged from 8.9 to 33.8.

<a id="section-what-happened-on-the-held-out-questions"></a>

#### What happened on the held-out questions?

The study reserved 100,000 next-token positions (`T`) across code, math, multilingual text, prose and scientific writing. It also measured WikiText-103 test perplexity and answers to 500 MMLU-Pro questions. In the table, a positive KL reduction favors the new encoder. Brackets give the reported 95% intervals in percent. A negative perplexity change favors the new encoder.

The last two columns report the change in accuracy in percentage points, the paired counts of gains and losses, the mean change in answer log-probability margin in nats, and the study's decision on the comparison. The four stock comparisons match serialized bytes exactly. The files in the three Unsloth comparisons differ in size.

| Format | Comparator | Byte change | Mean KL reduction | Perplexity change | MMLU-Pro change, gains/losses, margin | Decision |
|---|---|---:|---:|---:|---|---|
| `IQ2_XXS` | Stock `L` (1.241 GB) | 0 B | 37.96% [33.0, 42.9] | −20.55% | +4.4 pp, 43/21, +7.18 | Pass |
| `IQ2_XS` | Stock `L` (1.348 GB) | 0 B | 25.00% [23.4, 26.7] | −6.90% | +6.6 pp, 49/16, +5.30 | Pass |
| `Q4_K_M` | Stock `L` (2.491 GB) | 0 B | 21.47% [19.0, 23.9] | −4.00% | +3.8 pp, 25/6, +0.75 | Pass |
| `IQ3_XXS` | Stock `L` (1.664 GB) | 0 B | 25.10% [23.6, 26.6] | −3.71% | −3.6 pp, 30/48, −1.17 | **Fail** |
| `IQ2_XXS` | Unsloth `U` | −8.7 MB | 40.11% [34.8, 45.3] | −25.92% | +3.2 pp, 55/39, +10.73 | Pass |
| `IQ3_XXS` | Unsloth `U` | −4.2 MB | 30.83% [29.5, 32.2] | −8.96% | +1.2 pp, 29/23, +0.71 | Pass |
| `Q4_K_M` | Unsloth `U` (`Q4_K_XL`) | −49.1 MB | 16.01% [13.3, 18.7] | −1.83% | +1.0 pp, 18/13, +0.52 | Pass |

<a id="section-when-can-a-lower-kl-hide-a-wrong-answer"></a>

#### When can a lower KL hide a wrong answer?

<a id="figure-fig06_attention_sink"></a>

**[Figure 17.1 · Did a better KL score protect the answer?](../docs/ch17.html#fig-fig06_attention_sink)**

![Did a better KL score protect the answer?](figures/fig06_attention_sink.png)

All four formats reduced mean KL across five domains. IQ3_XXS cut it by 25.10% and still lost 3.6 percentage points on MMLU-Pro-500, missing the guardrail.

For `IQ3_XXS` against stock `L`, mean KL fell 25.10% and perplexity fell 3.71%. Yet 30 answers became correct and 48 became incorrect. The accuracy change was $(30-48)/500=-0.036$, a loss of 3.6 percentage points. This failed the study's preregistered decision criterion. The separate two-sided sign test on the 78 discordant pairs gives $p=0.0535$. A study can reject a candidate for missing a performance target even when the test does not reach the 5% significance level.

The tie distribution below appears in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). We use it to check when a lower average KL can still hide a changed answer.

<a id="theorem-17-2"></a>

> **Theorem 17.2 · The first tie (`Q.KL-FLIP`).** Let $p$ be a positive distribution with unique leader $p_1$ and runner-up $p_2$. The smallest forward KL that allows any competitor to tie or beat the leader is
>
> $$
> \min_{q:\,\exists j>1,\,q_j\ge q_1}D_{\mathrm{KL}}(p\Vert q)
> =p_1\log\frac{2p_1}{p_1+p_2}+p_2\log\frac{2p_2}{p_1+p_2}.
> $$

**Proof.** Apply the arithmetic case of [Theorem 14.1](#section-how-much-loss-buys-a-change-of-rank) with one group containing every answer and one required rival. Here $p$ denotes the original distribution. Only the two largest masses are averaged. $\square$

The **decision margin** is the winning score minus its nearest rival. For $p=(0.52,0.45,0.03)$ the distribution $(0.485,0.485,0.03)$ reaches the tie at just 0.00253 nats. If the logits change by $\delta$, any pairwise margin changes by at most $\max_j\delta_j-\min_j\delta_j\le2\|\delta\|_\infty$ (`Q.MARGIN`). These are tests for one distribution or one decision. The mean token KL in the table was measured on a separate set of texts.

#### Where should we spend the available bytes?

The `Gnomon-RD` allocator used a mixed-integer linear program to distribute bits across tensors. At exactly the `L_IQ2_XS` byte count, its held-out `T` KL rose by a reported 9.16%, from 0.45781 for the uniform `Gnomon v2.1` encoder to 0.49972. The 27B three-tier reallocations also increased KL by 12.9% to 16.9%. The extra true loss incurred by following an approximate objective is called **surrogate regret**. We can bound it when we know how far the approximation can err on every feasible allocation.

<a id="theorem-17-3"></a>

> **Theorem 17.3 · Choosing an allocation using a surrogate (`Q.RD`).** Let $a^*$ minimize the true loss $L$ and let $\widehat a$ minimize the surrogate $\widehat L$ over the same nonempty feasible set $\mathcal A_B$. If $\sup_{a\in\mathcal A_B}|L(a)-\widehat L(a)|\le\epsilon$, then $L(\widehat a)\le L(a^*)+2\epsilon$.

**Proof.** Pay for prediction error once at the selected allocation and once at the true optimum.

$$
L(\widehat a)\le\widehat L(\widehat a)+\epsilon
\le\widehat L(a^*)+\epsilon\le L(a^*)+2\epsilon.
$$

One possible source of error is the interaction between tensors (`Q.JOINT`). Let $v_i$ be the first-order response to the error $e_i$ in tensor $i$, measured in the output metric. For the local KL approximation above, let $J_{u,i}$ map a change in tensor $i$ to the corresponding first-order change in the logits at position $u$. Stack the vectors $\sqrt{w_u/2}\,F_u^{1/2}J_{u,i}e_i$ over positions to form $v_i$. The quadratic part of the loss is
$$\left\|\sum_i v_i\right\|^2=\sum_i\|v_i\|^2+2\sum_{i<j}\langle v_i,v_j\rangle.$$
Pricing the tensors separately omits the last sum. If no uniform error bound is available, the theorem gives no numerical guarantee. A regression by itself does not identify which term caused it.

The speed comparison needs its own measurement too. On the 35B MoE suite, `Gnomon-KL-IQ1M-10.82 GB` ran 20.98% faster at prefill and 5.85% faster at decode than the smaller 10.34 GB `IQ1_M`. In that test, ordering by size would have picked the slower model.

#### Lab F · Which codeword protects the first position?

Take one input $(0.1,0)$ and 2,500 copies of $(0,1)$. The reference weight is $(1,-1)$. The first candidate $(-1,-1)$ reproduces every ordinary output but reverses the first one. The second candidate $(1,-1.1)$ preserves the first output but changes every ordinary one. The trace share of the first input is about 0.0004%, as in the estimate above. The lab uses two-dimensional inputs so we can follow the entire calculation.

Assign the first coordinate a fraction $\omega$ of the trace. How far must the slider move before rounding changes? Predict the threshold from the two squared errors.

<a id="figure-sink"></a>

**[Figure 17.2 · When does the quantizer change its mind?](../docs/ch17.html#fig-sink)**

![When does the quantizer change its mind?](figures/sink.png)

In the 2,501-token lab, give the first coordinate a fraction ω of the trace. The codeword that flips the sink costs 4ω and the one that preserves it costs 0.01(1 − ω). At ω = 1/401 the costs tie. Just below the tie the last token gives the first token 0.0004 of its attention. Just above it the share is 0.9885.

The two costs are $4\omega$ and $0.01(1-\omega)$. They cross at $\omega=1/401$, about 0.249%. Inside `read_attn` the key has coordinates $(k,s)$, where $k$ is the weighted input and $s$ is the sum of the input coordinates. The score is six times the first coordinate after RMS normalization with zero stabilizer. The function returns the attention share of position zero for every prefix.

<a id="lab-f"></a>

```python
import numpy as np

# One vector of length 0.1 and 2,500 of length 1.
X = np.tile([0.0, 1.0], (2501, 1))
X[0] = [0.1, 0.0]
w = np.array([1.0, -1.0])
# Candidate 0 changes the first position. Candidate 1 changes the rest.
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
`Sink trace=0.0004% | ref=0.9849 | unweighted=0.0004 | rescued=0.9885`

With the first codeword all 2,501 positions have the same normalized first coordinate. The first position gets exactly $1/2501$ of the last token’s attention. With the second codeword, its share is within 0.005 of the reference. Here the group matrices are diagonal, so the shrinkage step does nothing. The change comes entirely from reweighting.

In the original study, the revised encoder used the same calibration tokens and existing `llama.cpp` kernels. The reported `TG128` throughput ratios were close to one for the measured stock comparisons. Reusing this test set to choose another weighting would turn it into development data. A new comparison needs fresh texts and questions.

One key can affect many token predictions. A weight in a looped network can affect the same prediction at several depths. Chapter 18 follows those contributions to see when they add and when they cancel.

<a id="section-sources-and-contributions-for-chapter-17"></a>

#### Sources and contributions for Chapter 17

**What we contribute.** The project isolates a key-projection failure and tests a three-stratum, trace-normalized calibration rule with diagonal shrinkage. The chapter reports matched-byte comparisons alongside a decision guardrail that failed despite lower KL and a separate allocation experiment that regressed.

##### Earlier and related work

- [Shlezinger and Eldar (2021), Deep Task-Based Quantization](https://doi.org/10.3390/e23010104). They design a quantized measurement system for a downstream task. In this chapter we quantize model weights and check which individual decisions change at the same storage cost.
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

<a id="chapter-18"></a>

## Chapter 18 · When a Transformer Thinks Twice
### *Shared weights, repeated errors and what a second pass can read*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]` · `[OPEN]`

[Sources and contributions](#sources-and-contributions-for-chapter-18)

If a model reads its own work, a small change can reach the answer more than once. Begin with a rounding error, or go straight to [the eighteen tokens that reverse a sign](#what-should-we-measure-on-each-pass).

### What happens to a rounding error on the second pass?

Run the same update twice, starting at $h_0=0$.
$$h_{s+1}=a h_s+b.$$
Suppose the stored value of $b$ is too large by $\epsilon$. On the first pass the state is too large by $\epsilon$. On the second pass the old error is multiplied by $a$ and the new error adds another $\epsilon$.

| Update | Error after two passes | Squared error |
|---|---:|---:|
| $h\mapsto h+b$ | $2\epsilon$ | $4\epsilon^2$ |
| $h\mapsto -h+b$ | $0$ | $0$ |
| $h\mapsto 2h+b$ | $3\epsilon$ | $9\epsilon^2$ |

The stored error is identical in all three rows. The effect depends on what the next pass does to the previous state.

In a transformer it can be attractive to reuse a trained block. This saves the space for another set of weights but still costs another evaluation. We will ask how to [store the weights](#can-two-passes-use-the-same-indices), [choose a stopping time](#how-many-passes-should-we-run) and [share a reader](#when-can-two-passes-share-a-smaller-reader). The last two experiments ask [whether the model uses a new path](#does-the-model-use-the-extra-pass) and [what it can still read when a sign arrives](#what-must-stay-available-until-the-sign-arrives).

#### Does turning through the same angle mean doing the same work?

For nonzero states $h,h'$ with angle $\theta$, the law of cosines separates a change in length from a change in direction.
$$\|h'-h\|^2=(\|h'\|-\|h\|)^2+2\|h\|\|h'\|(1-\cos\theta).$$
For instance, with equal lengths the second term accounts for the entire step. The direction of the turn could still be different for every input.

The project's `EXT-5` scan grouped the 64 layers of `Qwen/Qwen3.8-27B` into 16 consecutive blocks of four. For middle blocks `M04` through `M11` it reported angular shares from 88.8% to 98.2%. Block `M_9` had a reported share of 98.20% and a turn of $24.18^\circ$. Early and late blocks showed larger changes in length or in vocabulary scores. The scan motivates looking at middle blocks. The summary does not specify how the shares were averaged. Nor does the scan test whether two such blocks implement interchangeable maps.

For a simple version of the storage obstruction (`L.2`), suppose one reader needs $r$ independent scores and a second needs $r$ more in a disjoint row space. A shared linear bank must have width at least $2r$ by the stacked rank in Theorem 15.3. An angle measured on one trajectory cannot tell us that rank. We will return to this question using saved reader matrices.

#### How do the errors add?

Let $e$ be a shared weight perturbation. The Jacobian $J_s$ describes the effect at the final output of changing just the copy used at pass $s$. The chain rule includes all later passes in $J_s$. To first order, the total change is $\sum_{s=1}^T J_s e$. Write $v_s=J_s e$ and assume at least one $v_s$ is nonzero.

When the contributions consistently reinforce one another, we see **coherent error**. The **coherence ratio** (`L.4` and `Q.10`) compares the actual squared length of this sum with the sum of squares.
$$\mathcal R_T=\frac{\|\sum_s v_s\|^2}{\sum_s\|v_s\|^2}=1+\frac{2\sum_{s<t}\langle v_s,v_t\rangle}{\sum_s\|v_s\|^2}.$$
The ratio lies in $[0,T]$ by Cauchy–Schwarz. The lower endpoint means complete cancellation. At the upper endpoint every $v_s$ is the same vector. A value of one means the cross terms sum to zero, even if individual terms are large. This is the shared-use calculation of Chapter 17 (`Q.JOINT`) with a pass index in place of a tensor index.

For four uses of `M_9` at 3 bits, the project measured $\mathcal R_4=2.548$ for tied errors and $1.023$ for independent passes. The ratio of these two statistics is 2.49. Comparing absolute losses also requires the denominator in each experiment.

An early test (`EXT-14A`) alternated two stochastic 3-bit approximations. Relative to the tied 3-bit baseline, the project reported an 81.2% reduction in excess negative log likelihood (NLL). The two approximations took 4.58 bits per weight after packing. They incurred about 4.5 times the KL divergence of ordinary deterministic rounding at 4.00 bits per weight. This suggests a different question.

### Can two passes use the same indices?

Store one index $q_i\in\{0,\ldots,15\}$ per weight. On odd passes read $c^A_{q_i}=\mu_{q_i}+v_{q_i}$. On even passes read $c^B_{q_i}=\mu_{q_i}-v_{q_i}$. Setting $v=0$ gives a tied table. The list of indices occupies the same space either way. A file comparison must also count the decoder tables and metadata.

Suppose two targets, 0 and 1, share index 0. The best tied value is their midpoint. But suppose the first target uses the odd passes three times as heavily as the even ones, and the second does the reverse. Can we find two values $a,b$ for that single index?

<details>
<summary><strong>Solve for the values read on odd and even passes</strong></summary>

We need $3a+b=0$ and $a+3b=4$. The first equation gives $b=-3a$, so $a=-1/2$ and $b=3/2$. Their midpoint is still $1/2$.

| Target | Odd share | Even share | Tied result | Paired result |
|---|---:|---:|---:|---:|
| $0$ | $3/4$ | $1/4$ | $1/2$ | $-3/8+3/8=0$ |
| $1$ | $1/4$ | $3/4$ | $1/2$ | $-1/8+9/8=1$ |

If both targets split their weight equally between passes, both would see the same midpoint. It is the difference in their use of the two passes that makes this possible.

</details>

For a general linearized model with fixed indices, let $Z_q$ carry the common table to the output, and $D_q$ carry the alternating offsets. Thus $Z_q$ adds the odd and even contributions, and $D_q$ subtracts them. To fit a desired output $y$ we minimize
$$L_q(\mu,v)=\|Z_q\mu+D_qv-y\|^2.$$
Write $P_Z$ for orthogonal projection onto the column space of $Z_q$. Set $r=(I-P_Z)y$ and $D_\perp=(I-P_Z)D_q$.

Which part of $D_q$ can improve the fit? [Frisch and Waugh](https://doi.org/10.2307/1907330) and [Lovell](https://doi.org/10.1080/01621459.1963.10480682) give the regression rule. First remove what the tied table can already fit, both from the target and from the proposed corrections.

<a id="theorem-18-1"></a>

> **Theorem 18.1 · Partial regression for alternating tables (`U.L3-A`).** For unrestricted real tables and fixed indices,
> $$L_{\rm tied}^\star(q)-L_{\rm paired}^\star(q)=\|P_{D_\perp}r\|^2.$$
> Here $P_{D_\perp}$ projects onto the column space of $D_\perp$. The gain is positive precisely when $D_\perp^\top r\ne0$.

**Proof.** For a fixed $v$, fitting $\mu$ removes the component of $y-D_qv$ in the column space of $Z_q$. We are left with $r-D_\perp v$. Fitting $v$ removes the projection of $r$ onto the remaining columns. Pythagoras gives the reduction in squared error. This is [partial regression](https://arxiv.org/pdf/2307.00369v1#page=8). Using column spaces lets us keep the formula even when two columns coincide. $\square$

**Example · Seventeen targets, sixteen indices (`U.L3-B`).** Take the integers $w_i=i$, $0\le i\le16$. Now let the assignment of indices vary. At least two targets must share an index. For two targets separated by $b$, their midpoint leaves total squared error $b^2/2\ge1/2$. Pair 0 with 1 and give each remaining target its own exact index. This attains $1/2$.

The paired table reaches zero. Give targets 0 and 1 the odd-pass shares $3/4$ and $1/4$ from the calculation above. Use $c^A_0=-1/2$ and $c^B_0=3/2$ at their shared index. The other targets split their weight equally between passes and read the same integer from both tables. The two passes read different values from the same indices. [Check the lower bound and both constructions in Lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean).

**A test by swapping the tables.** Hold $\mu$ fixed, put $r_0=Z_q\mu-y$ and write $L(t)=L_q(\mu,tv)$. Swapping the tables sends $v$ to $-v$. Expanding both squares gives
$$L(1)-L(-1)=4\langle r_0,D_qv\rangle.$$
A positive difference favors the swapped order in this model. If the two orders tie, the alternating table can still have a cost through $\|D_qv\|^2$.

#### Lab G · What do the nine bytes contain?

The 17 four-bit indices occupy 68 bits. Packing them takes nine bytes including four bits of padding. The code stores the two tables separately in arrays. For four passes, split each odd share evenly between passes one and three and each even share between passes two and four.

<a id="lab-g"></a>

```python
import numpy as np

# Targets 0 and 1 use the same index. All others have their own.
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
print(f"Lab G | Tied: L={T_loss:.1f}, R4={R_tied:.1f} | Paired: L={P_loss:.1f}, R4={R_paired:.1f} | bytes={len(blob)}")
assert T_loss == 0.5 and P_loss == 0.0 and abs(R_tied - 3.2) < 1e-12
```

`Lab G | Tied: L=0.5, R4=3.2 | Paired: L=0.0, R4=0.0 | bytes=9`

For the tied table, the first target receives errors $3/16,1/16,3/16,1/16$. The second receives $-1/16,-3/16,-1/16,-3/16$. The total squared error is $1/2$ and the sum of individual squares is $5/32$, giving $\mathcal R_4=3.2$. In the paired case the errors are nonzero on individual passes but sum to zero.

<a id="section-what-happened-at-equal-file-size"></a>

#### What happened at equal file size?

The project tested the `down_proj` matrices of `M_9`, about 356.5 million weights, on 24 held-out WikiText-103 blocks of 512 tokens each, numbered 100 through 123. Each comparison used 183,828,768 serialized bytes, about 4.125 bits per weight. In a separate packing audit, 64 of 64 tested pages round-tripped exactly at a payload of 4.000 bits per weight with prefix code lengths 3, 4 and 5. A payload rate and a complete file size answer different questions.

The study reports KL ratios for `PQ4_Q10_ALT` under two settings labeled $\alpha=0.30$ and $\alpha=1.00$. The public summary does not specify what $\alpha$ controls. Compare methods within each column. Ratios below one favor the alternating table. Each entry divides its KL by that of the named comparator.

| Comparator | $\alpha=0.30$ | $\alpha=1.00$ |
|---|---:|---:|
| Tied rounding to nearest (`TIED_RTN4`) | 0.9249 | 0.9211 |
| Tied GPTQ (`TIED_GPTQ4`) | 0.8858 | 0.8900 |

Against `TIED_RTN4`, the KL comparisons favored the alternating table on 17 of 24 blocks at $\alpha=0.30$ (reported $p=0.00295$) and 18 of 24 at $\alpha=1.00$ ($p=0.00972$). At $\alpha=1.00$, NLL fell by 0.00690 ($p=0.0212$).

A closer comparison fits a single table to the data (`TIED_FIT16`). At $\alpha=1.00$ this changed NLL by $-0.000017$ relative to rounding to nearest ($p=0.417$). Relative to the fitted table, the alternating method reduced block-output mean squared error $E_H$ by 3.67%, KL by 2.35% and NLL by 0.00688. NLL improved on 19 of 24 blocks (Wilcoxon $p=0.00175$, one-sided exact sign test $p=0.00331$).

Other paired methods gave different results. Ignoring cross-pass terms (`PQ4_MARGINAL`) gave 1.0165 times the KL of `TIED_RTN4`. A coupled Schur method reduced NLL by 0.01153 while its KL ratio was 1.0019. Its 16-block calibration set leaves the source of that difference uncertain. These are measurements on one block's down projections. Extending them to all 64 layers would require another experiment.

### How many passes should we run?

Suppose each pass gives another noisy reading of an initial state. If we can discard a reading for free, collecting one more can never increase the best possible estimation error. A required update to a drifting state has a different cost. We will keep the two errors separate.

**Observability** asks whether clean readings determine the starting state. For the linear system $x_{s+1}=Ax_s$ and $y_s=Cx_s$, stack the observations (`U.L4-A`).
$$\mathcal O_T=\begin{pmatrix} C\\CA\\\vdots\\ CA^{T-1}\end{pmatrix},\qquad \ker\mathcal O_{T+1}\subseteq\ker\mathcal O_T.$$
Each extra reading can only remove ambiguities. Once an entire new block of rows adds no direction, the row space is closed under multiplication by $A$. Every future block stays in that space. This is the Krylov plateau. Repeating a reading can still reduce variance.

Take $A=\operatorname{diag}(\rho,1)$ with $\rho>1$, $C=I$, and observations with centered noise of identity covariance across coordinates and times. Write $S_T=\sum_{s=0}^{T-1}\rho^{2s}$. Separately, suppose a drift variable starts at $d_0=0$ and obeys $d_{s+1}=\rho d_s+\sigma\xi_s$ with independent centered unit-variance innovations independent of the observations. Every additional pass requires another drift update.

The two ingredients are standard. More readings shrink the [error of the initial estimate](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=20). Running the drift update again [propagates its variance](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4). When does the second cost exceed the first saving?

<a id="theorem-18-2"></a>

> **Theorem 18.2 · A stopping rule for this drift model (`U.L4-B`).** Define risk as the expected squared error of the least-squares estimate of $x_0$ from $T$ observations plus $\mathbb E[d_T^2]$. Then
> $$R_T(\sigma)=\frac1T+\frac1{S_T}+\sigma^2 S_T.$$
> For $\sigma>0$ the earliest minimizing depth $T^\star(\sigma)$ is the first integer $T\ge1$ for which
> $$\sigma^2\ge h_T,\qquad h_T=\frac{1}{S_T S_{T+1}}+\frac{1}{T(T+1)\rho^{2T}}.$$
> Such a depth always exists.

**Proof.** The two observation columns are orthogonal, with squared lengths $S_T$ and $T$. Least squares divides each column's dot product with the observations by its squared length. This gives error variances $1/S_T$ and $1/T$. Expanding the recurrence gives $d_T=\sigma\sum_{s=0}^{T-1}\rho^{T-1-s}\xi_s$. By independence the variances add to $\sigma^2 S_T$.

Now subtract the risk at $T$ from the risk at $T+1$. Using $S_{T+1}-S_T=\rho^{2T}$ gives
$$R_{T+1}-R_T=\rho^{2T}(\sigma^2-h_T).$$
The threshold for $\sigma^2$ decreases strictly to zero. The first nonnegative difference therefore gives the earliest minimum. At equality $T$ and $T+1$ tie. With $\sigma=0$ every difference is negative, so there is no finite minimum. Meanwhile the smallest singular value of $\mathcal O_T$ is $\sqrt T$, which keeps growing. $\square$

<a id="figure-fig07_loops_horizon"></a>

**[Figure 18.1 · Does the eighth observation help?](../docs/ch18.html#fig-fig07_loops_horizon)**

![Does the eighth observation help?](figures/fig07_loops_horizon.png)

From seven to eight passes, estimation error falls from 0.1472 to 0.1269. Drift more than offsets the gain. Total risk rises from 0.1704 to 0.1794.

**Lab H.** Vary the drift while keeping the observation matrix fixed. Which depth minimizes risk in each row?

<a id="lab-h"></a>

```python
import numpy as np

# Compare observation quality with the total cost of taking another step.
rho = 1.5
T_grid = np.arange(1, 21)
S = (rho ** (2 * T_grid) - 1.0) / (rho**2 - 1.0)
sv = np.array([np.linalg.svd(np.vstack([np.diag([rho**s, 1.0]) for s in range(int(t))]),
                             compute_uv=False) for t in T_grid])
assert np.all(np.diff(sv[:, 1]) > 0)  # The smaller singular value increases at each step.
sigma = np.array([0.0, 0.001, 0.01, 0.1])
risk = 1.0 / T_grid + 1.0 / S + (sigma[:, None] ** 2) * S
best = T_grid[np.argmin(risk, axis=1)]
print("Lab H | Optimal depths T*(sigma):", dict(zip(sigma.tolist(), best.tolist())))
assert np.array_equal(best, [20, 12, 7, 4])
```

`Lab H | Optimal depths T*(sigma): {0.0: 20, 0.001: 12, 0.01: 7, 0.1: 4}`

At zero drift, 20 is the last grid point. Risk keeps decreasing beyond it. With $\sigma=0.01$ the eighth pass improves the estimate, yet the increase in drift costs more than the gain. The theorem prices that compulsory cost in this model. A transformer with a learned stopping rule needs a separate measurement.

<a id="section-when-can-two-passes-share-a-smaller-reader"></a>

### When can two passes share a smaller reader?

Imagine a block that reads a single stored number on each pass. On the first pass it wants the horizontal coordinate of a point. On the second it wants the vertical coordinate. Keeping only the horizontal coordinate makes the first answer exact and loses the second completely. Storing the projection onto a diagonal splits the loss evenly.

With two unit score rows at a smaller angle $\theta$, a line halfway between them loses $\sin^2(\theta/2)$ of each row's squared length. At least one target line has to be at least $\theta/2$ from any candidate line, so no other line can improve the worse loss. At $30^\circ$ this costs about 6.7%. In [Chapter 15](#section-can-sharing-save-energy-without-saving-a-coordinate), even that small angle required two coordinates for *exact* storage. How does the approximation calculation change for readers with several rows?

Let $T_1,T_2$ be two nonzero linear maps on a common Euclidean domain. We choose a shared $k$-dimensional input subspace with orthogonal projector $P$. Once that space is fixed, least squares gives $T_iP$ for each map. Attach equal importance to each reader by defining

$$
A_i=\frac{T_i^\top T_i}{\|T_i\|_F^2},\qquad
e_i(P)=\frac{\|T_i(I-P)\|_F^2}{\|T_i\|_F^2}=1-\operatorname{tr}(PA_i).
$$

#### A width test for two readers

[Tantipongpipat and colleagues](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=2) ask how much variance a projection can retain for the group it serves least well. Give their two groups the data matrices $T_1/\|T_1\|_F$ and $T_2/\|T_2\|_F$. Their captured fractions are exactly $1-e_i(P)$.

<a id="theorem-18-3"></a>

> **Theorem 18.3 · Two-group fair PCA for readers.** Write $s_k(M)$ for the sum of the $k$ largest eigenvalues of a symmetric matrix. The best worst-reader loss is
>
> $$
> \min_{\operatorname{rank}P=k}\max_i e_i(P)
> =1-\min_{0\le t\le1}s_k\big(tA_1+(1-t)A_2\big),
> $$
>
> where the left side ranges over orthogonal projectors.

The same method for two traces appears in [equation (4.3) of the preprint by Shen, Davis, Lu and Bai](https://arxiv.org/pdf/2503.00299v1#page=8). They measure a loss relative to each group's own best projection. Here we measure the fraction of each map lost.

**Proof.** The smaller of two captured fractions is at most any weighted average of them. For a fixed weight $t$, the best average is the sum of the top $k$ eigenvalues. To see this, diagonalize the mixture. The projector's diagonal entries lie in $[0,1]$ and sum to $k$. Putting all the weight on the largest eigenvalues attains the bound.

Why can we go back from that average to the worse reader? Each projector gives a line in $t$ whose slope is the difference in its captured fractions. Their upper envelope is convex. At a minimizing interior weight, the active slopes bracket zero. Indeed the left derivative is the least active slope and the right derivative the greatest, by compactness of the projectors and the linear dependence on $t$. If the last chosen eigenvalue is tied, we can rotate the chosen directions continuously within that eigenspace between the two extreme choices. The slope passes through zero. At the left endpoint choose a nonnegative active slope, and at the right choose a nonpositive one. In all cases the worse reader attains the minimizing envelope value. $\square$

**A repeated eigenvalue.** In the horizontal and vertical example at $k=1$, the half-and-half mixture is $I/2$. A library routine might return the first axis, wiping out the second reader. A diagonal line retains 50% of each. Both choices maximize the average, but only the diagonal achieves the bound on the worse loss. Check the two errors separately.

**Now add a third reader.** Take three unit lines in the plane at $0^\circ,60^\circ,120^\circ$. Every line is within $30^\circ$ of a perpendicular to one of them. It therefore retains at most $1/4$ for its worst reader. An original axis attains that value. The uniform covariance mixture gives $I/2$, and no trace-one mixture can have largest eigenvalue below $1/2$. The mixture bound is now strictly larger than the achievable worst captured fraction. [Tantipongpipat and colleagues, Lemma 6.2](https://arxiv.org/pdf/1902.11281v3#page=20), give an earlier three-group example with different matrices.

#### How much did the two fitted readers share?

Let $A$ now denote the block being reused. Write $h=A(x)$, $v=h-x$, $w=A(h)-h$ and $s=\max(\|h\|_2,10^{-12})$. Two replacement branches used a correction of the form

$$
h+jv+cw+s\big(T_i(h/s)+b_i\big).
$$

Here $j$ weights the first update and $c$ controls the contribution of the repeated computation. It is zero for the one-pass branch. We analyzed only the two saved rank-32 maps $T_i$ acting on the common normalized input. The intercepts, branch coefficients and contextual computation lie outside this comparison.

| Archived pair | Joint numerical rank | Worst relative squared error at width 32 | Equal-weight PCA at 32 | First width at or below 1% |
|---|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | 64 | 1.55024% | 1.59648% | 33 |
| Qwen3.8 27B | 64 | 0.00314% | 0.00314% | 32 |

These are calculations on one archived fit per model, with relative singular threshold $10^{-8}$ for the stacked rank. Both reached at most 10% error at width 25. Simple equal-weight PCA was a close rival. Exact rank alone would have missed that opportunity.

**What would make this matter?** The calculation weights input directions isotropically. Real activations occupy some directions far more often than others. If $C$ is the second moment of the input, the expected squared error of an edit $E$ is $\operatorname{tr}(ECE^\top)$. To reflect that geometry, fit on $T_i C^{1/2}$ in whitened coordinates using calibration inputs only. Map the chosen reader back on the supported subspace. Check both errors on new documents. A direction outside calibration support has no such guarantee.

Chapter 15 can price a chosen projection under a reader gain cap. Use the unnormalized projected maps for that step. If their cost exceeds a hard budget, the width formula alone cannot solve the constrained problem. Even a scalar target of 1 with unit reader gain and squared bank budget $1/4$ permits a fit of $1/2$ where exact fitting fails.

**Testing in a full transformer.** Compare the extra pass against a one-pass reader with the same causal prefix information, an ordinary trained adapter and a replay with comparable compute. Measure held-out token loss and task answers. Group uncertainty by document. The figures above concern only the archived linear components. They establish no change in perplexity, inference time or reasoning accuracy. [Reproduce the geometry on your own pair of factors](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

#### Can a single channel do both jobs?

A team wants to store a single scalar for two old questions. Each question has its own error tolerance. We cap the reader gains to control noise amplification and limit the energy of the stored scalar. Checking those limits one at a time can approve an impossible design.

<a id="theorem-18-4"></a>

> **Theorem 18.4 · One channel under joint limits.** Let $t_1,t_2$ be nonzero real score rows. Seek a stored row $f$ of squared norm at most $P>0$ and two scalar weights with $|w_i|\le\ell_i$, where $\ell_i>0$. The relative squared errors must satisfy $\|t_i-w_i f\|^2/\|t_i\|^2\le\delta_i$ with $0\le\delta_i<1$.
>
> Define the reach $R_i=\ell_i\sqrt P/\|t_i\|$ and the required absolute cosine
>
> $$
> q_i=\begin{cases}
> \sqrt{1-\delta_i}, & R_i\ge\sqrt{1-\delta_i},\\
> \dfrac{1+R_i^2-\delta_i}{2R_i}, & R_i<\sqrt{1-\delta_i}.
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

**A connection to beamforming.** Imagine aiming a transmitter at two receivers. Each needs a minimum signal. [Cheng and colleagues, equations (9) and (10)](https://arxiv.org/pdf/2405.07281v2#page=3), maximize the weaker of two signals. With real channel rows $h_i=t_i/(q_i\|t_i\|)$ and unit power, we need $\min_i \lvert h_i u^\top\rvert^2\ge1$. That is exactly the angular part of our test. The bounded fit tells us which $q_i$ the reader limits require.

Take unit targets $(1,0)$ and $(3/5,4/5)$, both gains at most 1 and both error limits $1/4$. Is energy $9/25$ enough?

<details>
<summary><strong>Check the two angular tolerances</strong></summary>

Each reader alone can reach error $4/25$. With unrestricted energy the shared bisector reaches $1/5$. Yet with both constraints the required cosine is $37/40$, larger than the best common cosine $2/\sqrt5$. The minimum shared energy is $9/20$. To see it, substitute the bisector cosine into the one-variable fit. The smaller permissible length is $3/(2\sqrt5)$. Storing $(3/5,3/10)$ and using two unit weights hits both limits exactly. For the first reader the error vector is $(2/5,-3/10)$ and for the second it is $(0,1/2)$. Both have squared length $1/4$.

</details>

**Return to the digit scores.** On the same ten frozen-trunk fits, we asked a follow-up question about the two training score rows, each normalized to root mean square one. Could a single channel with mean squared energy 1 and unit reader gains keep both relative squared errors below 10%? The optimal worst error ranged from 18.16% to 23.91% across fits, with median 20.48%. At energy $1/4$ the median rose to 35.83%. These are training-table approximation errors. A wrong score can still give the right digit choice. [Run the angle test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/one_channel.py) to inspect the boundary.

### Does the model use the extra pass?

Suppose a later pass can read a message written by an earlier one. If we erase the message, which answers get worse? We tried this with a task in which each instruction swaps two registers. The final answer depends on their order.

<a id="section-does-opening-a-path-improve-the-answer"></a>

#### Does opening a path improve the answer?

After the position shortcut in Chapter 13, the study used a revised task with permutations of five registers ($S_5$). It tested layers `[15:17]` of `Qwen/Qwen3-4B`. The one-pass implementation reproduced the original computation bit for bit on the test. With keys and values frozen on the second pass, the measured transfer between tokens fell to zero (`U.L2-A`). A DeltaNet side channel with a state of fixed size as the sequence grows raised the reported suffix-transfer score to 0.496. The matched KV reference was 0.0183.

The recurrent model `G3` and the nonrecurrent control `B3` had the same number of parameters. The study reported higher accuracy for `G3` on all three splits.

| Register questions | `G3` | `B3` | Reported $p$ |
|---|---:|---:|---:|
| Same distribution | 21.1% | 15.2% | 0.0314 |
| New depth (`ShiftDepth`) | 23.4% | 12.1% | $7.69\times10^{-5}$ |
| New format (`ShiftFmt`) | 21.1% | 9.8% | $1.92\times10^{-5}$ |

Did `G3` need the side channel to produce those answers? Disabling the channel at test time produced no reported drop in accuracy (23.4% compared with 21.1%). Two passes achieved 22.7%, compared with 21.1% at four. NLL stayed near $\ln 5\approx1.61$, compatible with a predictor that narrows the choices to five active registers and then guesses. The measurements do not identify that strategy.

The intended reasoning test failed. We could change a later state by sending a signal through the new path. Disabling that path gave us no evidence of an accuracy benefit. Even a drop in accuracy would leave open whether the network had learned to compose the swaps in order.

One proposed follow-up, the Anchored Defect-Correction Loop (`ADCL`), uses
$$h_{s+1}=h_s+\alpha_s\big(F_\theta(h_s)-F_{\theta_0}(h_s)\big).$$
At $\theta=\theta_0$ the correction vanishes. A test would compare the trained update with ordinary fine-tuning and disable the learned correction at inference. Whether it improves multi-step reasoning remains open.

<a id="section-what-must-stay-available-until-the-sign-arrives"></a>

#### What must stay available until the sign arrives?

In [Chapter 15](#section-can-we-find-the-shared-path-without-drawing-it-first) a sign revealed at the last moment told us which cells a machine had to read. Glimmer has many more paths than that machine. We can still use the late sign to test what reaches the answer. If we change what it can read, will it use the change in **two different calculations**?

Work out the inner sum and stop.

$$
(125+421)\ \square\ 189
$$

In a moment we will fill the square with a minus or a plus. The sum is 546, so the two answers should be 357 and 735. Now borrow part of the attention cache from a second calculation beginning with $484+229$. If the borrowed information replaces 546 by 713 and leaves 189 alone, what should the two answers be?

We used Muse Glimmer 1.5 30B with its weights frozen. In one group at one block, we could replace the **keys** that help decide which positions get attention, the **values** those positions contribute, or both. The other layers still had the original expression. After processing the last operand, 189, we copied the same cache for the two possible signs.

<a id="figure-signs"></a>

**[Figure 18.2 · What changes when we borrow the values?](../docs/ch18.html#fig-signs)**

![What changes when we borrow the values?](figures/signs.png)

Start with 125 + 421 = 546 and keep the final operand 189. Borrow from 484 + 229 = 713. Without an edit, the minus and plus answers were 357 and 735. Borrowing keys alone or both keys and values gave the same answers. Borrowing only values changed the answers to 524 and 902.

With **Values**, Glimmer gives **524** for minus and **902** for plus. With **Both**, the old answers, **357** and **735**, come back. Borrowing the keys along with the values undid the change on this example.

Why ask for both signs? Take the midpoint and half the gap of the answers we got with values alone.

$$
\frac{902+524}{2}=713,\qquad \frac{902-524}{2}=189.
$$

One correct answer could hide a change to both numbers. The pair fixes the inner sum and the last operand under this arithmetic rule. It still leaves open when the addition happened. The model could have kept both inputs and added them later.

#### Does the result survive a change of numbers?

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

#### Could we put the original values back before the sign?

If the decoder had already saved everything it needed elsewhere, restoring the original values just before the sign should leave the new answers intact. We tried that and the reverse intervention.

| Borrowed while reading the last operand | Borrowed from the sign onward | Pairs correct |
|---|---|---:|
| No | No | 0 |
| Yes | No | 0 |
| No | Yes | 105 |
| Yes | Yes | 105 |

The last two settings solved the same pairs. Whatever remained from earlier access was insufficient on its own. In a separate test, changing only the two numeral positions throughout reproduced all 288 output sequences of the full value edit, including the mistakes. We have yet to combine that position restriction with the timing restriction.

We then replaced the inner addition by multiplication. On two-digit factors the untouched model solved 144 pairs, and the value edit transferred only 16. The information came from a supplied second calculation. This experiment shows how Glimmer used it on these prompts. Whether an extra pass can produce the useful information on its own remains open.

[Check the recorded pairs](../docs/records.html#glimmer-before-the-sign). The first pair gives a test for any proposed summary of this cache. A summary that answers $546-189$ correctly can still fail on $546+189$. For example, storing only the difference 357 leaves the same record for $500-143$. Yet the sums are 735 and 643. At the moment the cache is compressed, which questions are still possible?

<a id="section-what-should-we-measure-on-each-pass"></a>

### What should we measure on each pass?

Glimmer borrowed a value from a second calculation. Suppose the same model has to supply its own second reading. A change early in the calculation can now change the input to the very rule that made it. How would we tell whether that helped?

Try a question you can check by inspection.

> Which number is larger? A: 16 B: 25

Ouro-1.4B read the question four times. Each time it used the same 24 transformer blocks. We added a rank-one adapter at the last down projection. A knob controls the strength of the change on each pass. All four start at half strength. Turn the first knob up a little. Does the final answer move toward A or B?

Find the outlined cell in Figure 18.3. It is the colon just before the answer, on the first pass. Its negative contribution moves the score toward B, the correct answer. Now compare it with the sum for that pass.

<a id="figure-signed_writes"></a>

**[Figure 18.3 · Which tokens move the final answer?](../docs/ch18.html#fig-signed_writes)**

![Four passes across eighteen tokens. The first row has both signs. On the last pass only the answer position has a nonzero contribution.](figures/signed_writes.png)

On pass one the last token contributes −0.01507 to the margin derivative. Adding all eighteen positions gives +0.04350. The two signs disagree.

<details>
<summary>Read the measurements as text</summary>

| Token | Pass 1 | Pass 2 | Pass 3 | Pass 4 |
|---|---:|---:|---:|---:|
| 1. Which | +0.004333 | +0.000966 | +0.000123 | +0.000000 |
| 2. number | +0.006723 | +0.000060 | +0.000102 | +0.000000 |
| 3. is | −0.002422 | +0.004282 | −0.002768 | +0.000000 |
| 4. larger | +0.013972 | −0.001816 | −0.000164 | +0.000000 |
| 5. ? | +0.016872 | −0.002101 | −0.004133 | +0.000000 |
| 6. A | +0.001659 | +0.011640 | −0.002771 | +0.000000 |
| 7. : | +0.006224 | −0.008903 | −0.000484 | +0.000000 |
| 8. space | −0.001676 | −0.000376 | +0.000071 | +0.000000 |
| 9. 1 | +0.000136 | +0.000265 | +0.000306 | +0.000000 |
| 10. 6 | −0.002743 | +0.001340 | +0.001191 | +0.000000 |
| 11. B | −0.002655 | −0.002929 | −0.005502 | +0.000000 |
| 12. : | +0.003244 | −0.000573 | +0.000090 | +0.000000 |
| 13. space | +0.002087 | +0.002295 | +0.000004 | +0.000000 |
| 14. 2 | −0.000012 | +0.000078 | −0.000641 | +0.000000 |
| 15. 5 | +0.000261 | +0.000373 | +0.000229 | +0.000000 |
| 16. newline | +0.011617 | +0.000866 | −0.001224 | +0.000000 |
| 17. Answer | +0.000950 | +0.000363 | +0.001255 | +0.000000 |
| 18. : | −0.015073 | +0.001728 | −0.000246 | +0.614197 |
| **Sum** | +0.043497 | +0.007562 | −0.014563 | +0.614197 |

</details>

Together the other seventeen positions reverse the sign. A later attention layer can read an earlier position, so its contribution can reach the answer. On pass four there is no such layer left after our change. Only the last column contributes.

#### How to fill in a cell

A rank-one update adds $g_s u(v^\top x_{si})$ to the matrix output at position $i$ on pass $s$. The row $v^\top$ reads a number. The column $u$ says which way to write. The knob $g_s$ sets how strongly to write. This is the simplest case of a low-rank adapter, or LoRA.

Call the edited output $y_{si}$ and the final score $F$. To get one cell, multiply the number read by the effect of a unit write on $F$. The chain rule gives the row sum

$$
\frac{\partial F}{\partial g_s}
=\sum_i \underbrace{(v^\top x_{si})}_{\text{read}}\,
        \underbrace{(u^\top\nabla_{y_{si}}F)}_{\text{response at the end}}.
$$

Each cell is a **directional derivative** for this particular run. [Gurnee and colleagues](https://arxiv.org/pdf/2607.15495v1#page=7) average Jacobians to build a lens and define [J-space](https://arxiv.org/pdf/2607.15495v1#page=9) using sparse combinations of its vectors. Here we follow one write through the actual later passes to one final score. Keep the signs of the two factors. A length alone cannot tell us which letter the change favors. With a shared knob, add the four row sums. In this example the derivative of the final A minus B score is $+0.65069$.

That derivative already follows the change through later reads. As a check, we held all 72 writes fixed, measured the response of each later read to each earlier write, then put the feedback back in time order. The slopes agreed within $0.000001$. Adding the two calculations would count the same paths twice.

#### How much did the whole change help?

A derivative tells us what happens near one setting. For a finite change we can run the model again. Each row in the next table is a complete run. A zero turns off the adapter on that pass. The model still runs.

Take the score difference $m=z_A-z_B$, the log odds of A against B. Present the question four ways. In the second view swap the numbers. In the third ask for the smaller number. In the fourth change both. Multiply the margins by $\chi=(1,-1,-1,1)$ before taking their mean. A positive aligned margin now favors the same answer to the original question in every view.

| Which write did we add? | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Change in the final aligned mean |
|---|---:|---:|---:|---:|---:|
| Start | 0 | 0 | 0 | 0 | |
| First | 1 | 0 | 0 | 0 | $+0.008731$ |
| Third | 1 | 0 | 1 | 0 | $-0.002586$ |
| Fourth | 1 | 0 | 1 | $1/2$ | $-0.005344$ |
| **Total for 16 and 25** | | | | | **$+0.000800$** |

The last column uses the final margin every time. Its entries nearly cancel. We rounded each entry and the total separately. Suppose we want a guarantee before looking up the answers. Can we charge for each change as if it went the wrong way?

For this pair, that would require 16 to be the larger number on one run and 25 on the next. **The right answer stays fixed while we turn the knobs.**

#### One answer key for the whole calculation

Let $P_A,P_B$ be the two probabilities in the full vocabulary and $M=P_A+P_B$. A choice between A and B uses the share $q=P_A/M$. A reader who scores the whole vocabulary also cares how much probability went to the other tokens.

For a correct letter of sign $y$ ($+1$ for A, $-1$ for B), put $\phi(m)=\log(2\cosh(m/2))$. The two losses are

$$
\ell_{\rm pair}=\phi(m)-ym/2,\qquad
\ell_{\rm full}=\ell_{\rm pair}-\log M.
$$

The first is the negative log probability of the right letter **given** that a letter in the pair was chosen. The second uses its probability among all tokens. In both, the only term that depends on the answer is $-ym/2$. This is the logistic loss identity in [Patrini and colleagues, Table 1](https://proceedings.mlr.press/v48/patrini16.pdf#page=3). We can now follow that same sign across every run.

<a id="theorem-18-5"></a>

> **Theorem 18.5 · One key across passes.** Use $G$ equally weighted groups. Within group $g$, the correct signs are $y_{gi}=\tau_g\chi_i$. Each view has a known sign $\chi_i\in\{-1,1\}$. The unknown sign $\tau_g\in\{-1,1\}$ stays fixed across runs. Each group may choose its orientation independently. Let $d_{jg}$ be the change from run $j-1$ to run $j$ in the group's mean aligned final margin $\operatorname{mean}_i(\chi_i m_{gi})$. Let $C$ be the change from the first run to the last in the equally weighted average of the group means of $\phi(m)$ for pair loss or of $\phi(m)-\log M$ for full loss. The largest possible change in mean loss is
>
> $$
> W=C+\frac{1}{2G}\sum_{g=1}^G\left|\sum_j d_{jg}\right|.
> $$

<details>
<summary><strong>Why the absolute value comes last</strong></summary>

For each view, $q=1/(1+e^{-m})$. Taking the negative logarithm of $q$ or $1-q$ gives the pair loss above. Multiplying the chosen conditional probability by $M$ gives the full loss.

At a fixed key the change in either mean loss is

$$
C-\frac{1}{2G}\sum_g\tau_g\sum_j d_{jg}.
$$

The intermediate margins cancel. The first and last runs suffice for this comparison. The runs between them tell us where the changes occurred. For each group choose the sign opposite to its total, with either choice at zero. This attains the displayed maximum. If two groups must share a sign, add their signed contributions before taking the absolute value. With other restrictions on the keys, maximize over the allowed signs in the preceding line. The displayed sum of absolute values is then an upper bound.

</details>

On 32 fitting pairs we first added three separate worst cases. The upper bound for the change in mean full loss was about **+74.4 millionths of a nat** per view. Keeping the same key gave **−609.9 millionths**. A negative worst case means the mean loss fell for every compatible key. It says nothing about whether every choice was correct.

<details>
<summary><strong>Try it with one bit of memory</strong></summary>

Suppose you remember only that the first increment for 16 and 25 was at least $1/400$. When the next is at most $-1/400$, how much can you subtract from the separate bound?

For opposite signs, $|a|+|b|-|a+b|=2\min(|a|,|b|)$. Even if we charge the last change separately, we can subtract at least $1/(400G)$. For $G=32$ that is 78.125 millionths. The one bit settles the sign of the bound in this example. It saves memory in the proof. We still had to obtain the measurements.

</details>

#### If we put the probabilities back, what survives?

Now try a different intervention. On the question with B 89 and A 91, reduce the probability of both letters after pass one, keeping their odds fixed. At each of the next two exits, adjust the last hidden vector until the two probabilities agree with the clean values to five decimal places. Leave pass four alone.

[Run the two resets](../docs/labs/loop-returns.html#memory). The clean final margin is $-0.002681$. The changed margin is $+0.000256$. Both are near ties. Across 256 prompts and four interventions per prompt there were only two flips. One suffices to rule out a predictor given just the prompt and the two restored pairs at that precision.

To look for what crossed the gap, record two readings $y=(m,D)$, where $D$ is the log sum of the other tokens' exponentiated logits relative to the midpoint of the two answer logits. Together $m,D$ determine both probabilities. At each normalized exit make two independent small changes at the last position. Put the changes down the columns and the later readings down the rows of a table.

[Read the response table](../docs/labs/loop-returns.html#returnTable). On this question the derivative of the final margin with respect to $D$ at exit one was $0.02609$. With both resets it was still $0.01234$. The hidden state can carry information that the two readings miss.

<details>
<summary><strong>How to read through two resets</strong></summary>

Let $S_{ts}$ be the two by two block of derivatives of reading $t$ with respect to the two pulses at $s$, with later pulses held fixed. Assume each local block $S_{ss}$ is invertible. Put $T_{ts}=S_{ts}S_{ss}^{-1}$. This expresses the pulse in units of the local readings.

For the sequence $v$ of local changes, $\delta y=Tv$. The matrix $T$ is lower triangular in blocks with identity blocks on the diagonal. Write $B=I-T^{-1}$. Then

$$
\delta y_t=v_t+\sum_{s<t} B_{ts}\,\delta y_s.
$$

Hold $\delta y_2$ and $\delta y_3$ at zero by adjusting the pulses at those exits, and set $v_4=0$. What remains at exit four is $B_{41}\delta y_1$. On the 256 recorded linear response tables, predicting every future reading under arbitrary pulses required 2, 4, 4 and 2 stored scalars after the respective exits, including the current readings. The [illustrated note](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/paper/Composition.pdf) gives the rank calculation. A prediction of just one final score can need less.

</details>

<a id="section-can-the-last-pass-do-the-job-alone"></a>

### Can the last pass do the job alone?

Give the last pass a fair chance. Fix the state that reaches the final write. We can run the output calculation once with that write off and once with it fully on. Could a mixture of the two predictions do better than a write at half strength?

Ask for the smaller number, B 41 or A 48. At half strength the model gives A a 50.99% share among the two letters. It prefers the wrong one. Keep that share fixed and try to put more probability on **both** letters.

<a id="figure-probability_chord"></a>

**[Figure 18.4 · Can we keep the odds and raise both probabilities?](../docs/ch18.html#fig-probability_chord)**

![The reciprocal of the answer mass lies above the endpoint chord at each of the fifteen interior settings. At half strength the mixture saves 0.002096 nats.](figures/probability_chord.png)

The line joins the two endpoint predictions. At the same share of A, the lower point has greater answer mass. Both predictions still prefer A. The correct letter is B.

<details>
<summary>Read the measurements as text</summary>

| Last strength | A share | Single mass | Mixture mass | Weight on full |
|---:|---:|---:|---:|---:|
| 0.0000 | 55.646% | 52.103% | 52.103% | 0.000% |
| 0.0625 | 55.068% | 52.088% | 52.114% | 6.179% |
| 0.1250 | 54.487% | 52.076% | 52.124% | 12.375% |
| 0.1875 | 53.906% | 52.067% | 52.134% | 18.586% |
| 0.2500 | 53.324% | 52.062% | 52.144% | 24.812% |
| 0.3125 | 52.740% | 52.061% | 52.154% | 31.050% |
| 0.3750 | 52.156% | 52.062% | 52.165% | 37.299% |
| 0.4375 | 51.571% | 52.067% | 52.175% | 43.557% |
| 0.5000 | 50.986% | 52.076% | 52.185% | 49.822% |
| 0.5625 | 50.400% | 52.088% | 52.196% | 56.093% |
| 0.6250 | 49.815% | 52.103% | 52.206% | 62.368% |
| 0.6875 | 49.229% | 52.122% | 52.216% | 68.644% |
| 0.7500 | 48.644% | 52.144% | 52.227% | 74.922% |
| 0.8125 | 48.059% | 52.170% | 52.237% | 81.197% |
| 0.8750 | 47.474% | 52.199% | 52.247% | 87.470% |
| 0.9375 | 46.890% | 52.232% | 52.257% | 93.738% |
| 1.0000 | 46.307% | 52.268% | 52.268% | 100.000% |

</details>

The horizontal coordinate is the share $q$. The vertical coordinate is reciprocal mass $H=1/M$. Lower is better at the same share. At half strength the two letters get 52.08% of the full probability. The mixture gives them 52.19%. That saves about 0.002096 nats of full loss whichever letter is correct. The choice is still wrong.

#### Why draw the reciprocal?

Mix the two complete probability vectors with weight $\lambda$ on the fully enabled write. Given that we got A or B, the chance that the draw came from that endpoint is

$$
t=\frac{\lambda M_1}{(1-\lambda)M_0+\lambda M_1}.
$$

Substitute the mixed probabilities. The point on the graph is exactly

$$
(q,H)=(1-t)(q_0,H_0)+t(q_1,H_1).
$$

That is a straight line. The change of coordinates from $(P_A,P_B)$ to $(P_A/M,1/M)$ is an example of a [linear-fractional map](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=53). It keeps line segments straight but changes the spacing of points along them.

Aiming for an intermediate share, use $t=(q-q_0)/(q_1-q_0)$, then set $\lambda=tM_0/((1-t)M_1+tM_0)$. In the example the weight is about 49.82%. We mixed probabilities before taking logarithms.

<a id="theorem-18-6"></a>

> **Theorem 18.6 · When the endpoint mixture wins.** Fix the incoming state. Suppose the logits are twice continuously differentiable in the strength of the last write on $[0,1]$ and the derivative of $m=z_A-z_B$ never vanishes. Set $r_j=z_j-(z_A+z_B)/2$. Regard each $r_j$ as a function of $m$. If
>
> $$
> \sum_j P_j\left(r_{j,mm}+r_{j,m}^2-\frac14\right)<0
> $$
>
> at every strength, then for each interior strength we can mix the two endpoints to keep the A/B odds and strictly increase both answer probabilities.

<details>
<summary><strong>How the curvature depends on the other tokens</strong></summary>

Parameterize the curve by the odds $x=e^m=P_A/P_B$. The nonzero derivative makes this change of variable possible. Write $U(x)=1/P_B$. Then

$$
H(q)=(1-q)U\left(\frac{q}{1-q}\right),\qquad H_{qq}=\frac{U''(x)}{(1-q)^3}.
$$

This is the [perspective of a function](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=103) evaluated at $(q,1-q)$. We can read the sign of the curvature from $U''$.

Which logits decide its sign? Expand $U=\sum_j e^{z_j-z_B}=\sum_j \sqrt{x}\,e^{r_j(\log x)}$. Since $x\,d/dx=d/dm$, applying $x^2 d^2/dx^2$ amounts to differentiating twice in $m$ and subtracting the first derivative. For one term this gives

$$
x^2\frac{d^2}{dx^2}\left(\sqrt{x}\,e^{r_j}\right)
=\sqrt{x}\,e^{r_j}\left(r_{j,mm}+r_{j,m}^2-\frac14\right).
$$

Sum and divide by $U$. The weights become $P_j$, so the expression in the theorem is $x^2U''(x)/U(x)$. The two answer terms in $U$ are $x$ and $1$. Both have zero second derivative.

The hypothesis makes $H$ strictly concave in $q$. Its chord lies strictly below it between the endpoints. At the same $q$, a lower $H$ increases both $q/H$ and $(1-q)/H$.

Try the three relative logits $(m/2,-m/2,m)$. The third term makes the curvature positive. Here the straight line lies above the curve. Rank one by itself gives no guarantee.

</details>

The test is sufficient. A single chord can lie below a curve that bends both ways. Also, each input can require its own mixing weight.

For the 8,448 recorded inputs to this last write, we bounded $|r_{j,mm}|+r_{j,m}^2$ by less than $0.207901$ for every one of the 49,150 outside tokens. That is below $1/4$ on the whole final interval. The calculation starts from coefficients derived from rounded states. Varying the earlier writes continuously would change those states. A bound over that larger set remains open.

<a id="section-the-control-that-won"></a>

#### The control that won

Now let both methods mix their final predictions. The first writes only at the end. The second can also write on passes one and three. Fit both against the unedited model. Then try fitting the second method directly against the stored last-only plan. Switch a whole pair over only if both mean losses improve for either orientation. Otherwise keep the last-only plan.

We printed each group of four views a second time with B first. That gave eight views of each of 64 pairs. The switch used the early writes on 43 pairs.

| Method | Correct A/B choices in 512 views |
|---|---:|
| Unedited | 297 |
| Last write only | 434 |
| Early writes fitted against the unedited model | 444 |
| Switch after fitting against the last-only plan | 453 |
| Average the eight aligned unedited margins | **512** |

Why is the last row a fair test? The switch already saw all eight views. Give the unedited model the same information. Put $x_i=\chi_i m_i$, average the $x_i$, then return $\chi_i\bar x$ as the margin for view $i$. Keep each view's original answer mass and all outside probabilities. Under either answer key the linear terms in the mean loss stay the same. Both mean losses change by

$$
\phi(\bar x)-\operatorname{mean}_i\phi(x_i)\le 0
$$

by convexity. There is no guarantee that $\bar x$ has the right sign. Here it did on all 64 pairs.

[Inspect the 64 decisions](../docs/labs/loop-returns.html#switchTest). The switch used the loop on **none of 16** pairs with different wording and **3 of 16** three-digit pairs. It also had to evaluate both paths. If the eight versions are available, the clean average is the method to beat. If we have only one question, we still need to find out whether the model can produce the useful second reading itself.

<a id="section-when-can-a-different-choice-win"></a>

#### When can a different choice win?

Imagine that after aligning two views, A has probability 0.80 in the first and 0.45 in the second. You want to use one prediction on both. If A is correct, matching the old mean log loss requires giving A at least $\sqrt{0.80\cdot0.45}=0.60$. If B is correct, it needs at least $\sqrt{0.20\cdot0.55}\approx0.332$. You can split the remaining 0.068 as you please. Even if B gets all of it, A still wins.

Divide the geometric means by their sum and you get the familiar **logarithmic pool**. [Chun and Shachter, Example 2](https://arxiv.org/pdf/1202.3710v1#page=5), show that this choice saves the same amount on every answer. [Neyman and Roughgarden, Theorem 4.1](https://arxiv.org/pdf/2102.07081v2#page=15), show that it maximizes the smallest saving. What if we only require the saving to be nonnegative and want to know who can win?

<a id="theorem-18-7"></a>

> **Theorem 18.7 · Room to change the winner.** Let $p_i(k)>0$ be the aligned conditional probabilities of $K\ge 2$ possible answers in view $i$. Set $g_k=\exp(\operatorname{mean}_i\log p_i(k))$ and $R=1-\sum_k g_k$. One probability vector $s$ used in all views protects the old mean log loss for every answer exactly when $s_k\ge g_k$ for all $k$. If $a$ is the unique largest component of $g$, another answer $b$ can win outright exactly when
>
> $$
> g_a-g_b<R.
> $$

<details>
<summary><strong>Where can the remaining probability go?</strong></summary>

For answer $k$ the old mean loss is $-\log g_k$. The new loss is $-\log s_k$. The geometric mean is at most the arithmetic mean, so $\sum_k g_k\le1$. Each allowed prediction therefore has the form $s=g+R u$ for some probability vector $u$. Give all the remaining probability to $b$ to maximize its advantage. Equality in the displayed test only permits a tie.

The normalized geometric mean $g/\sum_k g_k$ gives the same change $\log\sum_k g_k$ in mean loss for every key. Any different prediction puts less than that share on at least one key, so its worst saving is smaller. For two answers, normalizing the geometric means gives exactly the average of the aligned log odds, converted back to a probability. Keeping each view's answer mass fixed gives the same changes in full loss.

</details>

**Can the intervals decide it?** The smallest allowed share of A is $g_A$. The largest share of B is $g_B+R$. Comparing one lower limit with another upper limit is called [interval dominance](https://arxiv.org/pdf/1807.01846v3#page=5). Here both limits can be reached at once. Giving all the spare mass to B leaves *every* other answer at its minimum. This is why the comparison decides whether B can win outright.

There is a quick test for two answers. If the winner's geometric mean exceeds $1/2$, the other answer can never catch up. This happened on **all 64** main pairs. We could have ruled out a different common choice under that guarantee before checking which number was larger. On **7 of 32** fitting pairs there was room to change the choice. Only one of those seven needed a correction.

This test compares one common prediction with the original views. The earlier switch allowed different probabilities on each view and used a fitted last-only reference. The two comparisons answer different questions.

#### How much answer mass can we lose?

Suppose the model used to put 80% of its probability on A and B together. After an edit it puts 76% there. We have kept $76/80=95\%$ of the old answer mass. The conditional probabilities still add to one, so a table showing only those two probabilities would hide the loss.

Take the recorded comparison of 25 and 36. Line up the eight views by which number would be larger. The two geometric means are about $0.40957$ and $0.53575$. Suppose each view keeps 95% of its original answer mass. To protect the full loss as well, our two conditional shares must now be at least

$$
\frac{0.40957}{0.95}\approx0.4311,\qquad
\frac{0.53575}{0.95}\approx0.5639.
$$

Together they need about 99.51% of the available probability. At 94% retention they would need more than 100%. No choice of the two shares can fix that.

<a id="figure-mass_room"></a>

**[Figure 18.5 · Which pairs can still protect both losses?](../docs/ch18.html#fig-mass_room)**

![Keeping 99% of the original A/B mass leaves 38 of 64 pairs feasible. At 95% only the comparison of 25 with 36 is feasible.](figures/mass_room.png)

Each square is one pair. Stripes mean that even the best common prediction would raise at least one loss for some answer. The black mark shows 100% of the available probability.

<details>
<summary>Read the measurements as text</summary>

| Pair | Numbers | First minimum | Second minimum | Mass needed |
|---:|---|---:|---:|---:|
| 1 | 33 and 20 | 0.5167 | 0.4653 | 98.2054% |
| 2 | 23 and 26 | 0.4735 | 0.5201 | 99.3663% |
| 3 | 15 and 10 | 0.5329 | 0.4567 | 98.9633% |
| 4 | 28 and 17 | 0.5248 | 0.4656 | 99.0432% |
| 5 | 36 and 18 | 0.5315 | 0.4528 | 98.4313% |
| 6 | 27 and 16 | 0.5296 | 0.4478 | 97.7397% |
| 7 | 10 and 16 | 0.4684 | 0.5210 | 98.9364% |
| 8 | 29 and 18 | 0.5214 | 0.4654 | 98.6746% |
| 9 | 30 and 11 | 0.5137 | 0.4803 | 99.3930% |
| 10 | 24 and 19 | 0.5285 | 0.4656 | 99.4046% |
| 11 | 29 and 11 | 0.5148 | 0.4761 | 99.0847% |
| 12 | 36 and 29 | 0.5223 | 0.4660 | 98.8300% |
| 13 | 20 and 10 | 0.5305 | 0.4594 | 98.9872% |
| 14 | 39 and 31 | 0.5210 | 0.4656 | 98.6571% |
| 15 | 28 and 36 | 0.4600 | 0.5217 | 98.1716% |
| 16 | 16 and 32 | 0.4598 | 0.5270 | 98.6810% |
| 17 | 15 and 26 | 0.4656 | 0.5233 | 98.8901% |
| 18 | 18 and 24 | 0.4576 | 0.5334 | 99.0979% |
| 19 | 10 and 12 | 0.4564 | 0.5301 | 98.6461% |
| 20 | 39 and 18 | 0.5220 | 0.4630 | 98.4985% |
| 21 | 20 and 28 | 0.4626 | 0.5251 | 98.7701% |
| 22 | 36 and 17 | 0.5216 | 0.4685 | 99.0056% |
| 23 | 35 and 27 | 0.5185 | 0.4701 | 98.8639% |
| 24 | 22 and 36 | 0.4553 | 0.5199 | 97.5235% |
| 25 | 33 and 35 | 0.4726 | 0.5214 | 99.4005% |
| 26 | 17 and 24 | 0.4612 | 0.5287 | 98.9904% |
| 27 | 12 and 24 | 0.4407 | 0.5390 | 97.9620% |
| 28 | 39 and 36 | 0.5234 | 0.4617 | 98.5124% |
| 29 | 25 and 36 | 0.4096 | 0.5357 | 94.5314% |
| 30 | 22 and 10 | 0.5204 | 0.4711 | 99.1563% |
| 31 | 27 and 32 | 0.4767 | 0.5158 | 99.2520% |
| 32 | 32 and 37 | 0.4644 | 0.5207 | 98.5022% |
| 33 | 81 and 89 | 0.4724 | 0.5221 | 99.4439% |
| 34 | 70 and 95 | 0.4496 | 0.5270 | 97.6554% |
| 35 | 50 and 80 | 0.4566 | 0.5296 | 98.6124% |
| 36 | 41 and 79 | 0.4606 | 0.5205 | 98.1010% |
| 37 | 75 and 77 | 0.4748 | 0.5175 | 99.2329% |
| 38 | 53 and 56 | 0.4685 | 0.5246 | 99.3082% |
| 39 | 96 and 70 | 0.5227 | 0.4599 | 98.2550% |
| 40 | 74 and 99 | 0.4692 | 0.5209 | 99.0070% |
| 41 | 58 and 80 | 0.4646 | 0.5241 | 98.8680% |
| 42 | 61 and 68 | 0.4612 | 0.5299 | 99.1113% |
| 43 | 70 and 61 | 0.5250 | 0.4671 | 99.2158% |
| 44 | 68 and 88 | 0.4689 | 0.5211 | 99.0007% |
| 45 | 88 and 79 | 0.5191 | 0.4727 | 99.1871% |
| 46 | 77 and 53 | 0.5200 | 0.4688 | 98.8776% |
| 47 | 99 and 87 | 0.5268 | 0.4568 | 98.3629% |
| 48 | 86 and 59 | 0.5203 | 0.4709 | 99.1211% |
| 49 | 40 and 94 | 0.4626 | 0.5154 | 97.8019% |
| 50 | 93 and 53 | 0.5214 | 0.4654 | 98.6861% |
| 51 | 78 and 76 | 0.5252 | 0.4655 | 99.0691% |
| 52 | 95 and 99 | 0.4693 | 0.5197 | 98.8944% |
| 53 | 62 and 74 | 0.4456 | 0.5319 | 97.7561% |
| 54 | 96 and 44 | 0.5229 | 0.4594 | 98.2334% |
| 55 | 74 and 68 | 0.5246 | 0.4620 | 98.6628% |
| 56 | 71 and 63 | 0.5227 | 0.4637 | 98.6405% |
| 57 | 45 and 41 | 0.5224 | 0.4740 | 99.6437% |
| 58 | 59 and 85 | 0.4780 | 0.5166 | 99.4617% |
| 59 | 41 and 48 | 0.4654 | 0.5273 | 99.2731% |
| 60 | 68 and 72 | 0.4635 | 0.5244 | 98.7974% |
| 61 | 86 and 80 | 0.5193 | 0.4730 | 99.2246% |
| 62 | 75 and 72 | 0.5279 | 0.4636 | 99.1472% |
| 63 | 54 and 47 | 0.5207 | 0.4711 | 99.1775% |
| 64 | 65 and 50 | 0.5221 | 0.4620 | 98.4094% |

</details>

The same test works when every view loses a different amount. Fix the old and new masses $M_i,M'_i>0$ of the answer set in each view before choosing $s$. Let $\rho$ be the geometric mean of $M'_i/M_i$, capped at one, and set $Z=\sum_k g_k$. To protect both mean losses on every possible answer we need

$$
\rho s_k\ge g_k\quad\text{for every }k.
$$

<details>
<summary><strong>Why cap the ratio at one?</strong></summary>

On answer $k$ the change in mean full loss is $\log g_k-\log s_k-\operatorname{mean}_i\log(M'_i/M_i)$. The conditional change leaves out the last term. If mass rises on the geometric average, the conditional comparison is stricter. If it falls, the full comparison is stricter. Taking the smaller of one and the geometric mean ratio enforces both.

Summing gives $Z\le\rho$. This is sufficient too. All feasible predictions have the form

$$
s=\frac{g}{\rho}+\left(1-\frac{Z}{\rho}\right)u
$$

for a probability vector $u$. At $\rho=Z$ only the logarithmic pool remains. To make $b$ beat the original winner $a$, give the rest to $b$. The sharp condition is $g_a-g_b<\rho-Z$.

</details>

There are two separate questions to ask before spending another pass.

1. **Can any common prediction work?** We need $\rho\ge Z$.
2. **Can it change the winner?** We need enough left to cover the lead, $g_a-g_b<\rho-Z$.

At 99% retention, 38 of the 64 main pairs passed the first test. At 95%, only 25 versus 36 did. At 90%, none did. These are hypothetical reductions applied to recorded scores. No extra model run is involved. The [interval check](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/mass_room.py) covers all the slider settings.

The two resets give us a question to carry into the next chapter. Two states agree on everything we have read so far. Which future question might still tell them apart?

[Chapter 19](#section-what-can-a-future-query-see) asks that question about the queries a transformer can send to its stored keys and values.

<a id="section-sources-and-contributions-for-chapter-18"></a>

#### Sources and contributions for Chapter 18

**What we contribute.** The two-reader width formula is an application of published fair PCA. The alternating-table example uses partial regression. We work out a stopping rule for a particular drift cost and convert two readers' gain and energy limits into angular tolerances. For the four-pass experiment, we keep one answer key across runs, test whether the last write can be replaced by a mixture and calculate how much answer mass a new choice needs.

A theorem number marks an argument you can check here. We make no claim to be first to prove any of the seven statements.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [18.1](#theorem-18-1) | [Partial regression](https://arxiv.org/pdf/2307.00369v1#page=8) and Pythagoras | A collision between 17 weights and 16 indices, and a test that swaps the tables |
| [18.2](#theorem-18-2) | [Least squares](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=20) and [variance propagation](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4) | The first depth at which another reading costs at least as much as it saves |
| [18.3](#theorem-18-3) | [Two-group fair PCA](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=3) | How much of each fitted map a shared bank can retain |
| [18.4](#theorem-18-4) | A bounded scalar fit and [two simultaneous signal requirements](https://arxiv.org/pdf/2405.07281v2#page=3) | The required cosines for unequal gains and error limits under one energy budget |
| [18.5](#theorem-18-5) | [Logistic loss factorization](https://proceedings.mlr.press/v48/patrini16.pdf#page=3) and a [worst case over labels](https://arxiv.org/pdf/1503.00269v2#page=10) | The order of summation when each group keeps one unknown sign across runs |
| [18.6](#theorem-18-6) | [Perspective and concavity](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=103) | A sufficient test on the relative logits and a check on 8,448 recorded inputs |
| [18.7](#theorem-18-7) | [Logarithmic pooling](https://arxiv.org/pdf/1202.3710v1#page=5) and [interval dominance](https://arxiv.org/pdf/1807.01846v3#page=5) | Which answer can win when the edit also changes total answer mass |

[Follow the derivations and run seven checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18). The notes link the dated book revisions to the equations in the earlier papers.

##### Earlier and related work

- [Mostafa Dehghani et al. (2019), Universal Transformers](https://arxiv.org/abs/1807.03819). Recurrence over depth using a shared transformer transformation is established architectural work. The chapter investigates errors and reader sharing when reusing a particular fitted block.
- [Imanol Schlag, Kazuki Irie and Jürgen Schmidhuber (2021), Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). The delta-rule update in fast-weight linear attention supplies the architectural precedent for the DeltaNet side channel. The transfer and ablation results belong to the project.
- [Nux Li (2026), Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness](https://arxiv.org/abs/2609.30820). The preprint examines propagation of quantization errors under feedback and calibration on states that miss later recurrent inputs. The alternating table construction asks a narrower question.
- [Zhixiong Zhao et al. (2026), LoopQuant: Accurate and Efficient Post-Training Quantization for Looped Transformers](https://arxiv.org/abs/2610.16368). LoopQuant studies how activation distributions and quantization sensitivity vary across uses of shared weights. This is close prior work on quantization across passes.
- [Jiacheng Liu et al. (2026), Figure 1](https://arxiv.org/pdf/2610.31309v1#page=3), share a token code across layer decoders. Here one index per weight selects entries in two tables on alternating passes.
- [Deepankar Basu (2023)](https://arxiv.org/pdf/2307.00369v1#page=5) traces partial regression from Yule through Frisch, Waugh and Lovell. [Sanjay Lall, slides 11 and 12](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=11), explains the unobservable subspace used in the stopping example.
- [Tantipongpipat, Samadi, Singh, Morgenstern and Vempala (2019), Theorems 1.1 and 1.2](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=3), give the two-group result. [Shen, Davis, Lu and Bai (2026)](https://doi.org/10.1007/s10543-026-01109-9) give the eigenvalue method. A tie among eigenvalues can require a choice within an eigenspace.
- [Marco Loog, equations (9) and (10)](https://arxiv.org/pdf/1503.00269v2#page=10), compares two fits under the same unknown labels. In our experiment one sign determines the labels of all views in a group. Maximizing over all sign choices gives the sum of absolute values by [norm duality](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=651).
- [Neyman and Roughgarden](https://doi.org/10.1287/opre.2022.2414) give the optimal guaranteed gain from pooling. [Thierry Denœux, §2.1.7](https://arxiv.org/pdf/1807.01846v3#page=5), explains how lower and upper probabilities compare possible classes. The log loss requirement in this chapter determines those probabilities.
- [Hu et al. (2021)](https://arxiv.org/abs/2106.09685) introduced low-rank adaptation. [Gurnee et al. (2026)](https://arxiv.org/abs/2607.15495) develop the Jacobian lens and J-space. [Wang et al. (2026)](https://arxiv.org/pdf/2610.10623v2#page=6) study how shared updates act across loops. [Gahlot (2026)](https://doi.org/10.5281/zenodo.24660822) compares looped adapters with strong alternatives.

##### Project records

- [LocalSymmetry, What comes back on the next pass?](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) gives the signed measurements, the stored response tables and checks of the finite comparisons. [Ouro in four passes](../docs/records.html#ouro-in-four-passes) has a short replay.
- [Glimmer with a delayed sign](../docs/records.html#glimmer-before-the-sign). The 144 paired outputs cover 24 related families. The edit uses a second expression supplied by the experimenter.
- [LocalSymmetry / Gnomon Research Series (2026), Hidden Information, public evidence register](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/docs/evidence.json). LOOP-PQ4-27B-006 records file sizes, the 64-page packing audit, KL ratios against tied rounding, and the held-out loss comparison with a fitted tied table over 24 blocks. The 17-weight witness is a separate calculation.
- [LocalSymmetry / Gnomon (2026), One-channel feasibility](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/one_channel.py). Computes the joint width, error and energy constraint for two scalar readers.

**Evidence available.** The paired-codebook comparison has a [summary record](#measurements). The two $\alpha$ values are the experiment's setting labels. The summary does not give enough implementation detail to reconstruct them. The [reader measurements](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/reader_geometry.json) contain the fitted error summaries. Replicating the geometry scan, side-channel ablations and reader fits requires the original runs or factors. The signs experiment includes the recorded pairs.

---

<a id="practice-v"></a>

## Part V Practice Problems & Worked Solutions
### *Rounding, allocation decisions and repeated use of the same weights*

In each problem state what stays fixed. Is it a coordinate system, the number of stored bits, the table of indices or the number of passes? The choice affects which comparison answers the question.

These problems draw on [Chapter 15](#section-sources-and-contributions-for-chapter-15), [Chapter 16](#section-sources-and-contributions-for-chapter-16), [Chapter 17](#section-sources-and-contributions-for-chapter-17) and [Chapter 18](#section-sources-and-contributions-for-chapter-18). The examples and solutions are Gnomon teaching materials.

<a id="problem-5-1"></a>

#### Problem 5.1 (★ Computation) · Which layer needs more bits?

**(a)** A layer takes two centered inputs with covariance
$$H_A=\begin{pmatrix}1&0.98\\0.98&1\end{pmatrix}.$$
We round the first weight, leaving $\delta_1=w_1-q_1$. Find the mean squared output error if we leave the second weight alone. Then find the increment $\Delta_2$ to the second weight that minimizes the error. By what factor does this reduce the error when $\delta_1\ne0$?

**(b)** A second layer of the same size has $H_B=I_2$. Compare the traces, the two Schur pivots and their geometric means. What can a rule based on the trace alone tell us about the relative cost of compensated rounding (`Q.2b`)?

**(c)** Model the rounding variance in column $j$ by $v_j=c\,2^{-2b_j}$, with the same $c>0$ throughout. Treat the column rates $b_j$ as continuous and assume the optimum is interior. With $b_1+b_2$ fixed, minimize $S_1v_1+S_2v_2$. At equal average rates, how many times larger is the optimized cost of layer B? If the total bit budget is now shared across the two layers, how many more bits per weight should B receive?

<details>
<summary><strong>Worked solution to Problem 5.1</strong></summary>

**(a)** With no compensation the error is $\delta_1^2$. Increasing the second weight changes the residual to $\delta_1x_1-\Delta_2 x_2$. Its mean square is
$$(\Delta_2-0.98\delta_1)^2+(1-0.98^2)\delta_1^2.$$
Thus $\Delta_2=+0.98\delta_1$ and the minimum is $0.0396\delta_1^2$, a reduction by a factor $1/0.0396\approx25.25$. We have yet to round the adjusted second weight.

**(b)** Eliminate the second coordinate to get the first pivot. The second pivot is the original second diagonal entry.

| Layer | Trace | $S_1$ | $S_2$ | Sum | Geometric mean $g$ |
|---|---:|---:|---:|---:|---:|
| A | 2 | 0.0396 | 1 | 1.0396 | $\sqrt{0.0396}\approx0.1990$ |
| B | 2 | 1 | 1 | 2 | 1 |

A trace rule cannot distinguish the layers. At equal rounding variance in both columns, A has the smaller compensated cost.

**(c)** Write $b=(b_1+b_2)/2$. The product $v_1v_2=c^2 2^{-4b}$ is fixed. Therefore
$$S_1v_1+S_2v_2\ge2\sqrt{S_1S_2v_1v_2}=2cg\,2^{-2b}.$$
The rates can attain equality by making $S_1v_1=S_2v_2$. At equal average rates B now costs $g_B/g_A\approx5.03$ times as much as A. When we can also divide bits between the layers, the same argument makes the two layer costs equal. Solving $g_B2^{-2b_B}=g_A2^{-2b_A}$ gives
$$b_B-b_A=\tfrac12\log_2(g_B/g_A)\approx1.16.$$
The continuous allocation is a guide. A file format that permits only a few discrete rates may require a different allocation.

</details>


<a id="problem-5-2"></a>

#### Problem 5.2 (★★ Proof) · When can a local improvement be trusted?

**(a)** Let $Q$ round to the nearest point in $\mathcal C=\{-1,0,1\}$. At $w=0.35$ compare $Q(w)$ with $Q(3w)/3$. How would you change the codebook so the two calculations agree for every weight, assuming corresponding tie rules (`Q.DISC-A`)?

**(b)** Two groups have response bounds $L_1=1$ and $L_2=3$. Choose positive weights summing to one. Use Cauchy–Schwarz to minimize $L_1^2/\omega_1+L_2^2/\omega_2$ and prove uniqueness. Compare the minimum with the value for equal shares (`Q.2-SINK-B`).

**(c)** Let an allocation $\widehat a$ minimize $\widehat L$ over a finite nonempty set of files under a common byte budget. Suppose $|L(a)-\widehat L(a)|\le\epsilon$ for every feasible file. Prove $L(\widehat a)\le\min_a L(a)+2\epsilon$. Can equality occur (`Q.RD`)?

<details>
<summary><strong>Worked solution to Problem 5.2</strong></summary>

**(a)** Direct rounding gives $Q(0.35)=0$. Scaling gives $Q(1.05)/3=1/3$. Moving the codebook to $3\mathcal C=\{-3,0,3\}$ moves every decision boundary by the same factor. The second calculation now returns zero. This works everywhere by Theorem 16.1.

**(b)** Apply Cauchy–Schwarz to the two vectors with entries $\sqrt{\omega_g}$ and $L_g/\sqrt{\omega_g}$.
$$\sum_g L_g^2/\omega_g=\left(\sum_g\omega_g\right)\left(\sum_g L_g^2/\omega_g\right)\ge\left(\sum_gL_g\right)^2=16.$$
Equality requires $L_g/\omega_g$ to be the same for both groups. The sum constraint fixes $(\omega_1,\omega_2)=(1/4,3/4)$. Uniform weights give $1/(1/2)+9/(1/2)=20$, 25% above the minimum.

**(c)** Let $a^\star$ minimize $L$. Use the error bound at each of the two files.
$$L(\widehat a)\le\widehat L(\widehat a)+\epsilon\le\widehat L(a^\star)+\epsilon\le L(a^\star)+2\epsilon.$$
For equality, let the true costs be $0$ and $2\epsilon$ and the estimated costs both be $\epsilon$. A tie rule that selects the second file loses exactly $2\epsilon$.

</details>


<a id="problem-5-3"></a>

#### Problem 5.3 (★★★ Diagnosis) · A tied decision and a table swap

**(a)** A teacher assigns probabilities $p=(0.55,0.43,0.02)$ to three answers. Find the nearest distribution in forward KL at which answer 2 ties or beats answer 1. Compute the original log-probability margin and the smallest possible $\ell_\infty$ logit change that closes the margin (`Q.KL-FLIP` and `Q.MARGIN`).

**(b)** A two-pass model reads the same index $q_i$ from two tables, $c^A=\mu+v$ and $c^B=\mu-v$. Give a concrete example in which both passes contribute equally and the second table cannot reduce the best loss. Explain this using Theorem 18.1 (`U.L3-A`).

**(c)** In a different linearized fit, keep $\mu$ fixed and write $L(t)=\|r_0+tDv\|^2$. You measure $L(1)=1.40$, $L(-1)=1.00$ and $L(0)=1.15$. Which table order is better? Is that order at unit magnitude the best possible choice if we can scale $v$ freely?

<details>
<summary><strong>Worked solution to Problem 5.3</strong></summary>

**(a)** Average the two leading probabilities and leave the third alone. Theorem 17.2 gives $q^\star=(0.49,0.49,0.02)$ and
$$D_{\rm KL}(p\Vert q^\star)=0.55\ln(0.55/0.49)+0.43\ln(0.43/0.49)\approx0.0073654\text{ nats}.$$
This is a tie. Transferring an arbitrarily small additional mass from answer 1 to answer 2 gives a strict reversal.

The log-probability margin is $m=\ln(0.55/0.43)\approx0.24613$. Since the difference of two logit changes is at most $2\|\delta\|_\infty$ in magnitude, we need $\|\delta\|_\infty\ge m/2$. Taking $\delta=(-m/2,m/2,0)$ attains the bound, about 0.12307.

**(b)** Let the model return the average of the two table values for each weight. Each output is $(\mu_{q_i}+v_{q_i}+\mu_{q_i}-v_{q_i})/2=\mu_{q_i}$. Hence $D_q=0$, so $D_\perp^\top r=0$ for every residual. No gain is possible.

**(c)** Subtract the two orders. Their difference $0.40=4\langle r_0,Dv\rangle$ is positive, so swapping the tables reduces the loss from 1.40 to 1.00. Averaging the two losses removes the cross term. This gives $\|Dv\|^2=(1.40+1.00)/2-1.15=0.05$. Thus
$$L(t)=1.15+0.20t+0.05t^2=0.95+0.05(t+2)^2.$$
The best setting is $t=-2$. It predicts a loss of 0.95 if that scaling is permitted and the linearized calculation remains applicable.

</details>


<a id="problem-5-4"></a>

#### Problem 5.4 (★★★★ Design) · Which errors cancel, and when should the loop stop?

**(a)** Compute the coherence ratio $\mathcal R_4$ for each sequence of scalar contributions $(1,1,1,1)$, $(1,-1,1,-1)$ and $(1,1,-1,1)$. Does a ratio of one require independent errors?

**(b)** Three targets $w=(0,1,5)$ must use the one-bit indices $q=(0,0,1)$. The odd-pass shares are $a=(0.75,0.25,0.50)$, giving effective weights $\widehat w_i=a_i c^A_{q_i}+(1-a_i)c^B_{q_i}$. Minimize the sum of squared errors first for a tied table $c^A=c^B$, then for separate tables. Which storage costs are equal (`U.L3-B`)?

**(c)** In Theorem 18.2 take $\rho=2$ and $\sigma=0.05$. Evaluate the risk for $T=1,\ldots,5$. Use the threshold inequality to prove which depth is best over *all* positive integers (`U.L4-B`).

<details>
<summary><strong>Worked solution to Problem 5.4</strong></summary>

**(a)** In each case the sum of individual squares is 4. The squared sums are 16, 0 and 4. The ratios are therefore 4, 0 and 1. In the last example the positive and negative cross terms add to zero. Now draw one fair sign $Z$ and use the four errors $(Z,Z,-Z,Z)$. The ratio is one on every draw, yet the first error determines all the others.

**(b)** Index 1 can store 5. With a tied table, index 0 minimizes $\mu_0^2+(\mu_0-1)^2$ at $\mu_0=1/2$, giving total loss $1/2$. With separate tables, take $c^A=(-1/2,5)$ and $c^B=(3/2,5)$.

| Target | Contribution from A | Contribution from B | Total |
|---|---:|---:|---:|
| 0 | $-3/8$ | $3/8$ | 0 |
| 1 | $-1/8$ | $9/8$ | 1 |
| 5 | $5/2$ | $5/2$ | 5 |

The paired loss is zero. Both designs use three index bits before padding. The second design needs an additional table unless the decoder can reconstruct it from other stored information.

**(c)** Here $S_T=(4^T-1)/3$ and $\sigma^2=0.0025$. The entries below are rounded separately.

| $T$ | $S_T$ | $1/T$ | $1/S_T$ | $\sigma^2 S_T$ | Total risk |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1.0000 | 1.0000 | 0.0025 | 2.0025 |
| 2 | 5 | 0.5000 | 0.2000 | 0.0125 | 0.7125 |
| **3** | **21** | 0.3333 | 0.0476 | 0.0525 | **0.4335** |
| 4 | 85 | 0.2500 | 0.0118 | 0.2125 | 0.4743 |
| 5 | 341 | 0.2000 | 0.0029 | 0.8525 | 1.0554 |

At $T=2$ the threshold $1/(5\cdot21)+1/(6\cdot16)\approx0.01994$ exceeds $0.0025$. Taking the third observation helps. At $T=3$ the threshold $1/(21\cdot85)+1/(12\cdot64)\approx0.001862$ falls below $0.0025$. Taking the fourth hurts. The threshold decreases strictly with $T$, so the unique minimum is $T^\star=3$.

</details>


---

# Part VI · Why Transformer KV Caches Can Be Much Smaller

In Chapter 18 the model read two numbers before it knew which operation to perform. Now suppose we have to make room in memory before the sign arrives. A summary that preserves the sum could lose the difference. Which questions must a smaller memory still answer?

---

<a id="chapter-19"></a>

## Chapter 19 · Attention Is a Reverse Measurement System
### *Exact merges, local approximations and the cost of deleting a slot*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-19)

<a id="section-what-can-a-future-query-see"></a>

#### What can a future query see?

A memory has two slots. The first has key $-1$ and value $2$, the second key $+1$ and value $6$. A query $q$ gives them weights proportional to $e^{-q}$ and $e^q$. The answer is
$$F(q)=\frac{2e^{-q}+6e^q}{e^{-q}+e^q}=4+2\tanh q.$$

At $q=0$ the answer is $4$. One slot holding $4$ would do. Try a query that gives the second slot three times the weight of the first. Since $e^{2q}=3$, this means $q=\tfrac12\log 3$. The answer is now $(2+3\cdot6)/4=5$. Our single slot still answers $4$.

A Transformer stores past keys and values in a **KV cache**. Keeping one pair for every token, in every KV head, in every attention layer adds up. Take 32 layers, 8 KV heads per layer and 32,768 tokens. A key and a value of 128 coordinates each occupy $256\cdot2=512$ bytes in 16-bit storage. The cache for one conversation takes
$$32\cdot8\cdot32{,}768\cdot512=2^{32}\text{ bytes}=4\text{ GiB}.$$

In Chapter 7 we varied a neuron's weights to probe a fixed set of data points. Here the reader supplies the probe after we have stored the points. The key question is which **response function** the cache must preserve on the set $Q$ of future queries.

Write each visible slot as $(k_i,v_i,a_i)$ with key $k_i$, value $v_i$ and mass $a_i>0$. Ordinary slots have mass 1. A mass of 3 has the same effect as three identical copies. Absorb the usual factor $1/\sqrt{d_k}$ into the query. In one head the softmax weights and the answer are
$$D(q)=\sum_i a_i e^{q^\top k_i},\qquad p_i(q)=\frac{a_i e^{q^\top k_i}}{D(q)},$$
$$N(q)=\sum_i a_i e^{q^\top k_i}v_i,\qquad F_C(q)=\frac{N(q)}{D(q)}=\sum_i p_i(q)v_i.$$
A **virtual slot** can have a new key, value and mass. We will ask for exact equality on a whole set of queries, then relax the requirement to agreement near one query.

#### Which slots can merge exactly?

Suppose all queries lie in a linear subspace $S$. Only the orthogonal projection $P_S k_i$ affects the score. For example, a query $(t,0)$ gives the same score to $(1,2)$ and $(1,-3)$. If two keys have equal projections, the ratio of their weights is fixed. We can replace both by their total mass and their mass-weighted mean value.

<a id="figure-fig08_kv_axes"></a>

**[Figure 19.1 · When can two cache slots answer as one?](../docs/ch19.html#fig-fig08_kv_axes)**

![When can two cache slots answer as one?](figures/fig08_kv_axes.png)

With equal projected keys, a mass of 2 at value 10 and a mass of 3 at value 20 can be replaced by mass 5 at value 16. Every query in the subspace gets the same answer, even with other slots present.

Why keep the mass? In Figure 19.1, a slot of value 16 gives the correct answer by itself at any positive mass. Add a third slot of value 0 and mass 5 with the same projected key. What answer does the original cache give? What if we gave the merged slot mass 1?

<details>
<summary><strong>Check both denominators</strong></summary>

The common exponential cancels. The original answer is $(2\cdot10+3\cdot20)/(2+3+5)=8$. A slot of mass 5 at value 16 preserves it. Using mass 1 gives $16/(1+5)=8/3$. Agreement on a group in isolation can fail as soon as another group competes for attention.

</details>

In Chapter 7, turning the axis made two triangles agree in projection. Here we can turn it to tell two keys apart. Keep the original keys $(1,2)$ and $(1,-3)$. A tiny upward tilt raises the first score and lowers the second. Which value should get more weight than before?

<a id="figure-key_projection"></a>

**[Figure 19.2 · When do the two keys part company?](../docs/ch19.html#fig-key_projection)**

![Take keys (1, 2) and (1, −3), masses 2 and 3, and values 10 and 20. For horizontal queries both projected keys equal 1. With a positive tilt and t = 1, the weight shifts toward the first value.](figures/key_projection.png)

The score difference is 5t sin θ. A horizontal line gives zero at every t. Tilt the line and reversing the query reverses the score difference.

Take $q=t(\cos\theta,\sin\theta)$. Subtracting the scores cancels their common term $t\cos\theta$. The ratio of the first weight to the second is $(2/3)e^{5t\sin\theta}$. At $t=1$ and $\theta=30^\circ$ this is about $8.12$. The answer moves from 16 toward 10 even though the stored values are unchanged.

For whole caches, even the denominators can differ. Shifting every key by the same vector multiplies both numerator and denominator by a common exponential. The following test covers that case too.

<a id="theorem-19-1"></a>

> **Theorem 19.1 (Equality of attention responses, `KV.U1-E`).** Let two finite, nonempty caches have positive masses. Their responses agree on a nonempty relatively open subset of $S$ if and only if, for every distinct projected sum $b$,
> $$\sum_{i,j:\,P_S(k_i+\widehat k_j)=b}a_i\widehat a_j(v_i-\widehat v_j)=0.$$
> In that case they agree throughout $S$.

**Proof.** Cross-multiply the two positive denominators. The difference is
$$N\widehat D-\widehat N D=\sum_{i,j}a_i\widehat a_j e^{q^\top(k_i+\widehat k_j)}(v_i-\widehat v_j).$$
Grouping equal exponents gives the displayed coefficients. If they vanish, the responses agree. For necessity, take a line $q=q_*+tu$ through an interior point of the query set in $S$. Choose $u\in S$ so the numbers $u^\top b$ are distinct. Each pair rules out just one hyperplane of directions. For $m$ distinct sums, take derivatives of orders $0,\ldots,m-1$ at $t=0$. The resulting Vandermonde matrix is invertible, so every coefficient times $e^{q_*^\top b}$ is zero. Each exponential is positive. With just one sum we can read off the coefficient directly. $\square$

If keys and masses stay fixed, the denominators already agree. Applying the same argument to the numerators identifies $\sum_{i:P_Sk_i=u}a_i v_i$ for each projected key $u$. Distinct projected keys then identify individual values. A good fit on a finite sample of queries alone gives no such conclusion.

For queries in an affine set $q_*+S$, absorb $e^{q_*^\top k_i}$ into each mass first. For causal attention use the visible slots for each mask. Problem 6.3 asks how rotations, shared heads and query normalization change the test.

#### What does a small change of query do?

Choose a group $g$ of slots and an anchor query $q_0$. Write $Z_g$ for its denominator, $A_g=\log Z_g$ and $F_g$ for its answer, using weights normalized **within the group**. At $q_0$ let $\mu_k,\mu_v$ be the weighted means. For $q=q_0+\delta$, the change in score of slot $i$ is $x_i=\delta^\top k_i$. Only differences among these changes matter for the weights within $g$. Their **logit span** is
$$R_g(\delta)=\max_{i\in g}x_i-\min_{i\in g}x_i.$$
Changes of $(100,100,100)$ leave the within-group weights alone but increase the group's log mass by 100. Changes of $(-1,0,1)$ have span 2. Along $q_0+t\delta$, differentiating a normalized weight gives $p_i'=p_i(x_i-\sum_j p_j x_j)$. Hence at the anchor,
$$\nabla A_g=\mu_k,\qquad \nabla^2 A_g=H=\operatorname{Cov}(k,k),$$
$$DF_g=C_g=\operatorname{Cov}(v,k)=\sum_i p_i(v_i-\mu_v)(k_i-\mu_k)^\top.$$

In the two-slot example at zero, $\mu_k=0$, $\mu_v=4$ and $C_g=2$. The linear prediction at $q=0.1$ is $4.2$. The exact answer is about $4.19934$. If $D_g=\max_{i,j\in g}\|v_i-v_j\|_2$, the following bound gives an error at most $4(0.2)^2/8=0.02$.

$$\|F_g(q_0+\delta)-\mu_v-C_g\delta\|_2\le D_g R_g(\delta)^2/8.$$

<details>
<summary><strong>Where the factor 1/8 comes from</strong></summary>

Along the line let $\bar x=\sum_i p_i x_i$ and $F=\sum_i p_i v_i$. Differentiate once more to get
$$F''(t)=\sum_i p_i(v_i-F)(x_i-\bar x)^2.$$
Every $v_i$ is within $D_g$ of the convex combination $F$. The variance of $x$ is at most $R_g^2/4$ because the mean minimizes expected squared distance and the midpoint of the range is at distance at most $R_g/2$ from every $x_i$. Integrating $F''(t)$ against $1-t$ from 0 to 1 gives the extra factor $1/2$.

</details>

#### How many slots preserve the slope?

Suppose we want the same group mass $Z_g(q_0)$, means $\mu_k,\mu_v$ and full derivative $C_g$. With unrestricted virtual keys, values and positive masses, the smallest possible count is
$$b=1+\operatorname{rank}(C_g).$$
For the example $C_g=2$ is a one-by-one matrix of rank 1. The two slots are necessary even to match the slope at zero. With 120 slots in three key dimensions, the same test calls for at most four.

<details>
<summary><strong>Construct the slots from a simplex (MMA.2)</strong></summary>

For $b$ slots the centered keys satisfy $\sum_j p_j(k_j-\mu_k)=0$ with every $p_j>0$. This linear dependence limits their span to at most $b-1$ dimensions. The cross-covariance can have no larger rank.

Conversely, write $C_g=AB^\top$ with $r=\operatorname{rank}(C_g)$ columns in each factor, for example by splitting the singular values evenly between the two factors. Choose $b=r+1$ points $s_j$ in $\mathbb R^r$ with mean zero and $b^{-1}\sum_j s_js_j^\top=I_r$. Take the rows of a matrix whose columns form an orthonormal basis of $\mathbf1^\perp$ in $\mathbb R^b$ and multiply them by $\sqrt b$. These points form a regular simplex. For $r=1$ they are $-1$ and $1$.

Set $\widehat k_j=\mu_k+Bs_j$, $\widehat v_j=\mu_v+As_j$ and
$$\widehat a_j=\frac{Z_g(q_0)}{b}\exp(-q_0^\top\widehat k_j).$$
Every slot has equal weight at the anchor. Averaging recovers the two means and the cross-covariance $AB^\top=C_g$. For $r=0$ use a single slot at the two means.

</details>

When both groups agree to first order, subtract their linear predictions and apply the preceding error bound twice. The resulting bound is $(D_gR_g^2+\widehat D_g\widehat R_g^2)/8$. Check the **new** span and diameter too. Rescaling a factorization can make one of them large.

#### Can the rest of the cache tell?

In the opening example replace the keys by $\pm 2$ and the corresponding values by $3,5$. The new response $4+\tanh(2q)$ has the same value and slope at zero as the original $4+2\tanh q$. At $q=\tfrac12\log 3$ it gives $4.8$ instead of $5$. The mass has also changed from $2\cosh q$ to $2\cosh(2q)$. That affects how much attention the other groups receive.

To preserve the curvature of the log mass as well, match the key covariance $H$. The minimum count for all these targets is $1+\operatorname{rank}(H)$, which can exceed the count for $C_g$ alone. When the anchor mass, key mean and $H$ agree, the log masses satisfy the cubic bound (`MOM.3`, `KV.U1b+`)
$$|A_g(q)-\widehat A_g(q)|\le \frac{R_g(\delta)^3+\widehat R_g(\delta)^3}{36\sqrt3}.$$

<details>
<summary><strong>Match the key covariance or fit one direction (MMA.4b and MMA.2c)</strong></summary>

As before, $b$ slots allow covariance rank at most $b-1$. If $Hz=0$, the projected keys $z^\top k_i$ have zero variance, so $C_gz=0$. In particular, if $H=0$, then $C_g=0$ and one slot suffices.

Otherwise factor $H=BB^\top$ with $B$ of full column rank. Since $\ker B^\top=\ker H\subseteq\ker C_g$, each row of $C_g$ lies in the row space of $B^\top$. Thus $AB^\top=C_g$ has a solution, for example $A=C_g(B^\top)^\dagger$. Use these factors in the simplex construction. The new key covariance is $BB^\top=H$.

With only two slots and a rank-one factorization $C_g=u k^\top$, we can scale the key offsets to $\pm\sqrt\rho\,k$ and the value offsets to $\pm u/\sqrt\rho$ for $\rho>0$. To fit $\delta^\top H\delta$ by $\rho(k^\top\delta)^2$ under a distribution of query changes with finite fourth moments, minimize the mean squared difference. Differentiation gives
$$\rho_Z^*=\frac{\mathbb E[(\delta^\top H\delta)(k^\top\delta)^2]}{\mathbb E[(k^\top\delta)^4]}$$
when the denominator is positive. Even this best scale can miss curvature in other directions.

</details>

<details>
<summary><strong>Why the log-mass error is cubic</strong></summary>

The third derivative of $A_g(q_0+t\delta)$ is the third central moment of the score changes $x_i$ under the current weights. Its absolute value is at most $R_g^3/(6\sqrt3)$.

To see the constant, center the $x_i$. Peel off mass at a negative point $-u$ and a positive point $v$ in the ratio $v:u$, exhausting one of the two masses. The remainder still has first moment zero. Repeat until only mass at zero remains. Each normalized pair has third moment $uv(v-u)$. Put $z=|v-u|/(u+v)$. Its magnitude is $(u+v)^3 z(1-z^2)/4$. Since $u+v\le R_g$ and the maximum on $[0,1]$ occurs at $z=1/\sqrt3$, the stated bound follows for every pair and their mixture.

The two Taylor polynomials agree through degree two. Apply the remainder factor $1/6$ to each third-derivative bound and add.

</details>

<a id="section-which-two-slots-would-you-keep"></a>

#### Which two slots would you keep?

Put four keys at the corners $(\pm1,\pm2)$ of a rectangle. Give each mass 1 and use its horizontal coordinate as its value. You can afford two slots. Would you flatten the rectangle onto its horizontal axis or its vertical axis? Give each new slot mass 2.

The rectangle is twice as tall as it is wide. But try a horizontal query. It changes the balance between $-1$ on the left and $+1$ on the right. Flatten the rectangle onto the vertical axis and both new values are zero.

Write $q=(s,t)$. For the four corners we can sum over left and right separately from top and bottom. This gives
$$Z_g=4\cosh s\cosh(2t),\qquad F_g=\frac{4\sinh s\cosh(2t)}{Z_g}=\tanh s.$$
The horizontal pair gives $Z_g=4\cosh s$ and the same answer $\tanh s$ for **every** query. The vertical pair keeps the factor $\cosh(2t)$ but loses the horizontal slope.

Now add a slot at the origin with mass 1 and value 30. Try a vertical query that doubles the weight of each top corner. Before you look at the table, predict which pair will give the right answer.

<a id="figure-cache_corners"></a>

**[Figure 19.3 · Which pair keeps the answer when another slot joins?](../docs/ch19.html#fig-cache_corners)**

![Four corners at (±1, ±2) carry their horizontal coordinates as values. Double the weight of each top corner and halve the weight of each bottom corner. With value 30 at the origin, the corners, vertical pair and triangle give 5. The horizontal pair gives 6.](figures/cache_corners.png)

The horizontal pair keeps the group’s answer for every query. It changes how much weight the extra slot receives.

For $s=0$ and $t=(\log 2)/2$, the top two weights are 2 each and the bottom two are $1/2$ each. Left and right contributions cancel in the numerator. Including the new slot gives $30/(5+1)=5$. The horizontal pair gives $30/(4+1)=6$. The vertical pair gives 5 here, even though it fails the horizontal test.

**Why three slots?** At zero the four corners have $C_g=(1,0)$ and $H=\operatorname{diag}(1,4)$. Their ranks are 1 and 2. Two slots suffice for the slope. To keep the curvature of the log mass as well we need three. The triangle in the last row puts half the mass at the top and a quarter at each lower key. How far apart should the lower keys be?

<details>
<summary><strong>Check the triangle and find a query that exposes it</strong></summary>

Write the lower keys as $(\pm a,-2)$. They carry half the mass, so we need $a^2/2=1$. Put them $2\sqrt{2}$ apart, with mass 1 each, and put mass 2 at $(0,2)$. Again use the horizontal coordinate as the value. The mean is zero. The upper and lower rows each carry half the mass, so the vertical variance is 4. The two lower keys have opposite horizontal coordinates, so the cross terms cancel. This gives the required $H$ and its first row gives $C_g$.

As the query moves up, the triangle puts more weight on its one upper key. Only the two lower keys contribute to the horizontal slope. Write $r=e^{2t}$. At $(0,t)$ their combined share is $1/(1+r^2)$, so the slope is $2/(1+r^2)$. With $r=2$ it is $0.4$. The corners still give slope 1. A small horizontal step now separates the two answers.

</details>

[He and Yu](https://arxiv.org/html/2611.38381v2#Thmtheorem1) explain why adding a slot can reveal a difference in mass. [MoMA](https://arxiv.org/html/2612.24377v1#Thmproposition3) matches moments along selected key directions. The rectangle gives a reason to check the values when choosing those directions. Here the largest key variance is vertical and the entire change in the group answer is horizontal.

#### Which rows can we delete?

A large span can mean a single winning key. It can also mean a tie. In the **tropical limit**, scaling scores $(2,1,0)$ by a large positive number sends the first probability to 1. Scaling $(2,2,0)$ leaves the top two tied. Both spans grow at the same rate.

For a proposed nonempty retained set $S$, measure the missing mass $\tau=\sum_{i\notin S}p_i(q)$. If anything is deleted, the original response is $(1-\tau)F_S+\tau F_{S^c}$, where each term uses the conditional weights on its own set. With $D_V$ the diameter of all the values, the deletion error is
$$\|F-F_S\|_2=\tau\|F_{S^c}-F_S\|_2\le D_V\tau.$$
This is `KV.U1d`. The Lean declaration `support_deletion_bound` checks the norm step given the mixture and the diameter bound. At our three-to-one query, dropping the first slot loses mass $1/4$ and changes $5$ to $6$. The bound $4/4=1$ is attained.

For a change of logits $e_i$ on a fixed set of slots, let $R_e=\max_i e_i-\min_i e_i$. Cohen and Fausti's sharp total variation bound (`KV.U1a+`) gives
$$\operatorname{TV}(p,\widehat p)=\tfrac12\sum_i|p_i-\widehat p_i|\le\tanh(R_e/4).$$
Multiply by $D_V$ to bound the change of answer at fixed values. The lost and gained probabilities each sum to TV, so the difference is TV times a difference of two value averages.

<details>
<summary><strong>Why the span is divided by four</strong></summary>

Set $w_i=\exp(e_i)$, $m=\sum_i p_i w_i$, and let $a^2,b^2$ be the smallest and largest multipliers with $a,b>0$. If $a=b$, nothing changes. Otherwise $\widehat p_i=p_i w_i/m$. The graph of $|w-m|$ lies below the chord through the two endpoints. Taking its weighted average and dividing by $2m$ gives
$$\operatorname{TV}\le\frac{(b^2-m)(m-a^2)}{m(b^2-a^2)}\le\frac{b-a}{b+a}=\tanh(R_e/4).$$
The second inequality follows by expanding $(m-ab)^2\ge0$, the step checked by `tv_chord_bound`. Putting all mass at the two endpoints with mean $ab$ attains equality.

</details>

<a id="section-does-the-span-pick-a-compressor"></a>

#### Does the span pick a compressor?

Gnomon's `LLM-GAUGE-12` study used the median span across prefix blocks and reference queries. Above 8, it kept selected tokens. At or below 8, it also used virtual slots to summarize the remainder. The cutoff was an experimental choice. For a single change of logits with span 8, TV can be as high as 0.964. A median over queries and blocks gives no error guarantee for a particular query.

The study reports that all six preregistered checks passed on 18 validation articles. The span-based selection procedure was 6.81 times as fast as two-fold chronological validation on GPT-2 and 10.99 times as fast on Pythia-160M. These timings cover compaction. They do not give generation speed.

A separate all-layer test compressed the middle 640 slots of a GPT-2 prefix to 40. Perplexity was 23.205 with the full cache, 29.739 when retaining the slots with the highest root mean square attention (`TopK-RMS`), and 27.706 for the method combining selection, virtual slots and the next chapter's calibration (`RG-PA-NBAC`). The reported 31.1% reduction compares **excess** perplexity, from 6.534 to 4.501. The same rule gave worse perplexity than TopK-RMS on Qwen3-4B at all three tested ratios. One difference between the models is that several Qwen readers share the same memory.

<a id="section-sources-and-contributions-for-chapter-19"></a>

#### Sources and contributions for Chapter 19

**What we contribute.** The chapter characterizes equality by projected sums of key pairs and separates two matching targets. The Gnomon analysis gives the minimum slot count for the complete first-order response via cross-covariance rank, then fits curvature within a rank-one factorization.

##### Earlier and related work

- [Wainwright & Jordan (2008), Graphical Models, Exponential Families, and Variational Inference](https://www.cs.columbia.edu/~blei/fogm/2025F/readings/WainwrightJordan2008.pdf#page=62). Proposition 3.1 gives the log-partition derivatives. Adding a value statistic and taking the mixed derivative gives the attention Jacobian.
- [Cohen & Fausti (2023, revised 2024), Hyperbolic contractivity and the Hilbert metric on probability measures](https://arxiv.org/abs/2309.02413). Theorem 5.1 and Corollary 5.2.1 give the sharp Hilbert-to-variation bound. With TV equal to half the L1 distance, the log-likelihood ratio oscillation R gives tanh(R/4).
- [Sharma, Devi, Kapoor, Ram & Barnett (2009), A brief note on some bounds connecting lower order moments for random variables defined on a finite interval](https://www.researchtrend.net/ijtas/tas12/20%20R%20SHARMA.pdf). Corollary 1, equation (9), bounds the signed third central moment given mean and variance. Optimizing over feasible moments and including the two-point endpoint law yields the range-cubed bound. Taylor’s factor 1/6 gives the log-mass remainder.
- [Julier & Uhlmann (2002), Reduced sigma point filters for the propagation of means and covariances through nonlinear transformations](https://doi.org/10.1109/ACC.2002.1023128). The reduced sigma-point construction predates virtual KV slots. A centered simplex in r dimensions realizes isotropic covariance using r + 1 points.
- [Li, Li & Lan (2026), MomentKV: Closing the Directional Gap in KV Cache Eviction for Long-Context Inference](https://arxiv.org/abs/2606.01563). MomentKV stores the evicted count, key and value means and value–key covariance to repair attention. This is direct precedent for moment summaries of a discarded tail.
- [Bsmpx (2026), What Information Can Be Discarded?](https://zenodo.org/records/23943457). Table 6 tests merging identical key and value pairs on synthetic caches and retaining the count as a logit bias. With equal projected keys we can also merge different values by taking their mass-weighted mean.
- [He and Yu (2026), Append-Observational Geometry and Nonlinear Widths of Softmax Attention States](https://arxiv.org/html/2611.38381v2#Thmtheorem1). Theorem 1 shows how two choices of a new value at one fixed key identify both numerator and denominator. The four-corner example uses a single new value to expose a specific difference in mass.
- [Ying et al. (2026), MoMA: Query-Anchored Moment Merging for Reusable Video KV Caches](https://arxiv.org/html/2612.24377v1). The 15 December preprint gives equal-key merging in Proposition 1. Equation (7), Proposition 3 and Appendix A.8 give r + 1 regular-simplex slots with logit biases matching anchor mass, means, projected key covariance and output Jacobian. Their r counts selected key directions.
- [Usami, Hara, Tsuboi & Matsuda (2026), Exact Fusion of Softmax Attention Heads Can Require Exponentially Many Atoms](https://arxiv.org/abs/2611.02943). The exact fusion problem also compares normalized exponential sums on an open query set. Its atom-count obstruction concerns fusing heads. Theorem 19.1 compares two fixed caches by grouping projected key sums.

##### Project records

- [LocalSymmetry / Gnomon (2026), Gauge-Calibrated and Prior-Anchored Attention Compaction: Rank Barriers, Nullspace Collapse, and Zero-Cost Regime Routing in Transformer KV Caches](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction). The 18 December working draft supplies MMA.2, MMA.2b–c, MMA.4b, MMA.8 and the LLM-GAUGE-12 and all-layer comparisons. MomentMatchedAttention.lean checks the rank obstruction, simplex identities given their inputs and gauge identities. The curvature argument is in the manuscript.
- [LocalSymmetry / Gnomon (2026), Span calculation](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/code/e2e_kv_engine.py#L573-L583) and [all-layer results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/results/results_e2e_small_confirm.json). The engine takes a median over the sampled queries and key blocks for one head. The GPT-2 figures use the 16× entries for full attention, TopK-RMS and the routed method.

---

<a id="chapter-20"></a>

## Chapter 20 · What a Transformer Actually Needs to Remember
### *Calibration, shared keys, shorter values and recurrent state*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[PREREGISTERED]` · `[EMPIRICAL]`

[Sources and contributions](#sources-and-contributions-for-chapter-20)

#### Which query exposes a bad fit?

Take the noon and dusk readings from the [river gauge](#figure-river_table). Give noon the key $-1$ and dusk the key $+1$. Memory A holds Monday’s readings $(2,6)$. Memory B holds Tuesday’s $(6,2)$. A third memory holds just the number $4$. Suppose we test them only on $q=0$.

All three answers agree. Before looking at the other rows, predict which memory will give the largest answer when the **first** slot gets three quarters of the weight.

<a id="figure-cache_swap"></a>

**[Figure 20.1 · Which query notices the swap?](../docs/ch20.html#fig-cache_swap)**

![Take keys −1 and +1 with equal masses. At queries −(log 3)/2, 0 and (log 3)/2, values (2, 6) return 3, 4, 5. Swapping the values gives 5, 4, 3. One slot with value 4 always returns 4.](figures/cache_swap.png)

A calibration set containing only the middle query cannot distinguish these memories. One more query with unequal key weights can.

At three to one in favor of the first slot, B answers $5$ and A answers $3$. Reverse the query and we get the weighted mean from Chapter 1. The weight ratio is $e^{2q}$ in favor of dusk, so $q=(\log 3)/2$ gives dusk three quarters of the weight. Now give the favored slot 90% of the weight. The gap grows to $3.2$. Testing the middle row a thousand times would leave this difference undetected.

In **attention matching** we choose a smaller set of slots, then adjust them to reproduce the answers of the original cache on some calibration queries. Rows like that middle one tell us what the fit can learn. Can the original slot values tell us what the calibration rows leave out?

#### What does the fit leave alone?

Let $X$ contain one row of attention weights per calibration query. With the weights fixed, fitting new values $\Theta$ to a matrix of target answers $Y$ is a linear least-squares problem. In our example $X=(1/2,1/2)$ and $Y=(4)$. Every pair with sum 8 fits exactly. The shortest pair is $(4,4)$, which loses the order.

To make small changes to an existing memory, measure the distance to its original values $\Theta_{\rm prior}$. With $\lambda>0$, minimize
$$\|X\Theta-Y\|_F^2+\lambda\|\Theta-\Theta_{\rm prior}\|_F^2.$$
The centered ridge solution in dual form is
$$\widehat\Theta=\Theta_{\rm prior}+X^\top(XX^\top+\lambda I)^{-1}(Y-X\Theta_{\rm prior}).$$
Every correction is in the row space of $X$. Its projection onto the **calibration nullspace** is zero, giving the identity (`KV.U1e`)
$$P_{\ker X}\widehat\Theta=P_{\ker X}\Theta_{\rm prior}.$$

<details>
<summary><strong>Derive the update without inverting a large matrix</strong></summary>

Put $U=\Theta-\Theta_{\rm prior}$ and $R=Y-X\Theta_{\rm prior}$. Differentiating gives $(X^\top X+\lambda I)U=X^\top R$. Solve $(XX^\top+\lambda I)Z=R$ and take $U=X^\top Z$. Substitution verifies the equation. Both coefficient matrices are positive definite since $\lambda>0$. The dual solve uses one row per calibration query, useful when queries are fewer than retained slots.

</details>

Try a harder fit. Keep the prior $(2,6)$, but suppose the full cache answered $5$ on the calibration row $(1/2,1/2)$. With $\lambda=1/2$, what happens to the mean and the difference?

<details>
<summary><strong>Work out both coordinates</strong></summary>

The residual is $5-4=1$ and $XX^\top+\lambda I=1$. The update is $(1/2,1/2)^\top$. The new pair $(2.5,6.5)$ averages to $4.5$ and still differs by $4$. The direction $(-1,1)^\top$ lies in $\ker X$.

A new query with weights $(1/4,3/4)$ now gives $5.5$, half a unit above its prior answer. It uses both the mean and the difference. Only the difference was protected. Starting with the reversed prior would preserve the reversed order just as faithfully.

</details>

#### What do we fit when we drop a slot?

The fit has two jobs. The retained group must compete with the rest of the cache for the right share of attention. It must also return the right conditional average. Following Zweiger and colleagues, fit the mass first and the values second.

1. **Mass.** Normalize over the original group. Keep just the columns for the selected slots in a matrix $M$. A row summing to $0.6$ means that 40% of the group's mass went to deleted slots. Fit multipliers $B$ so $MB\approx\mathbf1$. Each entry of $MB$ is the proposed group mass divided by the original group mass for that query.
2. **Values.** For each $B_j>0$ add $\beta_j=\log B_j$ to the retained score. Omit any slot with multiplier zero. Normalize within the smaller group to obtain $X$. Fit $X\Theta\approx Y$ to the original group responses.

The original attention matching recipe uses nonnegative least squares for the multipliers and least squares for the values. Gnomon's prior-anchored version (`PA-AM`) applies centered ridge to both fits. The priors are $\mathbf1$ and the selected values $V_{\rm sel}$. The projection identity holds for each **unconstrained** fit with its own fixed matrix. The implementation clips the mass multipliers to $[0.1,20]$ before taking logarithms. Clipping can change the projection, and the second fit uses weights computed after clipping.

#### Why give readers separate biases?

In grouped-query attention (GQA), several query heads read the same keys and values. Suppose one reader gave a retained slot half of a group's original mass and another gave it a quarter. If this is the only slot we keep in that group, the two readers need multipliers 2 and 4 to restore group mass. Sharing a single multiplier forces a compromise.

There is a useful check from [Chapter 2](#section-can-one-bias-per-key-work-for-every-query). On a full table of queries and visible keys, one bias per key can reproduce all the requested attention weights exactly when each desired score change splits into a row constant and a key bias. Two readers who need different changes in the score gap between the same two keys fail this test. Separate biases can resolve that conflict across readers. They still have to serve every query within a reader.

On Qwen3-4B, 32 query heads share 8 KV heads, four readers per bank. Storing a bias for each reader costs four 16-bit numbers per slot. Against 128 key and 128 value coordinates at the same precision, that adds $4/256=1.5625\%$. The fraction rises when the keys and values use fewer bits.

Gnomon's coupled empirical Bayes fit (`Q.5`) estimates a shared center $B_0$ together with a vector $B_g$ for each reader. A reader with little evidence stays close to the group. For the combined experiment, the selected values stayed fixed. The experiment also changed the way the slots were selected.

<details>
<summary><strong>Fit the center and the readers together</strong></summary>

For the matrix $M_g$ of reader $g$, minimize
$$\lambda_0\|B_0-\mathbf1\|_2^2+\sum_g\bigl(\|M_gB_g-\mathbf1\|_2^2+\lambda_h\|B_g-B_0\|_2^2\bigr).$$
For a given $B_0$, the ridge update above gives
$$B_g=B_0+M_g^\top(M_gM_g^\top+\lambda_h I)^{-1}(\mathbf1-M_gB_0).$$
Differentiating with respect to the shared center gives $\lambda_0(B_0-\mathbf1)=\lambda_h\sum_g(B_g-B_0)$. Substituting the reader updates leaves one linear system for $B_0$. Solve it before clipping the individual multipliers. The combined experiment used $\lambda_0=0.02$ and $\lambda_h=0.015$.

</details>

**Selecting a slot by deleting it.** Suppose at least two slots are visible in a group with answer $F$. Remove slot $j$ and renormalize. The new answer is $(F-p_j v_j)/(1-p_j)$, so the change has size
$$\frac{p_j}{1-p_j}\|F-v_j\|_2.$$
Even a slot with high weight can be cheap to remove if its value is close to the current answer. The combined method (`eb_coupled_del_vfreeze`) ranked slots by the average squared change over calibration queries and readers, keeping the largest. The code floors the denominator at $10^{-4}$. Deleting several slots at once changes the weights again, so this ranking is a heuristic for the joint choice.

<a id="section-what-did-the-comparisons-show"></a>

#### What did the comparisons show?

**WikiText-103.** In Gnomon's reproduction of attention matching, the `PG2` run on Pythia-160M reached 228.9 million perplexity when 640 middle slots became 160. With 124 reference queries, a 160-column value fit has at least 36 unconstrained directions. This explains why many fits can agree on calibration. It cannot by itself explain the size of that perplexity.

Across GPT-2, Pythia-160M and Qwen3-4B at three compression ratios, PA-AM had lower aggregate perplexity than both PG2 and zero-centered ridge in all nine comparisons. Compaction was 2.48 to 3.89 times as fast as PG2. Averages hide variation. At 16× on GPT-2, PA-AM improved on PG2 on just 15 of 32 documents, below the planned 75% threshold.

On Qwen3-4B, a simpler choice beat PA-AM at all three ratios. TopK-RMS kept the slots with the highest root mean square attention and left them unchanged. The table adds the later experiment with coupled biases, deletion scores and frozen values (`exp_b2_del_vfreeze`). The ratio applies to the middle of the prefix. The three methods are scored by perplexity, where lower is better. Full attention gave 10.9291.

| Ratio | Slots | TopK-RMS | PA-AM | Combined |
|---|---:|---:|---:|---:|
| 4× | 352 | 11.7646 | 12.0951 | 11.3444 |
| 8× | 240 | 12.2797 | 12.6099 | 11.5235 |
| 16× | 184 | 12.9087 | 13.0647 | 12.0751 |

The prefix has 1,024 slots. Eight initial and 120 recent slots stay in every cache. For example, at 16× we keep $128+896/16=184$, so the **whole prefix** shrinks by a factor of $1024/184\approx5.57$. At 4× and 8× the corresponding factors are 2.91 and 4.27. These are slot counts. Chapter 21 counts bytes.

<details>
<summary><strong>Check the comparisons document by document</strong></summary>

The study scored 127 next-token transitions in each 128-token continuation. A win means that the combined method had lower loss on one document. The two-sided paired Wilcoxon signed-rank test uses all 24 document differences. The comparison with frozen RMS changes only the selection rule. Both methods use coupled biases and frozen values.

| Ratio | Rival | Wins | $p$ |
|---|---|---:|---:|
| 4× | PA-AM | 23 | $2.38{\times}10^{-7}$ |
| 4× | TopK-RMS | 21 | $5.33{\times}10^{-5}$ |
| 4× | Frozen RMS | 18 | $0.00065$ |
| 8× | PA-AM | 24 | $1.19{\times}10^{-7}$ |
| 8× | TopK-RMS | 21 | $3.93{\times}10^{-6}$ |
| 8× | Frozen RMS | 21 | $3.93{\times}10^{-6}$ |
| 16× | PA-AM | 21 | $1.67{\times}10^{-6}$ |
| 16× | TopK-RMS | 19 | $5.33{\times}10^{-5}$ |
| 16× | Frozen RMS | 13 | $0.143$ |

At 16× the combined method wins 21 times against PA-AM and 19 times against TopK-RMS. Change only the selection rule and the count drops to 13. This gives weaker evidence for the contribution of deletion scoring alone. These are unadjusted comparisons on previously inspected data.

</details>

**QuALITY.** Which queries are available when the cache is compressed? For context prefill, the fit can use queries sampled across the passage. For the recent condition, it uses queries near the end. The counts below are correct answers out of the same 179 multiple-choice questions. Full attention answered 121 correctly.

| Queries and ratio | PG2 | TopK-RMS | PA-AM | Combined |
|---|---:|---:|---:|---:|
| Passage 10× | 63 | 100 | 103 | 106 |
| Passage 20× | 76 | 95 | 93 | 101 |
| Recent 10× | 75 | 94 | 96 | 91 |
| Recent 20× | 57 | 81 | 81 | 84 |

With passage queries at 10× the combined method answered 106/179 (59.22%) correctly. With recent queries at the same ratio it trailed both TopK-RMS and PA-AM. PA-AM compacted 1.50 to 1.67 times as fast as PG2 on these four conditions. TopK-RMS compacted 2.34 times as fast as PA-AM in the first row.

These are historical comparisons. The combined method was a follow-up on the same panels. The 20 QuALITY records draw from only 12 distinct articles. For uncertainty, resample whole articles with all their questions. A single row cannot settle the original four-condition prediction.

There is also a numerical control to repeat. Running the original Qwen baseline through the cache injection code without changing the cache shifted negative log likelihood by 0.002723 nats. This passed the runner's 0.01 check but missed the planned 0.001 tolerance. The follow-up reused baseline results and used a different injection path. Replay both paths at the same precision before attributing small differences to compression. Subtracting the control discrepancy from each comparison would assume the discrepancy is constant across methods.

#### Can we store shorter values?

We have changed the number of rows. Now hold attention weights fixed and ask how many coordinates we need per row. Let $h=\sum_i p_i v_i$ and let $O$ map this head's answer to its contribution $Oh$. A rank-$r_v$ replacement $O'=LR$ lets us store only $Rv_i$ because
$$O'h=L\sum_i p_i(Rv_i).$$

The best such map in mean squared error depends on how the head is used. With $\Sigma_h=\mathbb E[hh^\top]$ the uncentered second moment, the value–output calculation (`KV.U1f`, `Q.3b`) gives
$$\min_{\operatorname{rank}(O')\le r_v}\mathbb E\|(O-O')h\|_2^2=\sum_{j>r_v}\sigma_j(O\Sigma_h^{1/2})^2.$$
For example, if $O=\operatorname{diag}(3,1)$ and $\Sigma_h=\operatorname{diag}(1,16)$, the weighted gains are 3 and 4. Keeping only the second coordinate costs 9 in mean squared error. Keeping the first costs 16.

<details>
<summary><strong>Why the weighted singular values set the cost</strong></summary>

Expand the expectation as $\|(O-O')\Sigma_h^{1/2}\|_F^2$. The best unrestricted rank-$r_v$ approximation to $O\Sigma_h^{1/2}$ keeps its leading singular directions. Let $P$ project onto the leading left singular vectors. Then $O'=PO$ has rank at most $r_v$ and produces exactly that approximation, even if $\Sigma_h$ is singular. If several heads read the same stored values, their reductions must share an encoder or pay for separate copies.

</details>

Quantizing the keys can also change the weights. On a fixed set of slots let $e_i=q^\top\Delta k_i+\Delta\log a_i$. By inserting the intermediate answer $\sum_i\widehat p_i v_i$ and using Chapter 19's TV bound, we get
$$\|F-\widehat F\|_2\le D_V\tanh\!\left(\frac{\max_i e_i-\min_i e_i}{4}\right)+\sum_i\widehat p_i\|\Delta v_i\|_2.$$
A common score error vanishes here. A common value error shifts the entire answer. If quantization also changes which slots we keep, we must measure that change too (`Q.6`). Compare key and value precision at the same total bytes.

#### Can a running sum replace a cache?

With scalar keys, approximate $e^{q k}$ by its degree-$m$ Taylor polynomial. At each new token add $a_i k_i^j$ to $s_j$ and $a_i v_i k_i^j$ to $t_j$ for $j=0,\ldots,m$. The approximate answer is
$$\widetilde F(q)=\frac{\sum_{j=0}^m q^j t_j/j!}{\sum_{j=0}^m q^j s_j/j!}.$$
At degree zero this is the mass-weighted average. At degree one we also keep how keys and values vary together. The state size, measured in real numbers, stays fixed as the sequence grows. Precision, the range of logits and the degree matter.

Try one slot with $qk=-1$. At degree one the polynomial $1+qk$ vanishes and the answer is undefined. We need a positive denominator. The following choice of degree keeps every approximate weight positive.

<details>
<summary><strong>A sufficient degree for bounded logits (KV.U1g and KV.U1g++)</strong></summary>

Suppose $|q k_i|\le L$ for all slots and all permitted queries. Taylor's theorem bounds the absolute error by $e^L L^{m+1}/(m+1)!$. Divide by the smallest possible exponential $e^{-L}$ to get the relative bound $\eta=e^{2L}L^{m+1}/(m+1)!$.

If $\eta<1$, every approximate weight before normalization is positive. Its ratio to the original lies between $1-\eta$ and $1+\eta$. Apply the chord bound in Chapter 19 to get
$$\|F-\widetilde F\|_2\le D_V\frac{\eta}{1+\sqrt{1-\eta^2}}.$$
With $L=0.7$ and $m=6$, $\eta$ is about $0.0000663$. For scalar values the state holds 14 numbers. In $d$ key dimensions the analogous construction uses all monomials of total degree at most $m$, or $\binom{d+m}{m}$ terms per sum. That count can exceed the number of original slots.

</details>

#### What did a recurrent layer carry?

A trained hybrid model poses a different question. In the reported Qwen3.8-27B experiment, each group of four layers had three GatedDeltaNet layers with recurrent state and one layer with full attention. At a cut in the sequence the researchers varied which states could carry a change from the prefix to the suffix. Chapter 14 describes the precision control for this measurement.

The [experiment record](#measurements) (`KV-HYBRID-CUT-008`, `EXT-13/14B`, `S.5`) reports 24 WikiText-103 blocks, a cut at 24 and a measured core in FP32. On suffix positions 64 through 127 in a single pass, the recurrent matrices received 83.9% of the measured attribution in block `M_9` and 78.3% in `M_8`. The full-attention cache received 16.1% and 21.5%, respectively.

With the full-attention cache frozen at pass 2 in `M_9`, the shares were 99.99% for the recurrent matrices, 0.00% for the KV path and 0.01% for the third component, labeled `C`. Over three passes, freezing the cache added 0.00247 nats to the loss, about 0.25% in perplexity. The [earlier account of the frozen run](https://github.com/LocalSymmetry/hidden-information-book/blob/d81928ffd05d4227e63eddef6238c370702af100/book/PART_6_KV_CACHE_REDUCTION.md#L131-L133) also reports a `Gate 3` maximum of 0.0027 and an interaction of $1.9\times10^{-5}$. The ledger gives only a summary of the run.

Those percentages describe the effect of one intervention on these blocks. A reader who has to retrieve an arbitrary list of independent values imposes a different memory requirement. How many bits would **any** recurrent state need for that job?

<a id="section-sources-and-contributions-for-chapter-20"></a>

#### Sources and contributions for Chapter 20

**What we contribute.** Gnomon uses retained masses and values as the center for two calibration fits, then tests a coupled per-query-head bias estimate with deletion-based selection and frozen values. The book connects these specific choices to a projection identity and records where a simple selector is competitive.

##### Earlier and related work

- [Chen et al. (2026), The Pitfalls of KV Cache Compression](https://aclanthology.org/2026.acl-long.1926/). On multi-instruction IFEval prompts they compare five compression methods and find that some instructions fail much earlier than others. This makes a case for checking which requests failed alongside the average score.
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
- [LocalSymmetry / Gnomon (2026), Coupled fit and slot selection](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/code/gqq_engine.py#L1238-L1355). The implementation gives the deletion score, denominator floor, joint system and clipping rule. The [combined run](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/code/run_exp_b2_del_vfreeze.py) specifies which reference queries were available and how the continuations were scored.
- [LocalSymmetry / Gnomon (2026), Qwen baseline](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/results/results_qwen3_4b_wikitext_test.json) and [Experiment B controls](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/results/results_exp_b_eb_gqa_qwen3_4b.json). The stored document losses allow paired comparisons with the [combined results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/results/results_exp_b2_del_vfreeze_qwen3_4b.json). The earlier controls separate the choice of slots from the decision to refit values.
- [LocalSymmetry / Gnomon (2026), Evidence ledger](#measurements). Entry `KV-HYBRID-CUT-008` gives summary measurements for the hybrid intervention. The book does not include a replay of this model run.

---

<a id="chapter-21"></a>

## Chapter 21 · The Limit: What No Compression Method Can Remove
### *Memory in bytes, error in answers and lower bounds for retrieval*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]` · `[OPEN]`

[Sources and contributions](#sources-and-contributions-for-chapter-21)

#### What would an 85-fold reduction buy?

Start with the 4 GiB cache in Chapter 19. Suppose a new design uses full attention in 16 of its 32 layers. Each of those layers has 8 KV heads. Keep 2,048 slots per head, store 128 key coordinates at 8 bits each and store 64 value coordinates at 4 bits each. Before reading further, estimate the size of the new cache.

| What is resident | Calculation | MiB |
|---|---|---:|
| Keys | $16\cdot8\cdot2048\cdot128$ bytes | 32 |
| Values | $16\cdot8\cdot2048\cdot64/2$ bytes | 8 |
| Biases, indices, scales, recurrent state and other costs | Assumed for this example | 8 |
| Total | $32+8+8$ | 48 |

The ratio is $4096/48\approx85.33$. Counting just the keys and values gives $4096/40=102.4$. Both calculations describe a hypothetical layout. Neither tells us whether the new model answers the same questions.

For a general **packed memory** calculation let $D$ count layers, $H_{\rm KV}$ count KV heads per layer, and $L$ count tokens. Use bytes per coordinate for every $b$, including $1/2$ for a packed four-bit coordinate. Sum over the retained layer–head pairs $h$, each with $m_h$ slots.
$$B_{\rm base}=D H_{\rm KV}L(d_k b_k^{(0)}+d_v b_v^{(0)}),$$
$$B_{\rm rows}=\sum_h m_h(d'_{k,h}b'_{k,h}+r_{v,h}b'_{v,h}),$$
$$B_{\rm packed}=B_{\rm rows}+B_{\rm masses}+B_{\rm metadata}+B_{\rm recurrent}+B_{\rm aux}.$$
The compression factor is $\mathcal R=B_{\rm base}/B_{\rm packed}$.

Count each allocation once. Round up to whole bytes at packing boundaries. Include padding and any resident auxiliary tables. If a method needs temporary workspace, report peak memory separately from the state retained between tokens.

#### Which errors can we add?

There are four places to economize. We can summarize a group by its moments, keep a subset of slots, store fewer coordinates or bits per slot, or replace some attention layers by recurrent state. A design can use several of these together. To find where the answer changes, run the intermediate versions in order.

| From one version to the next | Change to measure |
|---|---|
| $F_0\to F_1$ · delete slots | Missing probability mass $\tau$ and value diameter $D_V$ |
| $F_1\to F_2$ · summarize groups | Changes in group probabilities and group answers |
| $F_2\to F_3$ · fit on calibration queries | Change $E_{\rm fit}$ on the query under test |
| $F_3\to F_4$ · reduce channel width | Change $E_{\rm channel}$ after mapping to the output space |
| $F_4\to F_5$ · round values and keys | Change $E_{\rm quant}$ at the chosen precision |
| $F_5\to F_6$ · replace state | Change $E_{\rm arch}$ after the architectural change |

For the second row, let $\Delta_g$ be the change of log mass in group $g$, $e_g$ an upper bound on its conditional answer error and $\widehat\pi_g$ its new probability. First change only the probabilities assigned to the old group answers. Chapter 19 bounds the resulting error by $D_V\tanh((\max_g\Delta_g-\min_g\Delta_g)/4)$. Now replace the answers using the new probabilities. This adds at most $\sum_g\widehat\pi_g e_g$.

Write $R_\Delta=\max_g\Delta_g-\min_g\Delta_g$. The first two rows together cost at most
$$E_{\rm groups}=D_V\tau+D_V\tanh(R_\Delta/4)+\sum_g\widehat\pi_g e_g.$$

Apply the triangle inequality to include the four remaining changes (`KV.U1`),
$$\|F_0(q)-F_6(q)\|_2\le E_{\rm groups}+E_{\rm fit}+E_{\rm channel}+E_{\rm quant}+E_{\rm arch}.$$
Every term must bound a change at the **same input in the same output norm**. For a head, use a fixed query. For a whole model, compare the six changes at its output on the same prompt, or bound how downstream layers amplify each local change. Adding head errors to a change in perplexity would mix units. The Lean result `four_axis_error_composition` checks the four-step triangle inequality. The same argument gives six steps. The individual estimates require their own hypotheses.

For instance, deleting a slot in our two-slot example changed $5$ to $6$. If the closest value in the chosen codebook is $5.75$, the second change costs $0.25$. The sum of the bounds is $1.25$, while the actual error is $0.75$. No independence assumption is needed, and cancellation can make the bound loose.

#### How many different answers must memory distinguish?

Fix a set of possible caches and a set $Q$ of future queries. Each cache specifies a function $F:Q\to\mathbb R^{d_v}$. Denote the family of functions by $\mathcal F_Q$. Measure the distance between two of them by their largest possible disagreement,
$$d_Q(F,G)=\sup_{q\in Q}\|F(q)-G(q)\|_2.$$

A **cover** supplies a list of possible reconstructions. Every function must lie within $\epsilon$ of an entry. The smallest possible list length is the **covering number**. A **packing** supplies a list of functions so far apart that no reconstruction can serve two of them. A cover gives a way to store answers. A packing rules out small memories.

<a id="theorem-21-1"></a>

> **Theorem 21.1 (Limits on cache compression, `KV.U2` and `KV.U2-R`).** The following limits concern different resources.
>
> **Bits for a response family (`KV.U2a`).** For deterministic fixed-length codes with arbitrary reconstruction functions, the minimum number of bits for uniform error at most $\epsilon$ is
> $$\left\lceil\log_2 N_{\rm ext}(\epsilon,\mathcal F_Q)\right\rceil.$$
> Here $N_{\rm ext}$ is the smallest cover size with centers allowed outside $\mathcal F_Q$. If there is no finite cover, no finite bit count suffices.
>
> **Independent symbols (`KV.U2b`).** Let $K$ unit-mass keys be $k_i=e_i$ with queries $q_i=s e_i$, $s>0$. At every key allow any of $A\ge2$ values with minimum separation $\Delta$ and diameter $D_V$. Put $\tau=(K-1)/(e^s+K-1)$. If $2\epsilon<\Delta-2D_V\tau$, a deterministic fixed-length code must retain at least $\lceil K\log_2 A\rceil$ bits for uniform error at most $\epsilon$. Count all input-dependent state.
>
> **Shared value rows (`KV.U2c`, `KV.U2-R`).** Stack the answers at the test queries into the rows of $Y$. If $\widehat Y=\widehat A\widehat V$ uses the same $b$ value rows for every query, then
> $$\|Y-\widehat Y\|_F^2\ge\sum_{j>b}\sigma_j(Y)^2.$$
> For the keys and queries above with orthonormal value rows, put $\lambda=(e^s-1)/(e^s+K-1)$. For $1\le b\le K$ the root mean squared Euclidean error per query is at least
> $$\lambda\sqrt{\frac{K-b}{K}}.$$
>
> **Queries missing from calibration (`KV.U2d`).** Suppose $XU=0$ and both $\Theta+U$ and $\Theta-U$ are admissible. Any estimator using only their common calibration data has worst-case error at least $\|x^\top U\|_2$ on a new row $x^\top$.

**Proof.** Each codeword specifies a reconstruction function, so $B$ bits permit at most $2^B$ centers. Conversely, send the index of a covering center. This counts the message alone. It allows a fixed decoder of arbitrary complexity.

For the independent symbols, query $q_i$ puts mass $1-\tau$ on key $i$. Its answer is within $D_V\tau$ of the value at that key. Any two distinct assignments differ at some key. On its query their answers differ by at least $\Delta-2D_V\tau>2\epsilon$. Thus all $A^K$ assignments need distinct messages. This argument applies to recurrent memory as well as to attention.

For the row count, $\widehat Y$ has rank at most $b$. The Eckart–Young theorem gives the singular-value tail. To evaluate it for the orthogonal needles, write $J=\mathbf1\mathbf1^\top/K$, the matrix that replaces every coordinate by the mean. The attention matrix is
$$P=\operatorname{softmax}(sI_K)=J+\lambda(I_K-J),$$
where softmax acts row by row. The mean direction has eigenvalue 1. Each of the $K-1$ directions perpendicular to it has eigenvalue $\lambda$. With $VV^\top=I_K$ we have $YY^\top=PVV^\top P^\top=PP^\top$, so $Y$ has the same singular values as $P$. The tail contains $K-b$ copies of $\lambda$. Divide its squared norm by $K$ and take the square root.

Finally the same calibration data must produce the same prediction under either choice of $\Theta\pm U$. The two true answers differ by $2x^\top U$. By the triangle inequality at least one error is at least half that distance. This last step is `calibration_nullspace_minimax`. $\square$

The rank statement concerns a single fixed bank of values. A decoder that generates new value vectors from each query need not obey this row bound.

For the [recurrent path in Chapter 18](#section-does-opening-a-path-improve-the-answer) we can ask how many independent changes can cross the cut. Hold the suffix fixed. Suppose *all* dependence on a continuous prefix input $x$ passes through a state $h(x)\in\mathbb R^r$ and the suffix response is $G(h(x))$. At points of differentiability the chain rule gives
$$D_x(G\circ h)=DG(h(x))\,Dh(x).$$
The product has rank at most $r$ (`U.L2-A`). A separate cache carrying information around that state would invalidate the factorization. Counting real coordinates alone does not specify their precision in bits.

#### How much does the score gap matter?

Take $K=32$ and keep eight shared values. Predict which will happen first as the score gap $s$ shrinks. Will the rank fall, or will the error bound drop below 0.1?

<a id="figure-needles"></a>

**[Figure 21.1 · What does a smaller value bank rule out?](../docs/ch21.html#fig-needles)**

![What does a smaller value bank rule out?](figures/needles.png)

With 32 orthogonal keys and orthonormal values, eight shared value rows leave 24 singular values in the tail. At s = 10 the lower bound on RMS error per query is about 0.8648. As s decreases toward zero, the tail shrinks continuously, although the response still has rank 32 at every positive s. At zero all queries agree.

At $s=1.7$ the bound is about $0.1062$. At $s=1.6$ it is $0.0952$. The rank stays at 32. To locate the crossing, set $\lambda=0.1/\sqrt{24/32}$ and solve for the gap,
$$s=\log\!\left(\frac{1+31\lambda}{1-\lambda}\right)\approx1.6443.$$
With these orthonormal values, exact recovery requires all $K$ rows for every positive gap. At zero all queries give the mean and one row suffices. A small lower bound leaves one question open. Can we actually reach it?

<details>
<summary><strong>Can a softmax head attain the bound on these queries?</strong></summary>

Yes, with unrestricted virtual slots on this finite set of $K$ queries. Partition the $K$ original rows into $b$ nonempty groups. Store each group's mean value. At query $q_i=s e_i$, the unnormalized weight of a group of size $m$ is $m$ unless it contains $i$, when it is $m+e^s-1$.

For $s>0$, give the virtual slot mass $m$. Set its key coordinate at each index inside the group to
$$\frac{1}{s}\log\!\left(1+\frac{e^s-1}{m}\right)$$
and every other coordinate to zero. This gives exactly the group weights above. For $K=4$, $b=2$ and $e^s=9$, pair the first two rows and the last two. The first query gives the pairs unnormalized weights 10 and 2.

Let $\Pi$ replace each row of $V$ by the mean of its group. Our answer matrix is $P\Pi V$. Group averaging preserves the overall mean, so $J(I-\Pi)=0$ and
$$Y-\widehat Y=P(I-\Pi)V=\lambda(I-\Pi)V.$$
The matrix $I-\Pi$ is an orthogonal projector of rank $K-b$. Since $VV^\top=I$, the squared Frobenius error is $\lambda^2(K-b)$. This attains the bound. At $s=0$ just store the mean. The construction uses $K$-dimensional keys and exact arithmetic. It makes no promise about packed bytes or queries outside the test set.

</details>

Try the construction on four orthonormal values. A query assigns its own value nine times the weight of any other. If the goal is to limit the largest error on a single query, would you put one value in the first group or two?

<a id="figure-grouped_queries"></a>

**[Figure 21.2 · Who pays for replacing four values by two means?](../docs/ch21.html#fig-grouped_queries)**

![Use four orthonormal values. Each query puts weight 9/12 on its own value and 1/12 on each other. Averaging within the pairs produces rows (5, 5, 1, 1)/12 and (1, 1, 5, 5)/12, each repeated twice.](figures/grouped_queries.png)

Grouping one value alone makes one query exact and the other three less accurate. The root mean squared error stays at √2/3 for every partition into two nonempty groups.

With pairs, the first row changes from $(9,1,1,1)/12$ to $(5,5,1,1)/12$. The error vector has coordinates $1/3,-1/3,0,0$ in the original value basis, so its length is $\sqrt{2}/3$. Every row has that error.

With a singleton and a triple, the singleton is exact. Each query in the triple gets equal weights $11/36$ on those three values. Its error is $\sqrt{(4/9)^2+2(2/9)^2}=\sqrt{8/27}$. The mean **squared** error is still $(0+3\cdot8/27)/4=2/9$. The two pairs do better on the worst query.

#### Lab I · Four slots for a smooth group, eight for retrieval

The first calculation replaces 120 slots by the four vertices of a tetrahedron. Each column of $S$ below has mean zero, and $S^\top S/4=I$. A Cholesky factor $B$ gives $BB^\top=H$ for this positive definite key covariance. Solving $AB^\top=C$ completes the construction in Chapter 19.

Predict what halving the query step will do to the output error and the log-mass error. Then compare the second calculation, where eight shared rows must answer 32 different retrieval queries.

<a id="lab-i"></a>

```python
import numpy as np
from scipy.special import softmax, logsumexp

rng = np.random.default_rng(631)
K, V = rng.normal(size=(120, 3)), rng.normal(size=(120, 4))
q0 = 0.25 * rng.normal(size=3)
p0 = softmax(K @ q0)
mk, mv = p0 @ K, p0 @ V
C = ((V - mv).T * p0) @ (K - mk)
H = ((K - mk).T * p0) @ (K - mk)

# Four slots with the same anchor mass, means, slope and key covariance.
S = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
B = np.linalg.cholesky(H)
A = np.linalg.solve(B, C.T).T
Kh, Vh = mk + S @ B.T, mv + S @ A.T
loga = logsumexp(K @ q0) - np.log(4) - Kh @ q0
ph = softmax(Kh @ q0 + loga)
assert np.allclose(ph @ Kh, mk) and np.allclose(ph @ Vh, mv)
assert np.allclose(((Vh - mv).T * ph) @ (Kh - mk), C)
assert np.allclose(((Kh - mk).T * ph) @ (Kh - mk), H)
assert np.isclose(logsumexp(Kh @ q0 + loga), logsumexp(K @ q0))

dq = 0.05 * rng.normal(size=3)
for fraction in [1, 0.5, 0.25]:
    delta = fraction * dq
    z, zh = K @ (q0 + delta), Kh @ (q0 + delta) + loga
    error = np.linalg.norm(softmax(z) @ V - softmax(zh) @ Vh)
    mass_error = abs(logsumexp(z) - logsumexp(zh))
    bound = (np.ptp(K @ delta)**3 + np.ptp(Kh @ delta)**3) / (36 * np.sqrt(3))
    assert error < 0.005 and mass_error <= bound + 1e-12
    print(f"{fraction:4.2f}  {error:.6f}  {mass_error:.8f}")

# Four original rows per group, with the identity as the original value matrix.
n, b, s = 32, 8, 10.0
P = softmax(s * np.eye(n), axis=1)
groups = np.repeat(np.eye(b), n // b, axis=0)
sizes = groups.sum(axis=0)
Vhat = groups.T / sizes[:, None]
Khat = np.log1p(np.expm1(s) / sizes)[:, None] * groups.T / s
Phat = softmax(s * Khat.T + np.log(sizes), axis=1)
rms = np.linalg.norm(P - Phat @ Vhat, "fro") / np.sqrt(n)
lam = np.expm1(s) / (np.exp(s) + n - 1)
floor = lam * np.sqrt((n - b) / n)
assert abs(rms - floor) < 1e-12
print(f"RMS error {rms:.4f}, lower bound {floor:.4f}")
```

| Fraction of step | Output error | Absolute log-mass error |
|---:|---:|---:|
| 1 | 0.001762 | 0.00005949 |
| 1/2 | 0.000442 | 0.00000732 |
| 1/4 | 0.000111 | 0.00000091 |

The output error drops by about four each time. The log-mass error drops by about eight. These are the quadratic and cubic orders we expected for this example. A bound alone would also allow faster decay. The second calculation gives RMS error 0.8648, equal to the lower bound to the displayed precision.

#### How many slots will a passage need?

One possible design keeps $K_{\rm needle}$ selected tokens and divides the remaining tokens into $G$ groups. Matching the first-order response of each group separately uses
$$K_{\rm needle}+G+\sum_{g=1}^G\operatorname{rank}(C_g)$$
slots in all. The count can rise if we also preserve key covariance. A low rank at one anchor says little about distant queries.

**[OPEN]** For which models, texts and error tolerances can we find such a partition with far fewer slots than tokens? Test the natural-context hypothesis by choosing the partition on the prefix alone. Hold out the questions. At the same packed memory, compare ordinary passages with passages containing many independent names and codes to retrieve. Record average loss, mean loss on the worst 5% of cases, retrieval accuracy and changes of answer at small decision margins. A model can predict most words well and still lose the one code the reader asks for.

#### How much is the order worth?

Return to [the two memories in Chapter 20](#figure-cache_swap). The keys $-1,+1$ and the two possible values $2,6$ are public. Only the assignment of values to keys is unknown. We may store a message before the query arrives. Set $a=\tfrac12\log 3$ and allow every query between $-a$ and $a$.

| Memory | $-a$ | $0$ | $+a$ |
|---|---:|---:|---:|
| A · $(2,6)$ | 3 | 4 | 5 |
| B · $(6,2)$ | 5 | 4 | 3 |
| One slot holding 4 | 4 | 4 | 4 |

How many bits do we need if an error of 1 is acceptable? What if the allowed error falls to 0.99?

At tolerance 1 we need **zero bits**. Always return 4. The two responses are $4\pm2\tanh q$, so neither strays more than 1 from that answer on the whole interval.

At tolerance 0.99 we need **one bit**. At $+a$ the answers 3 and 5 are too far apart for one prediction. The bit tells the decoder which sign to use in $4\pm2\tanh q$. That recovers the answer exactly.

What if the decoder must be a single attention slot? Even when told the order, it can only return a constant. For A alone the two endpoint answers are 3 and 5, so the best constant still misses by 1. Knowing the order and having a way to use it are separate requirements.

Now change the task. At $q=+a$, is the answer **above 4**? The zero-bit summary that met our first numerical tolerance cannot answer yes for A and no for B.

Take just the two histories that opened [Chapter 1](#chapter-1). Both contain a \$1,000 purchase and a \$10 purchase. For this pair, knowing which merchant got the larger payment decides whether high-risk spending reached \$500. Here the missing fact is which key holds the larger value. At $q=0$ we can forget it. At $q=+a$ it changes the decision.

Before replacing a record by a summary, write down a question someone might ask tomorrow and find two records that the summary would merge. What would you have to keep to answer that question?

<a id="section-sources-and-contributions-for-chapter-21"></a>

#### Sources and contributions for Chapter 21

**What we contribute.** The chapter puts the response-covering, bit-counting and rank tests side by side, with an explicit softmax spectrum for orthonormal values. It pairs these tests with a reproducible 120-to-4 example and a byte ledger for hypothetical hybrid caches. The grouping calculation gives a softmax construction attaining the row bound on the specified finite queries.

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

<a id="practice-vi"></a>

## Part VI Practice Problems & Worked Solutions
### *Query changes, calibration, retrieval and packed memory*

The four problems use the methods of [Chapter 19](#section-sources-and-contributions-for-chapter-19), [Chapter 20](#section-sources-and-contributions-for-chapter-20) and [Chapter 21](#section-sources-and-contributions-for-chapter-21). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-6-1"></a>

#### Problem 6.1 (★ Computation) · A large span and a small one

A query moves by $\delta$. In head A, a group of 512 tokens has logit span $R_g=0.8$ for this move and cross-covariance rank 5 at the anchor. In head B the span is 24.

**(a)** For each head, bound the total variation between the group's original attention weights and its weights after the move. Use $\tanh(R_g/4)$.

**(b)** Now replace each group with virtual slots. Suppose the anchor mass, key mean and key covariance match, and the replacement span equals the original span. Bound the absolute log-mass error in each head.

**(c)** How few unrestricted slots can preserve the first-order response of the group in A, including its mass and key mean? Would this number suffice for part (b) if the key covariance had rank seven? Does the bound for B establish that a few leading tokens carry most of its attention?

<details>
<summary><strong>Worked solution to Problem 6.1</strong></summary>

**(a)** Head A gives $\tanh(0.2)\approx0.1974$. Head B gives $\tanh(6)\approx0.999988$, close to the largest possible total variation of 1.

**(b)** Equal spans reduce the bound to $R_g^3/(18\sqrt3)$. For A this is $0.8^3/(18\sqrt3)\approx0.01642$. For B it is $24^3/(18\sqrt3)\approx443.41$. The second bound is $30^3=27{,}000$ times the first. This compares upper bounds, so it does not give the ratio of the errors.

**(c)** Matching the first-order response requires $1+5=6$ slots, a reduction in slot count by a factor of $512/6\approx85.3$. A rank-seven key covariance requires at least eight slots since centering six keys leaves rank at most five. Matching the covariance also does not ensure equal spans.

In B the bound is inconclusive. Starting from a tie, both $(24,0,\ldots,0)$ and $(24,24,\ldots,24,0)$ have span 24. The first concentrates attention on one token for a group of 512. The second leaves 511 tokens tied. Measure the mass outside the proposed retained set.

</details>


<a id="problem-6-2"></a>

#### Problem 6.2 (★★ Proof) · A slot that the calibration never reads

**(a)** Take two retained values $V_{\rm sel}=(2,5)^\top$. The only calibration row is $X=(1,0)$ with target $Y=(2.4)$ and ridge penalty $\lambda=0.1$. We use idealized masked weights so zeros are possible.

For general $X$, prove that an unconstrained ridge fit centered at zero has no component in $\ker X$, and that a fit centered at $V_{\rm sel}$ keeps the prior component in $\ker X$. Compute both fits for the given data. What does each predict on the new row $(0,1)$? Does the prior-centered fit keep the prior answer on $(1/2,1/2)$?

**(b)** Two slots have masses 2 and 3, values 10 and 20, and the same projected key $k$. Find one replacement that works for every query in the subspace, even alongside other slots. Verify the grouped sum in Theorem 19.1.

<details>
<summary><strong>Worked solution to Problem 6.2</strong></summary>

**(a)** Every column of $X^\top$ is orthogonal to $\ker X$. Thus $P_{\ker X}X^\top=0$. The dual update from any prior $V_0$ has the form
$$\widehat V=V_0+X^\top(XX^\top+\lambda I)^{-1}(Y-XV_0).$$
Applying the projector leaves $P_{\ker X}V_0$. Substitute $V_0=0$ and $V_0=V_{\rm sel}$ in turn.

Here $XX^\top+\lambda I=(1.1)$. The fits are
$$\widehat V_{\rm zero}=(2.4/1.1,0)^\top\approx(2.1818,0)^\top,$$
$$\widehat V_{\rm prior}=(2+0.4/1.1,5)^\top\approx(2.3636,5)^\top.$$
The new row $(0,1)$ gives 0 and 5. On the mixed row the prior-centered fit gives about 3.6818, up from the original 3.5. That row uses the calibrated direction too.

**(b)** Keep the projected key $k$, the mass $2+3=5$ and the mean value $(2\cdot10+3\cdot20)/5=16$. For the common projected sum $2k$ the coefficient is
$$2\cdot5(10-16)+3\cdot5(20-16)=-60+60=0.$$
For the stronger claim about other slots, the original pair and its replacement both contribute $80e^{q^\top k}$ to the numerator and $5e^{q^\top k}$ to the denominator. Adding any other visible slots to both caches preserves those equalities.

</details>


<a id="problem-6-3"></a>

#### Problem 6.3 (★★★ Counterexamples) · Which claim does a retrieval test rule out?

Use 64 unit-mass keys $k_i=e_i$ and queries $q_i=12e_i$.

**(a)** Take $V=I_{64}$. A proposed cache uses a fixed bank of 16 value vectors. Its designer predicts RMS Euclidean error per query below 0.10. Use Theorem 21.1 to check the prediction. Could a different choice of attention weights make it true with the same bank size?

**(b)** Now each value independently ranges over 1,024 symbols. The stored bits and query alone must suffice to identify the requested symbol without error on every assignment. How many bits must be stored, even if the decoder can be nonlinear?

**(c)** A proposed merging rule compares raw keys on just one query head. Explain how rotary position embeddings (RoPE), grouped-query attention (GQA) and query–key normalization (QK-Norm) affect the test in Theorem 19.1.

<details>
<summary><strong>Worked solution to Problem 6.3</strong></summary>

**(a)** The tail has $64-16=48$ singular values, each equal to
$$\lambda=\frac{e^{12}-1}{e^{12}+63}\approx0.999607.$$
The lower bound is $\lambda\sqrt{48/64}\approx0.8657$. Any product of a weight matrix with 16 fixed value rows has rank at most 16. Even freely chosen weights cannot attain 0.10 here. The grouped construction in Chapter 21 attains 0.8657 to four decimal places with unrestricted virtual slots.

**(b)** Two assignments differing at index $i$ must have distinct messages because the same decoder receives query $q_i$ in both cases. There are $1024^{64}$ assignments, so a fixed-length code needs at least $64\log_2 1024=640$ bits. Storing the 64 ten-bit indices attains the count for a decoder that can read the addressed index directly. Part (a) concerns one matrix of answers. Part (b) concerns a family of possible memories.

**(c)** A raw key comparison can miss all three of the following issues.

- **RoPE.** Different positions apply different rotations. Compare the effective keys after their position-dependent rotations and use the corresponding rotated queries.
- **GQA.** Every reader of a shared bank must get the required answers. A difference orthogonal to one head's queries can be visible to another.
- **QK-Norm.** Exact Euclidean normalization can constrain queries to a sphere of positive radius. The sphere has no open interior in the ambient space. The necessity argument for sums of exponentials needs a separate justification. For two individual unit-mass exponentials, equality on the whole sphere still forces equal keys because the sphere spans the space.

</details>


<a id="problem-6-4"></a>

#### Problem 6.4 (★★★★ Design) · The missing 21 MiB

Budget memory for a 65,536-token session on a model with 48 attention layers. Each has 8 KV heads and 32 query heads. Each key and each value has 128 coordinates.

**(a)** How much KV memory does the original model need in MiB and GiB at two bytes per coordinate?

**(b)** Consider a hypothetical hybrid with 36 recurrent layers and 12 full-attention layers. Keep 8,192 slots per KV head in each attention layer. Each slot stores a 128-coordinate key at eight bits per coordinate and a 64-coordinate value at four bits per coordinate. Compute the key and value payload in MiB. What compression factor would we quote if we counted only that payload?

**(c)** Add one 16-bit bias per query head sharing each slot, a 16-bit key scale and a 16-bit value scale per slot, and 12 MiB of recurrent state across all 36 recurrent layers. Assume no other allocations, indices, padding or workspace. What fraction of an original slot do the biases cost? What fraction of the new payload per slot? Compute the total, the compression factor and the share of packed memory used by the extra components.

**(d)** A colleague proposes setting $K=65{,}536$ in the orthogonal-needle example to prove that this plan must fail in every head. Which hypothesis would you check first?

<details>
<summary><strong>Worked solution to Problem 6.4</strong></summary>

**(a)** Each original slot uses $(128+128)\cdot2=512$ bytes. There are $48\cdot8\cdot65{,}536=25{,}165{,}824$ slots. In binary units this is
$$25{,}165{,}824\cdot512/2^{20}=12{,}288\text{ MiB}=12\text{ GiB}.$$

**(b)** The new attention layers hold $12\cdot8\cdot8192=786{,}432$ slots. Each uses 128 bytes for its key and $64/2=32$ bytes for its value. The payload is $786{,}432\cdot160/2^{20}=120$ MiB. Counting this alone gives a factor of $12{,}288/120=102.4$.

**(c)** Each KV head serves four query heads. The four biases cost 8 bytes per slot, or $8/512=1.5625\%$ of the old slot and $8/160=5\%$ of the new payload.

| Extra component | Calculation | MiB |
|---|---|---:|
| Biases | $786{,}432\cdot8/2^{20}$ | 6 |
| Key and value scales | $786{,}432\cdot4/2^{20}$ | 3 |
| Recurrent state | Given across all 36 layers | 12 |

The total is $120+6+3+12=141$ MiB. The compression factor is $12{,}288/141\approx87.15$. The additional 21 MiB account for $21/141\approx14.89\%$ of packed memory.

**(d)** The original head has only 128 key dimensions and 128 value dimensions. It cannot contain 65,536 mutually orthogonal nonzero keys or 65,536 orthonormal value rows. The special spectrum from Problem 6.3 does not apply. We can still stack the actual responses, inspect their singular values and test the packed system on the intended questions.

</details>


---

<a id="appendix"></a>

# Appendix · Calculations, notation and evidence

<a id="section-appendix-a-four-calculations-used-throughout-the-book"></a>

## Appendix A · Four calculations used throughout the book

### Which answers survive a sum?

Suppose a device reports $y=x_1+x_2$. Adding $h$ to the first input and subtracting $h$ from the second leaves the reading unchanged. It changes the target $u x_1+v x_2$ by $(u-v)h$. The reading determines this target for every pair of real inputs exactly when $u=v$.

In matrix form the invisible changes satisfy $Ah=0$. The condition for a linear target $Bx$ is $\ker A\subseteq\ker B$. When the readings are consistent, the pseudoinverse $A^\dagger$ gives the solution of least norm. Applying $B$ gives the same answer for every solution. [Chapter 6](#theorem-6-1) asks how far this answer can move when the reading changes.

### How much does a small step change?

For a twice continuously differentiable function, integrate its derivative over a step of length $h>0$ to get
$$f(x+h)-f(x)-hf'(x)=\int_0^h (h-t)f''(x+t)\,dt.$$
If the absolute second derivative is at most $M$ on the interval, the error of the tangent line is at most $Mh^2/2$. The factor $h^2/2$ is the area of a right triangle. Try $f(x)=x^2$ to see equality. [Chapter 11](#figure-hinge_sweep) uses a triangle again to weigh the curvature of an activation.

### What does an average miss?

Take a fair sign $X$ with values $-1,1$. Its mean is zero and its second moment is one. The constant zero has the same mean and second moment zero. The identity $\operatorname{Var}(X)=\mathbb E[X^2]-(\mathbb E X)^2$ tells them apart.

Another way to compare two distributions is to find the event on which their probabilities differ most. For probability vectors $p,q$, collect all the indices with $p_i>q_i$. Their excess equals the shortfall on the remaining indices, so the greatest discrepancy is $\tfrac12\sum_i|p_i-q_i|$. For $(0.6,0.4)$ and $(0.5,0.5)$ this total variation distance is $0.1$.

### What should count as one observation?

Two models answer the same 100 questions. The first alone is right on 12 and the second alone on 8. Their accuracy gap is four percentage points. The paired sign test concerns the 20 disagreements. Under independent fair signs, its two-sided probability of a split at least this uneven is
$$2\sum_{j=0}^{8}\binom{20}{j}2^{-20}\approx 0.503.$$
If several questions depend on the same article, the signs can be correlated. Keep the article together when resampling. The number of articles matters alongside the number of questions.

### Notation by context

| Symbol | Meaning |
|---|---|
| $M(x)$, $B x$ | A measurement and a linear target. In the activation chapters $M_j$ denotes a moment of order $j$. |
| $H_{\rm Sh}(X\mid Y)$ | Conditional Shannon entropy in bits, using base-two logarithms in Chapter 4. |
| $P_{\rm check}$ | The parity-check matrix in Chapter 5. The Python lab transposes it to work with row vectors. |
| $\delta$, $\epsilon$ | Noise radius and sensor gap in Chapter 6. Its minimax calculation uses Euclidean vector norms. |
| $P_v$, $D_v$ | Sum and difference of signed masses at $v$ and $-v$. Fix one orientation before taking the difference. |
| $\mathcal O_\phi$, $\mathcal O_T$ | A family of activation readings and a stack of observations through step $T$ in Chapter 18, respectively. |
| $H_0$, $H_g$ | Input second-moment matrices for all calibration examples or a group $g$. Centering changes these matrices. |
| $D_{\rm KL}(p\Vert q)$ | $\sum_i p_i\log(p_i/q_i)$ in nats for natural logs. Terms with $p_i=0$ contribute zero. If $q_i=0<p_i$ the divergence is infinite. |
| $I_{\rm KL}$ | For positive reference loss, $100(1-K_{\rm new}/K_{\rm ref})$. A positive value means a lower KL loss. |
| pp, bpw, GiB | Percentage points, bits per weight and $2^{30}$ bytes. One decimal GB is $10^9$ bytes. |

## Appendix B · A guide to the vocabulary

Follow a term for a worked example. The [illustrated glossary](../docs/glossary.html) collects all the entries and one self-check per chapter.

| Ch. | Term | How to use it |
|---:|---|---|
| 1 | [Fiber](../docs/guide01.html#fiber) | List all the inputs that yield one particular reading. |
| 1 | [Quotient](../docs/guide01.html#quotient) | Treat all members of a fiber as a single point. |
| 2 | [Transportation cycle](../docs/guide02.html#transportation-cycle) | Add and subtract alternately around an even cycle to preserve all margins. Check that counts stay nonnegative. |
| 2 | [Double centering](../docs/guide02.html#double-centering) | Subtract the row and column means and add the grand mean back once. |
| 3 | [Positional binding](../docs/guide03.html#positional-binding) | Store which event occurred in which position before pooling the events. |
| 4 | [Walsh basis](../docs/guide04.html#walsh-basis) | Multiply selected signs together. Under the uniform law on a sign cube, products for different subsets are orthogonal. |
| 5 | [Proximity gap](../docs/guide05.html#proximity-gap) | Distinguish agreement with a common structured explanation from a low chance of passing a specified random test. |
| 5 | [Hasse derivative](../docs/guide05.html#hasse-derivative) | Read off the coefficient of $T^j$ in $f(X+T)$. Over the reals it equals $f^{(j)}(X)/j!$. |
| 6 | [Saturated core](../docs/guide06.html#saturated-core) | Find the largest collection maximizing the number of rows minus the dimension its families span. |
| 7 | [Antipodal pair](../docs/guide07.html#antipodal-pair) | Compare a point with its reflection through the origin. Keep track of distance as well as direction. |
| 8 | [DIP](../docs/guide08.html#dip) | At distinct positive scales, no nontrivial finite linear combination of the stretched profiles is a polynomial. |
| 8 | [Euler–Cauchy module](../docs/guide08.html#euler-cauchy-module) | On the positive half-line, a finite-dimensional space of dilations can be described with terms $s^\lambda(\log s)^k$, allowing complex powers. |
| 9 | [Positive homogeneity](../docs/guide09.html#positive-homogeneity) | For $r>0$ a degree-one map satisfies $F(rx)=rF(x)$. Try two points on one ray. |
| 10 | [Normalized gain](../docs/guide10.html#normalized-gain) | Center the target and probe responses. For nonconstant vectors the squared cosine between them is their squared correlation. |
| 11 | [Radon curvature transfer](../docs/guide11.html#radon-curvature-transfer) | For a finite signed contrast with zero mass and first moment, integrate its hinge response against the second derivative of a smooth probe. |
| 11 | [Hermite polynomials](../docs/guide11.html#hermite-polynomials) | Under a standard normal law, divide the probabilists’ polynomial $\operatorname{He}_k$ by $\sqrt{k!}$ for unit norm. |
| 12 | [Eigenmode](../docs/guide12.html#eigenmode) | In fixed-feature gradient flow, a residual in one eigendirection decays exponentially at its eigenvalue. A zero rate leaves it unchanged. |
| 13 | [Riccati equation](../docs/guide13.html#riccati-equation) | The derivative depends quadratically on the unknown. In the commuting example each coefficient follows a scalar logistic equation. |
| 14 | [Intervention](../docs/guide14.html#intervention) | Change a specified part of the computation and score the new answer against a prediction made before the change. |
| 15 | [Gauge symmetry](../docs/guide15.html#gauge-symmetry) | Insert an invertible change of coordinates and its inverse between adjacent linear maps, preserving their product. |
| 15 | [Hankel singular values](../docs/guide15.html#hankel-singular-values) | Take square roots of the eigenvalues of the product of the two Gramians in a factorization. |
| 16 | [Schur complement](../docs/guide16.html#schur-complement) | In a centered covariance matrix, elimination gives the residual variance after best linear prediction. For jointly Gaussian inputs it also gives the conditional variance. |
| 17 | [Woodbury identity](../docs/guide17.html#woodbury-identity) | Invert a low-rank update by solving a smaller system, provided the required inverses exist. |
| 18 | [Prefix code](../docs/guide18.html#prefix-code) | Kraft’s inequality $\sum_j2^{-\ell_j}\le1$ tests whether the proposed binary lengths are possible. Count padding and metadata separately. |
| 18 | [Krylov subspace](../docs/guide18.html#krylov-subspace) | In a fixed linear recurrence, append observations $C A^t$ until the next block adds no row directions. |
| 19 | [Tropical limit](../docs/guide19.html#tropical-limit) | Scale up the scores. Softmax concentrates on the maximizers. A tie can leave more than one slot active. |
| 20 | [Calibration nullspace](../docs/guide20.html#calibration-nullspace) | Look for a change in stored values that leaves all calibration answers unchanged. Try a new query. |
| 21 | [Covering number](../docs/guide21.html#covering-number) | Count the fewest balls of a given radius needed to cover the responses in the stated metric. |

<a id="section-appendix-c-nine-python-labs"></a>

## Appendix C · Nine Python labs

Run `python labs/run_all_book_labs.py` from the repository root with NumPy installed. Each link leads to the code in the chapter. Try changing one input before reading the result.

| Lab | What to change | What to compare |
|---|---|---|
| [A · Ch. 1](#lab-a) | Exchange the two merchants. | The feature bucket `(2, 1010, 1)` contains labels 0 and 1. |
| [B · Ch. 2](#lab-b) | Replace an additive score with a product. | At tolerance $10^{-10}$ the centered rank changes from 0 to 1. |
| [C · Ch. 5](#lab-c) | Double the 18-bit bank using the second set of checks. | The first corrects all 19 patterns of at most one error. The second corrects all 667 patterns of at most two errors. |
| [D · Ch. 6](#lab-d) | Add rows to a Gaussian design with ten columns. | The median squared amplification falls from about 2.19 at zero surplus to 0.42 at two extra rows. The proof decides which moments exist. |
| [E · Ch. 11](#lab-e) | Halve the input scale near zero. | The cubic tanh coefficient drops by about eightfold and the quadratic SwiGLU coefficient by fourfold. |
| [F · Ch. 17](#lab-f) | Change the weight of the first token in calibration. | Its attention share is 0.9849 before rounding, 0.0004 with the unweighted choice and 0.9885 with the reweighted choice. |
| [G · Ch. 18](#lab-g) | Pair two tables while keeping the 17 four-bit indices. | Both index streams take nine bytes. The paired construction reduces the example’s repeated error from 3.2 to zero. |
| [H · Ch. 18](#lab-h) | Increase the drift scale through 0, 0.001, 0.01 and 0.1. | Over the first 20 observations, the minimizing depths are 20, 12, 7 and 4. |
| [I · Ch. 21](#lab-i) | Halve the step in a 120-to-4 fit. Then try 32 orthogonal retrieval queries with eight shared value rows. | The output error falls from 0.001762 to 0.000442 in the first calculation. The second attains an RMS error of 0.8648, the row bound for those queries. |

## Appendix D · How to read a claim

At a chapter opening, each label applies to at least one result in that chapter. Follow the named result to see its assumptions.

| Label | Evidence to look for |
|---|---|
| `PROVED` | A derivation under explicit assumptions. |
| `FORMALIZED` | A named statement checked in a proof assistant. Appendix E gives its scope. |
| `NUMERICALLY CHECKED` | A calculation on specified inputs, with a tolerance when rounding matters. |
| `PREREGISTERED` | A protocol or threshold recorded before scoring. |
| `EMPIRICAL` | An observation on the data, models and settings tested. |
| `COUNTEREXAMPLE` | An allowed case where a proposed general statement fails. |
| `FAILED GATE` | A prespecified acceptance condition was missed. Other measures may have improved. |
| `OPEN` | A question that the argument or study leaves unsettled. |

<a id="section-which-guarantee-do-you-need"></a>

### Which guarantee do you need?

| Observation | What can go wrong? | Decisive check |
|---|---|---|
| Linear readings with bounded noise | A tiny reading error can mean a large change in the target. | Check the kernels, then compute $\delta\lVert BA^\dagger\rVert_2$. |
| Symbols with $t$ substitutions and $s$ known erasures | Two different targets can give the same corrupted word. | Require target distance $d_T\ge2t+s+1$. |
| Random agreement tests | Several readings can agree locally without admitting one common explanation. | Use a bound for the particular test, field and family. |
| A rounded model’s predictions | A small mean KL loss can hide a changed decision. | Check the margin and the paired answers on the task. |

<a id="section-appendix-e-what-the-lean-files-establish"></a>

## Appendix E · What the Lean files establish

Use the declaration name to inspect its assumptions. A badge at a chapter opening means that at least one step in the chapter has a formal counterpart. The surrounding proof, data and implementation each need their own checks.

The book’s [Lean source](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/formal/ActivationStructure.lean) contains 26 theorem statements. The [recorded build log](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/formal/ActivationStructure_lean.log) reports axioms for 22 declarations. The counts answer different questions. The links below point to the reviewed versions. This index reports a source inspection and the existing build record. A fresh build of the whole companion archive remains outstanding.

### Recovery and measurement design

- **Chapter 1.** The general factorization and collision argument is on paper. [`Filtered.lean` · `first_detection`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/invisible-tensors/Filtered.lean#L83) treats the related case of a tensor filtration.
- **Chapter 5.** [`Signs.lean` · `decode`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean#L155) and `unique` concern a particular signed-query construction. Its check columns carry labels 1 through 14, then 16, 17, 18 and 28. Lab C uses 1 through 18. [`Recovery.lean` · `deletion_iff_unique`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean#L299) and `four_iff_two` relate injectivity after deletions to uniqueness of the underlying signal. The general distance argument and the Hasse derivative identity appear in the text.
- **Chapter 6.** [`Budget.lean` · `minimax`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Budget.lean#L425) and [`Price.lean` · `partition_price`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/legal-probes/Price.lean#L159) give combinatorial budget arguments. [`Superposition.lean` · `bank_erasure_cert_30`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Superposition.lean#L626) and the 34- and 44-row certificates concern erasure constraints. Chapter 6 gives a separate proof of the Gaussian moment thresholds. The five-seed measurements come from the project records.

### Activations and learning

- **Chapters 7–11.** [`Kernels.lean` · `silu_kernel`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Kernels.lean#L119) and the sigmoid, tanh and gated results in the same file address particular families. The book file contains `silent_parity_decouple`, `origin_vanish_of_antipodal_sum`, `largest_dilation_eventually_nonzero`, `flat_dilation_contraction_zero`, `silent_gate_iff`, `pos_homog_ray_blind` and `three_point_identities`. The smoothness reduction, general ridge argument and Fourier analysis still require the written proofs.
- **Chapters 12–14.** The [pooling calculation](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/CorePool.lean) covers the multiplier step of Theorem 14.1. The learning dynamics, rank selection, cyclic error bound and intervention studies have separate evidence.

### Quantization, recurrence and attention

- **Chapters 15–17.** [`OperatorQuotientV2.lean` · `asymmetric_pa_kronecker_gptq_2d_exact_loss`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L199) addresses the quadratic identity. The same file gives a compensated risk bound, a **two-dimensional** orthogonal GMD construction and a ridge balancing identity. Global codebook behavior and end-to-end losses need empirical checks.
- **Chapter 18.** The seven arguments are on the page. Labs G and H and the [worked checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18) test examples. The [Ouro Lean files](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition/proofs) verify individual algebraic steps. The curvature argument uses calculus and the recorded bounds use interval arithmetic. The [22 December proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) checks the 17-weight example over an ordered field. The general projection identity has a separate proof on the page.
- **Chapters 19–21.** [`MomentMatchedAttention.lean` · `mma_virtual_slot_lower_bound`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/lean/MomentMatchedAttention.lean#L142) bounds the slot count. The subsequent simplex identities assume specified moment conditions. [`OperatorQuotientV2.lean` · `coupled_eb_gqa_elimination`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L917) treats a calibration step. The book file includes `tv_chord_bound`, `cubic_peak`, `calibration_nullspace_minimax` and `four_axis_error_composition`. The last of these is a four-step triangle inequality in a pseudometric. Applying it to a cache requires a bound for each step in that same distance. Real-model outcomes remain empirical.

---

<a id="sources"></a>

# Sources & Contributions

*Hidden Information · LocalSymmetry / Gnomon Research Series · December 2026*

Who established the result, what did we do with it, and how much can we claim? Each chapter links a claim to its antecedents, identifies our work and separates project records from independent sources. Follow a chapter title below for the references and the precise scope of each source.

<a id="section-books-to-read-alongside-this-one"></a>

## Books to read alongside this one

In [Chapter 1](#section-fibers-and-determinacy) one extra bit settles the bank’s decision. The auditor needs ten bits for the exact amount. Where you go next depends on which part of that problem interests you.

- **Which details can I drop?** Bsmpx’s *[What Information Can Be Discarded?](https://zenodo.org/records/23943457)* asks which states a system can treat alike while preserving specified outcomes. Compare the database experiment in Table 36 with the synthetic attention experiment in Table 6. The companion *[What Information Must Be Kept?](https://zenodo.org/records/23933793)* asks how much extra information lets you recover the original state. Equations (8) and (9) explain why the largest fiber matters.
- **What error is unavoidable?** Traub, Wasilkowski and Woźniakowski’s *[Information-Based Complexity](https://books.google.com/books/about/Information_based_complexity.html?id=Fx1PAQAAIAAJ)* studies the answers consistent with a measurement. Try [§3 of the shorter survey](https://arxiv.org/html/math/9201269v1#C0.Sx3) after Theorem 1.1. Our pair of accounts gives a lower bound. Their radius of information asks how well a single answer can serve the entire set.
- **How do I measure what a summary keeps?** Start with the examples of coding and inference in MacKay’s *[Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/mackay/itila/toc.html)*. For statistical sufficiency and data processing, turn to §3.5 of Polyanskiy and Wu’s *[Information Theory: From Coding to Learning](https://doi.org/10.1017/9781108966351)*.
- **Why do some neurons give identical readings?** Chapters 3 and 4 of Pinkus’s *[Ridge Functions](https://doi.org/10.1017/CBO9781316408124)* treat uniqueness and identification. In [Figure 8.3](#figure-activation_atlas), try to tell two rows apart. Then read Theorem 8.1 with the weight as the variable and each input as a direction.
- **How can compression teach a network what to represent?** Buchanan, Pai, Wang and Ma’s *[Principles and Practice of Deep Representation Learning](https://arxiv.org/abs/2606.06624)* builds from [compression of a distribution](https://ma-lab-berkeley.github.io/deep-representation-learning-book/Ch4.html) to [Transformer architectures](https://ma-lab-berkeley.github.io/deep-representation-learning-book/Ch5.html). Compare their learning objective with the question we ask in Chapter 12 about the time it takes to learn one component of a target.
- **Which inputs influence a prediction?** Molnar’s *[Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/)* explains how to choose and interpret feature importance measures. Compare permuting a feature with the Chapter 14 experiment that transfers a recorded signal from one prompt to another.
- **What will the change cost in production?** Reddi’s *[Machine Learning Systems](https://mlsysbook.ai/)* follows the costs from [data engineering](https://mlsysbook.ai/vol1/04_data_engineering/04_data_engineering.html) through [quantization](https://mlsysbook.ai/vol1/10_model_compression/10_model_compression.html#sec-model-compression-precision-reduction-strategies-db83). Read the [Volume II preview on KV caches](https://mlsysbook.ai/vol2/10_inference/10_inference.html#sec-inference-scale-kv-cache-compression-943a) alongside [the four corners in Chapter 19](#section-which-two-slots-would-you-keep).

## Where the distinction matters most

Our contribution begins with a way to carry a test from one field into another. Pick two cases that need different answers. Follow them until the system loses the distinction. Then try the smallest repair you can justify.

In [Figure 8.3](#figure-activation_atlas) twelve rows give nine different answer patterns. Four of the five tests suffice to tell all nine patterns apart. Three binary tests can separate at most eight patterns. In [Figure 19.3](#figure-cache_corners) two slots preserve the slope of an answer at the origin. A third is needed to preserve the curvature of the log mass as well. Both counts depend on the question.

- **Measurement budgets.** [Chapter 6](#section-sources-and-contributions-for-chapter-6) gives the Gaussian family result with its positive-cut condition and an example where charging an empty private dimension overprices the bank. The structured moment threshold comes from Gnomon working notes. The chapter now includes the volume and projection argument, the partition proof and the reduction to a fixed target. Independent review of the result and its priority remains open.
- **Neural activations.** [Chapter 8](#section-sources-and-contributions-for-chapter-8) credits ridge uniqueness to Buhmann and Pinkus. Theorem 8.2 addresses a different issue. Can a single identity between dilations force a profile with a full one-sided expansion to be polynomial even away from zero? [Chapter 10](#section-sources-and-contributions-for-chapter-10) gives a second concrete calculation comparing a continuum of probes with a grid.
- **Rank and order.** [Chapter 14](#section-sources-and-contributions-for-chapter-14) starts from established pooling and connected-design arguments. Our derivations address prescribed rank losses in disjoint groups and give a sharp contrast error of $4h(k-h)\varepsilon/k$ for two cyclic orders. Binary swap cancellation and the one-rival forward KL calculation have direct precedents.
- **Two readers.** The trace optimum in [Chapter 15](#section-sources-and-contributions-for-chapter-15) recovers the binary state-discrimination dual. Two-reader fair PCA in [Chapter 18](#section-sources-and-contributions-for-chapter-18) also has a published solution. Our focus is the construction of feature banks and the joint feasibility test with width, gain, energy and error constraints.
- **Attention.** [Chapter 19](#section-sources-and-contributions-for-chapter-19) credits MoMA for the anchored simplex. To match a full first-order response with unrestricted slots and positive anchor masses, we count the rank of the cross-covariance. This objective leaves the key covariance free. [Chapter 20](#section-sources-and-contributions-for-chapter-20) records how the calibration choices performed on the stated samples.

These are statements of contribution. Priority for the narrower mathematical formulations remains open. A project’s own preprint documents provenance, and an independent result may use different notation or appear in another field.

## Chapter guide

### I · Data models

#### [1. Where Information First Disappears](#section-sources-and-contributions-for-chapter-1)

The chapter turns view determinacy into a debugging procedure. It traces conflicting customer summaries back to a specific rollup and demonstrates a one-column repair on the two histories.

**Assessment.** Established quotient and minimax facts. Theorem 1.2 follows by monotonicity of the prefix equivalence relations. The earliest use of the diagnostic name outside the project remains unverified.

#### [2. When Tables Lie Without Containing a Single Wrong Number](#section-sources-and-contributions-for-chapter-2)

The chapter connects a target query’s interaction matrix to a warehouse design choice. With unrestricted real variation and fixed rank-one measurements, the centered rank counts how many extra sums must survive the rollup. The cycle witness and NumPy example make that count testable.

**Assessment.** Application of established contingency-table moves, two-way interaction decomposition and matrix rank. The specific database formulation is already in the project notes. Priority for this measurement interpretation remains open.

#### [3. Why Timing Is Information](#section-sources-and-contributions-for-chapter-3)

The chapter pairs a one-pass order statistic with a test for information erased by pooling. It reports the project’s particular length-shift and classification experiments and gives a worked example in which a positively correlated feature raises deployed squared error.

**Assessment.** Established Gaussian projection, signature coordinates and squared-loss algebra. The two-inclusion diagnostic is a project formulation of invariance and recoverability. The experiments establish observations for the recorded runs. General superiority and priority for this combination remain unresolved.

### II · Reliable information

#### [4. Bits, Surprise, and Invisible Interactions](#section-sources-and-contributions-for-chapter-4)

The chapter tests two ways of measuring what a missing sensor costs on the same three states. Its four-source audit and the worked parity table give readers separate checks for lost information and interactions missed by linear screening.

**Assessment.** Classical entropy and Fourier identities, with a project-specific numerical audit. The three-state construction is an elementary counterexample. Its first appearance has not been established.

#### [5. Can You Trust Your Measurements?](#section-sources-and-contributions-for-chapter-5)

The chapter translates function correction into a test for a sensor bank and pairs it with a check of how many records all sensors accept together. The project contributes the signed-query implementation and the worked tests for the short and doubled banks.

**Assessment.** Established distance, intersection and derivative results, adapted here to measurement design. The signed-query mapping has a project record. The audit does not establish priority for that mapping or optimality for the doubled code.

#### [6. Why Some Recoverable Answers Are Practically Unrecoverable](#section-sources-and-contributions-for-chapter-6)

The chapter connects a target-specific recovery bound to sensor allocation after erasures. Gnomon working notes state the Gaussian moment thresholds for overlapping families and individual targets. The chapter derives them for independent Gaussian rows with full support in each family’s subspace. The paired bank experiment and the orthogonal helper calculation illustrate how an extra row can stabilize a particular answer.

**Assessment.** Classical optimal recovery, Wishart theory and partition truncation support the derivation. The overlapping-family moment threshold and the target-specific exponent are identifiable project results. The written proofs in Chapter 6 have no corresponding Lean check in the cited files. Independent priority remains open.

### III · Activation geometry

#### [7. ReLU, Sigmoid, and the Shapes They Can Detect](#section-sources-and-contributions-for-chapter-7)

We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

**Assessment.** Synthesis and worked examples. Prior identifiability and expressivity results already give the core tanh and ReLU restrictions.

#### [8. A General Theory of What an Activation Can See](#section-sources-and-contributions-for-chapter-8)

We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

**Assessment.** Theorem 8.1 combines established ridge-function uniqueness with finite-dimensional bookkeeping. The one-sided asymptotic hypothesis and global conclusion of Theorem 8.2 are a candidate contribution. Priority in the wider literature on dilation equations remains open.

#### [9. What Biases and Gates Change](#section-sources-and-contributions-for-chapter-9)

We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers.

**Assessment.** The variable-bias result, affine lifting, GLU architectures and ReLU homogeneity have clear precedents. The paired-feature construction and gate bookkeeping are useful finite-set deductions. Priority for those particular deductions remains unverified.

#### [10. Why a Tiny Direction Can Dominate a Network](#section-sources-and-contributions-for-chapter-10)

We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

**Assessment.** The Gram operator, correlation identities and normalization derivatives are established tools. The seven-point conditioning and grid comparison is a candidate worked result under the specified weight laws. Its priority is unresolved.

#### [11. Curvature, Frequencies, and Hidden Interactions](#section-sources-and-contributions-for-chapter-11)

We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

**Assessment.** The three representations and the ReLU decay rate are established. The direct calculations for the chosen gate and the sigmoid proof are useful derivations. They do not establish priority or a training-rate advantage.

### IV · Neural learning

#### [12. What Neural Networks Learn First](#section-sources-and-contributions-for-chapter-12)

The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

**Assessment.** A worked specialization of Hermite integration by parts and earlier leap analyses. The explicit partial-parent formula merits attribution to this derivation. Establishing priority would require a wider search of gated single-index models.

#### [13. When Learning One Pattern Prevents Learning Another](#section-sources-and-contributions-for-chapter-13)

The chapter evaluates a weak quadratic mode at the strong mode’s halfway point and compares the equilibria under decay and a scaled Gram penalty. It also derives a normalized shortcut coefficient for a two-feature model and reports how a changed hop count exposed a flaw in the register generator.

**Assessment.** The matrix equation, soft orthogonality and environment gradient alignment have explicit precedents. The half-time comparison and scalar normalization are useful derivations. Priority for the exact normalization and replication of the pilot remain open.

#### [14. How to Know Whether a Hidden Signal Is Real](#section-sources-and-contributions-for-chapter-14)

Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The book also contributes the four-gate workflow, the swapped-rate example and the digit and ink experiments, including failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

**Assessment.** Established methods underlie both results. The grouped two-direction formula in RANK.1 and the sharp pairwise coefficient in ORDER.1 are concrete derivations to credit here. The searches did not settle priority for either formula. Binary swap cancellation is already published.

### V · Hidden symmetries

#### [15. Different Parameters, the Same Computation](#section-sources-and-contributions-for-chapter-15)

The chapter translates balancing into a test for choosing coordinates at a transformer bridge. It pairs a placement rule for nested feature spaces with a minimum-energy construction for two readers, then shows how to lift the solution back to constrained raw features. The handwriting example reports when the tighter gain bound buys no additional certified decisions. Theorem 15.4 computes the minimum dimension of the error span for a fixed linear edit. The supporting notes derive the tree block test and integer width example. Theorems 15.5 and 15.6 give an exterior test on loops and a width separation for a normalized readout under repeated writes. Theorem 15.7 specializes set generation to write-invariant codes. Theorem 15.8 credits the head count to Rajaraman, Sundaram and Tesfaye. Our further calculations concern the extremal coefficient, gain, optimal settings and routed error budgets. Theorems 15.9 and 15.10 apply classical estimation and reachability to the compatibility of readers across layers and the order of residual updates. Theorems 15.11–15.13 concern optimal wiring, a local test for unwanted responses and the cost of sharing keys under explicitly stated noise models. The companion gives proofs and synthetic checks. Theorems 15.14–15.16 concern the necessity of a shared identity function, an additive update in a tied register and the minimax error of bounded attention mixtures. Their proofs use explicit resource assumptions. Theorems 15.17–15.19 derive the common cell, the accuracy cost of avoiding it and a repeated update from observation budgets. The formal checks cover future equivalence, distinguishing words, the combinatorial covering bound and the finite star count after the topological step. Priority for the specific formulations is unsettled.

**Assessment.** The balancing, equalization, rank approximation, matching and binary trace formulas have established antecedents. The particular combination of placement, gain and raw-feature constraints is an application. Priority for that combination remains open.

#### [16. Quantization Is a Discrete Decision Problem](#section-sources-and-contributions-for-chapter-16)

The chapter uses a codebook transport test to diagnose why an exact real change of coordinates can alter discrete rounding. It connects the project’s two-sided residual calculation and allocation reversal to concrete tests of the encoder and file format.

**Assessment.** Theorem 16.1 is a change-of-variables argument. Related rounding and triangular decompositions are established. The particular numerical comparisons belong to the project. The evidence does not establish priority for two-sided GPTQ or isolate the effect of rotation in the native files.

#### [17. The Token That Was Almost Invisible](#section-sources-and-contributions-for-chapter-17)

The project isolates a key-projection failure and tests a three-stratum, trace-normalized calibration rule with diagonal shrinkage. The chapter reports matched-byte comparisons alongside a decision guardrail that failed despite lower KL and a separate allocation experiment that regressed.

**Assessment.** Token weighting, sink-aware quantization, optimal proportional allocation, the binary KL boundary and uniform surrogate regret all have prior art. The specific calibration recipe, model comparisons and negative controls are the project’s work. The effect of each ingredient in isolation remains unresolved.

#### [18. When a Transformer Thinks Twice](#section-sources-and-contributions-for-chapter-18)

The two-reader width formula is an application of published fair PCA. The alternating-table example uses partial regression. We work out a stopping rule for a particular drift cost and convert two readers' gain and energy limits into angular tolerances. For the four-pass experiment, we keep one answer key across runs, test whether the last write can be replaced by a mixture and calculate how much answer mass a new choice needs.

**Assessment.** We credit the [published two-group optimization](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=3) in 18.3 and the [known two-signal geometry](https://arxiv.org/pdf/2405.07281v2#page=3) in 18.4. The last three arguments use [logistic loss factorization](https://proceedings.mlr.press/v48/patrini16.pdf#page=3), [perspective](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=103), [logarithmic pooling](https://arxiv.org/pdf/1202.3710v1#page=5) and [interval dominance](https://arxiv.org/pdf/1807.01846v3#page=5). The [seven comparisons](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18) trace the reductions and the dated examples. We leave priority for the particular formulations open. The [Ouro record](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) checks the last write on stored inputs. The clean average won the eight-view test.

### VI · KV-cache reduction

#### [19. Attention Is a Reverse Measurement System](#section-sources-and-contributions-for-chapter-19)

The chapter characterizes equality by projected sums of key pairs and separates two matching targets. The Gnomon analysis gives the minimum slot count for the complete first-order response via cross-covariance rank, then fits curvature within a rank-one factorization.

**Assessment.** A mathematical specialization and a measured routing rule. Moment summaries, the simplex slots, anchor biases and the projected-Jacobian construction already appear in prior work. Priority for the exact projected-sum formulation or its cross-rank specialization remains unresolved.

#### [20. What a Transformer Actually Needs to Remember](#section-sources-and-contributions-for-chapter-20)

Gnomon uses retained masses and values as the center for two calibration fits, then tests a coupled per-query-head bias estimate with deletion-based selection and frozen values. The book connects these specific choices to a projection identity and records where a simple selector is competitive.

**Assessment.** A documented implementation and empirical comparison. Prior-centered ridge, least-squares attention matching, partial pooling and asymmetric KV compression all have precedents. The combination’s priority and its performance outside the reused panels remain open.

#### [21. The Limit: What No Compression Method Can Remove](#section-sources-and-contributions-for-chapter-21)

The chapter puts the response-covering, bit-counting and rank tests side by side, with an explicit softmax spectrum for orthonormal values. It pairs these tests with a reproducible 120-to-4 example and a byte ledger for hypothetical hybrid caches. The grouping calculation gives a softmax construction that attains the row bound on the specified finite queries with unrestricted virtual keys and values.

**Assessment.** A worked synthesis of classical bounds and earlier attention-space results. The proposed needle-plus-rank budget is a testable design hypothesis. Its accuracy and storage cost across natural workloads remain unresolved.

## Method and limits

Six reviews, all by the person described in [Who made this book](../docs/index.html#who-made-this-book), covered the 21 chapters and six exercise sets in [the starting edition](https://github.com/LocalSymmetry/hidden-information-book/tree/870efa9c80b694ef38335d9cb574a9194f291002). We searched for the underlying mathematical statements, special cases and neighboring methods, then compared the hypotheses and outputs with the chapter claims. We checked the [companion archive](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d) separately for project records. Where only bibliographic records or abstracts were available, the comparison is limited to the information they support.

The guide reports a targeted literature review. It cannot establish worldwide priority. The worked examples, laboratory scripts and model runs are different forms of evidence. The numerical checks cover selected examples. The review did not retrain the language models or independently reconstruct every historical run. [Appendix E](#section-appendix-e-what-the-lean-files-establish) maps the available formal evidence.

## Citing this edition

LocalSymmetry / Gnomon Research Series (2026). *Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See*. Second edition, chapter and result number. Include the [revision](https://github.com/LocalSymmetry/hidden-information-book/commits/main/) you used. For a result credited to earlier authors, cite their paper directly. Cite this book for its derivation, example, implementation or measured comparison when you use it.

---

<a id="theorems"></a>

# Theorems and proof checks

Select a theorem number to read the statement and its assumptions. The short identifiers also appear in the project notes. The evidence column distinguishes a proof on the page, a numerical check and a named Lean declaration. The formal check applies to the declaration itself.

[Appendix E](#section-appendix-e-what-the-lean-files-establish) gives the scope of the files. The [chapter source notes](#sources) trace each result to its antecedents. The [comparison of guarantees](#section-which-guarantee-do-you-need) explains why noise bounds, error correction and random agreement tests call for different arguments.

## I · When a summary determines an answer

| Result | Assumptions and evidence |
|---|---|
| [Theorem 1.1](#theorem-1-1) and [Theorem 1.2](#theorem-1-2) `U.1-R` | The target must be constant on each fiber. The first-loss test follows the fibers as successive operations merge inputs. Lab A exhibits a collision. |
| [Theorem 1.1](#theorem-1-1) `U.2-R` | Two indistinguishable states with target distance $d_Z$ force worst-case error at least $d_Z/2$. A whole fiber can require a larger radius in higher dimensions. |
| [Theorem 2.1](#theorem-2-1) `U.2` | Transportation cycles preserve the margins. Lab B computes the double-centered rank in the complete-table example. Fixed zeros, integrality and functional dependencies can change the feasible moves. |
| [Theorem 3.1](#theorem-3-1) and [Theorem 3.2](#theorem-3-2) `U.2` | The first calculation conditions on a pooled Gaussian sample. The second gives the two inclusions needed for invariance to a specified shift and recovery of the target. The experiments use particular features and data. |

## II · Faults and noise

| Result | Assumptions and evidence |
|---|---|
| [Chapter 4](#section-how-do-two-losses-combine) `U.2` | Conditional Shannon entropy gives a supermodular loss of information when coordinates are removed. A largest-fiber count can violate this inequality. |
| [Theorem 5.1](#theorem-5-1) `CODE.U1` | With exact coordinate comparisons on any alphabet, $t$ substitutions and $s$ marked erasures require $d_T\ge2t+s+1$. Lab C tests two binary codes. `Signs.lean` and `Recovery.lean` concern related special cases. |
| [Chapter 5](#section-how-many-records-pass-every-check) `CODE.U2-A` | The union bound limits the chance that any tested constraint fails. A proximity guarantee needs additional structure for the family and the distribution of tests. |
| [Chapter 5](#section-which-polynomial-measurements-distinguish-the-inputs) `CODE.U3-A` | The binomial expansion gives the Hasse coefficients without division by factorials. Over $\mathbb F_2$ the second coefficient of $X^2$ is one. |
| [Theorem 6.1](#theorem-6-1) `U.2-L` | For unrestricted real inputs and Euclidean noise of radius $\delta$, the minimax error is $\delta\lVert BA^\dagger\rVert_2$ if $\ker A\subseteq\ker B$. Otherwise it is infinite. |
| [Chapter 6](#section-what-if-each-sensor-can-see-only-part-of-the-state) `U.5` | The chapter derives the all-target and fixed-target moment thresholds for independent Gaussian rows with full support in their subspaces. Only positive private cuts need protection. The partition formula assumes every family has private directions. Lab D samples the one-family case. |

## III · What an activation can measure

| Result | Assumptions and evidence |
|---|---|
| [Theorem 8.1](#theorem-8-1) `ACT.1` | For a continuous activation on a finite set, vary the weights over the whole space. The proof separates the two parities and then the lines. `silent_parity_decouple` checks the parity step. |
| [Theorem 8.2](#theorem-8-2) `ACT.1g+` | A full one-sided power expansion at zero lets a finite dilation identity force a polynomial. `flat_dilation_contraction_zero` checks a contraction step. The log-periodic examples explain why any prescribed finite smoothness can fall short. |
| [Chapter 9](#chapter-9) `ACT.2` | Varying the bias separates a finite set for ReLU. A linear gate exchanges pair sums and differences. Bias-free ReLU networks are positively homogeneous. The file checks `silent_gate_iff` and `pos_homog_ray_blind`. |
| [Chapter 10](#section-how-narrow-is-the-useful-interval) `ACT.3` | For the seven points and continuous weights in this example, the smallest raw singular value scales as $b^{3/2}$. The least eigenvalue of the standardized Gram matrix on zero-sum contrasts scales as $b$. The finite grid is a separate calculation. |
| [Chapters 10](#chapter-10) and [11](#chapter-11) `ACT.3–4` | `three_point_identities` checks the three-point algebra behind the gain comparison. Lab E also measures parity on a sign cube. Hinge integration, Gaussian Hermite coefficients and Walsh differences use separate assumptions. |

## IV · Learning and tests of a representation

| Result | Assumptions and evidence |
|---|---|
| [Chapter 12](#chapter-12) and [13](#chapter-13) `U.6` | Fixed-feature flow gives exponential residuals. The scalar logistic equations require decoupled modes in a different model. The gate and shift experiments test predictions about particular training runs. |
| [Theorem 14.1](#theorem-14-1) `RANK.1` | **Exact KL cost of losing specified ranks in disjoint groups.** Positive finite distributions, ties count. Rival exchange and pooling. |
| [Theorem 14.2](#theorem-14-2) `ORDER.1` | **Two orders and the sharp error in a score difference.** Additive content and position, bounded errors. Integrate cyclic differences. |
| [Theorem 14.3](#theorem-14-3) `MESSAGE.1` | **Near-exact finite messages and a sharp encoder bound.** Fixed context, row-stochastic factors, no bypass. The rigidity conclusion requires equal alphabet sizes. Written proof and `message_bound.py`. |
| [Theorem 14.4](#theorem-14-4) `PROBE.1` | **A common codebook and transfer to new partners.** Fixed alphabet, no bypass, anonymous reader, uniform path triples. Proof and finite examples in `check_probes.py`. |
| [Chapter 14](#chapter-14) `PROBE.2` | **Identical cut responses with different routes.** Explicit graphs and a named internal clamp. Algebra and finite examples. |
| [Chapter 14](#chapter-14) `PROBE.3` | **Neuron communities, conditional reselection and transfer.** One Qwen checkpoint and a restricted layer range. Neither refinement cleared the improvement threshold. `labs/community/recount.py` checks four sets of records. |
| [Chapter 14](#chapter-14) `PROBE.4` | **Deletion responses can agree on every mask and disagree on a transplant.** Fixed group, reader has access to recipient context. `labs/community/Transfer.md` and `separation.py`. |

## V · Linear readers, quantization and reuse

| Result | Assumptions and evidence |
|---|---|
| [Theorem 15.1](#theorem-15-1) `Q.3 / Q.3b` | Balancing uses positive definite Gramians. The rank-$r$ truncation error is the sum of the discarded squared singular values. `OperatorQuotientV2.lean` gives a related ridge identity. |
| [Theorem 15.2](#theorem-15-2) `READ.1` | **Exact placement of nested feature banks and hard anchors.** Simultaneous linear access on fixed examples. Adapted row basis and allocation. |
| [Theorem 15.3](#theorem-15-3) `READ.2` | **Minimum energy under two bounded readouts.** Shared free space and charged raw bank. Positive spectral part and shortest lift. |
| [Theorem 15.4](#theorem-15-4) `EDIT.1` | **Minimum dimension of the error span for a fixed linear edit.** Full Cartesian grid, fixed linear reader and a possibly oblique projector. No norm guarantee. Written proof and exact rational examples in `boundary.py`. |
| [Theorem 15.5](#theorem-15-5) `RING.1` | **Count common orthogonal blocks from a connected graph of pairs.** At least three supported external legs. Linear arithmetic for bounded ring dimensions. Written proof and `ring.py`. |
| [Theorem 15.6](#theorem-15-6) `WRITE.1` | **Exact width of a normalized Boolean head.** Both bit writes, exact linear updates. Readout class specified. Written proof and `check_writes.py`. |
| [Theorem 15.7](#theorem-15-7) `WRITE.2` | **Minimum memory under a polynomial readout.** Both writes, total degree, a nonzero full interaction. Written proof, combinatorial lower bound in `Width.lean` and `check_depth.py`. |
| [Theorem 15.8](#theorem-15-8) `GAIN.1` | **Sharp gain and head count at minimum gain.** Fixed queries, one bit per slot, bounded values and weight changes, free output constant. Written proof, `check_gain.py` and `check_tied.py`. |
| [Theorem 15.9](#theorem-15-9) `STACK.1` | **Recovering a task through a stack.** Linear system or local derivatives, Euclidean disturbance budget. Written proof and `check_composition.py`. |
| [Theorem 15.10](#theorem-15-10) `STACK.2` | **Collision under reordered residual updates.** Closed shears, independent coordinate errors. Exact construction, lab and `check_composition.py`. |
| [Theorem 15.11](#theorem-15-11) `KEEP.1` | **When to finish a pair.** Bilinear trees, independent inputs, fixed clean power and isotropic noise. Written proof, lab and `check_selectivity.py`. |
| [Theorem 15.12](#theorem-15-12) `KEEP.2` | **The sibling test.** Exact task, full-support product inputs, independent isotropic perturbations. Written proof and `check_selectivity.py`. |
| [Theorem 15.13](#theorem-15-13) `KEEP.3` | **The cost of sharing keys.** Fixed width, common contrast grid and additive noise on queries and key differences. Factorization, lab and `check_selectivity.py`. |
| [Theorem 15.14](#theorem-15-14) `PATH.1` | **Three commands force the shared computation.** Continuous bottleneck, anchored common path, independent blocks. Written proof and lab. |
| [Theorem 15.15](#theorem-15-15) `PATH.2` | **Overlapping sequences force an update.** Tied exposed register, all words of fixed length, all real increments. Proof and finite walk optimizations. |
| [Theorem 15.16](#theorem-15-16) `PATH.3` | **The price of reading an address.** Adaptive convex mixtures, bounded ratios, worst-case disturbances after pooling. Proof, lab and `check_overlap.py`. |
| [Theorem 15.17](#theorem-15-17) `CELL.1` | **Two reads force a star.** Minimum continuous storage, late sign, two adaptive reads. Written proof and `Star.lean` for counting. |
| [Theorem 15.18](#theorem-15-18) `CELL.2` | **The cost of avoiding the center.** Fixed pairs, unit balls, uniform error and a gain bound. Proof, lab and `check_cells.py`. |
| [Theorem 15.19](#theorem-15-19) `CELL.3` | **One more command.** Full real domain, matching width, tied updates, common endpoints. Proof and one-length counterexample. |
| [Theorem 16.1](#theorem-16-1) `Q.DISC-A` | Transform the metric and carry the codebook along with the coordinates for exact nearest-codeword projection. The native encoder comparisons in Chapter 16 also change grouping or weight tying. |
| [Chapter 16](#chapter-16) `Q.2 / Q.2b / Q.8` | The Schur complement measures best linear residual variance. The compensation identity applies to the stated quadratic loss. The companion file checks the two-dimensional Kronecker loss and a two-dimensional geometric mean construction. |
| [Theorem 17.1](#theorem-17-1) `Q.2-PULLBACK / SINK` | Weights proportional to the group bounds minimize the derived upper bound. The reported calibration weights are empirical. Lab F shows how changing a weight changes the codeword. |
| [Theorem 17.2](#theorem-17-2) `Q.MARGIN / Q.KL-FLIP` | Moving the winning probability to a tie with the closest rival has an exact KL cost. `verify_edition2_labs.py` checks the three-option example. |
| [Theorem 17.3](#theorem-17-3) `Q.RD` | Uniform loss error at most $\epsilon$ over the same feasible set bounds allocation regret by $2\epsilon$. The observed regressions alone do not identify their cause. |
| [Chapter 18](#chapter-18) `L.1 / L.2 / L.4 / Q.10` | The chapter gives a spherical step, a rank obstruction and a coherence ratio between 0 and $T$ for nonzero total step energy. A ratio above one indicates positive net cross terms. |
| [Theorem 18.1](#theorem-18-1) `U.L3` | **Partial regression for alternating tables.** The Frisch–Waugh–Lovell calculation holds the index stream fixed. Lab G packs 17 indices in nine bytes. [Collision.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) checks the example over all tied assignments. |
| [Theorem 18.2](#theorem-18-2) `U.L4` | **A stopping rule for the stated drift model.** Least-squares variance and compulsory drift have separate costs. Their sum gives the threshold. Lab H searches a finite grid. |
| [Theorem 18.3](#theorem-18-3) `READ.3` | **Two-group fair PCA.** Apply the published result of Tantipongpipat and colleagues to two normalized maps. The proof covers tied eigenvalues. No power cap is imposed. |
| [Theorem 18.4](#theorem-18-4) `READ.4` | **One channel under joint limits.** Convert each bounded fit to a required cosine, then use the two-signal geometry of multicast beamforming. The lab checks unequal gains and error budgets. |
| [Theorem 18.5](#theorem-18-5) `LOOP.5` | **One key across passes.** Use the logistic loss identity in Patrini and colleagues. Add the signed changes before maximizing over one fixed sign per group. Independent signs across groups make the bound exact. |
| [Theorem 18.6](#theorem-18-6) `LOOP.6` | **When the endpoint mixture wins.** The perspective construction gives a sufficient curvature test in the relative logits. The check covers each stored incoming state separately. A common mixing weight need not work. |
| [Theorem 18.7](#theorem-18-7) `LOOP.7` | **Room to change the winner.** Logarithmic pooling and interval dominance give the choice test. With fixed positive answer masses the proof also gives the exact cost of protecting full loss. Equality in the winner test allows only a tie. |

## VI · What a cache must keep

| Result | Assumptions and evidence |
|---|---|
| [Theorem 19.1](#theorem-19-1) `KV.U1-E` | For finite nonempty caches with positive masses, cross-multiply the two attention ratios and group equal projected key sums. Restricting the queries changes the test. |
| [Chapter 19](#chapter-19) `KV.U1a+ / MOM.3` | `tv_chord_bound` and `cubic_peak` cover the total variation and scalar cubic bounds. The local moment fit uses the rank of a cross-covariance and unrestricted virtual slots. |
| [Chapter 20](#chapter-20) `U.L2 / S.5` | The measured shift between recurrent and cache paths concerns the stated freezing protocol and scoring positions. It cannot rule out other computations. |
| [Chapter 20](#figure-cache_swap) `PA-AM / GQA` | Prior-centered fitting depends on calibration queries. `coupled_eb_gqa_elimination` concerns one elimination step. The combined selector and frozen-value results are measurements. |
| [Theorem 21.1](#theorem-21-1) `KV.U2 / KV.U2-R` | For $K$ orthonormal values and $1\le b\le K$ shared value rows, the RMS lower bound is $\lambda\sqrt{(K-b)/K}$ on the specified retrieval queries. Lab I attains it. The bit and covering bounds have different hypotheses. |
| [Chapter 21](#chapter-21) `KV.U1 / KV.U2` | `four_axis_error_composition` joins four bounds by the triangle inequality. `calibration_nullspace_minimax` treats a target hidden from calibration. Neither determines the cost of natural contexts. |

## What Lean checks

The book’s Lean file contains 26 theorem statements and 22 recorded axiom checks. [Appendix E](#section-appendix-e-what-the-lean-files-establish) links to the source, the original log and declarations in the companion archive. The remaining evidence consists of the written arguments, the [nine labs](#section-appendix-c-nine-python-labs) and the [reported measurements](#measurements).

---

<a id="failed-predictions"></a>

# Failed predictions and counterexamples

On one multiple-choice test, a change to the model lowered the average prediction loss and cost it 18 correct answers. Which result should decide whether to keep the change? It depends on what the test was meant to protect.

A failed gate is a missed acceptance condition. An exploratory comparison may also go against a prediction. Both depend on what was measured. A mathematical counterexample has a different force. A single admissible case settles the proposed universal statement.

## What changed in the experiments?

<a id="section-n1-a-lower-loss-and-fewer-correct-answers"></a>

### N1 · A lower loss and fewer correct answers

The `IQ3_XXS` encoder for Qwen3-4B used the same number of bytes as the stock encoder. It reduced mean token KL by 25.10% and WikiText-103 perplexity by 3.71%. On 500 MMLU-Pro questions it gained 30 answers and lost 48, a drop of 3.6 percentage points. The mean margin fell by 1.17 nats. The prespecified accuracy check failed. The two-sided paired sign test gave $p=0.0535$.

[Chapter 17](#theorem-17-2) calculates exactly how little KL divergence can suffice to change a winner. For probabilities $(0.52,0.45,0.03)$, moving just the first two to a tie takes about 0.00253 nats.

### N2 · The allocation that won on a surrogate

At the same byte budget, `Gnomon-RD` raised held-out KL from 0.45781 to 0.49972 against uniform `Gnomon v2.1 IQ2_XS` on Qwen3-4B. The reported increase was 9.16%. MMLU-Pro accuracy fell by 1.2 points. The `RD_at_U_UD_IQ3_XXS` comparison lost 5.6 points. The two 27B three-tier reallocations raised validation KL by 16.87% and 12.92%.

[Theorem 17.3](#theorem-17-3) needs a uniform bound on the surrogate error. Two things to check are errors in the per-tensor estimates and interactions between tensors. A rise in KL alone cannot tell us how much each contributed.

### N3 · A coordinate change before rounding

On Qwen3-4B with the native `IQ2_XS` encoder, WikiText-103 perplexity rose 7.84% after a SwiGLU permutation and 0.43% after RMS equalization. The increases for norm folding, signed Paley and block Hadamard were 288.7%, 283.3% and 1,362.6%. In the last three cases the file also grew by 0.778 GB. [Chapter 16](#section-what-happens-in-a-model-file) explains how grouping and weight tying affect the comparison. The separate PyTorch test used a different encoder.

### N4 · Rounding a continuous repair

A ridge correction to `down_proj` in the Qwen3-4B `PA-AM` test had to pass through a second discrete choice. After projection onto the `IQ2_XS` codebook, validation KL rose from 0.35524 to 0.39048. Measure the exported weights. [Figure 16.1](#figure-quantizer_grid) gives a one-weight example of a changed decision.

### N5 · A three-bit method that took 4.58 bits

Alternating two stochastic three-bit approximations reduced excess negative log likelihood by 81.2% relative to the tied three-bit baseline in `EXT-14A`. Packing the two tables took 4.58 bits per weight. The resulting KL was about 4.5 times that of ordinary four-bit rounding at 4.00 bits per weight. [Chapter 18](#theorem-18-1) asks what two tables can do when they share one index.

### N6 · A new path through the model

On the revised five-register problem, a DeltaNet side channel raised the suffix-transfer score from zero to 0.496 under the freezing protocol. The model outscored its matched control on three splits. Disabling that channel at test time caused no reported drop in accuracy. The two reported scores were 23.4% and 21.1%. Two passes reached 22.7%, compared with 21.1% at four. The loss remained close to $\ln 5$.

[Chapter 18](#section-does-opening-a-path-improve-the-answer) separates transmitting a signal from showing that the predictor uses it to compose register swaps. The older project summary supplies no run-level traces for this comparison.

### N7 · A shortcut in the register generator

Both `B3` and `G3` scored 100% on the original and reformatted tests and 0% when the depth changed. In the first generator a requested register could inherit the first printed digit whenever the number of hops was smaller than the number of variables. [Chapter 13](#chapter-13) works through the shortcut. The depth change broke it.

### N8 · A numerical control as large as the effect

In the `EXT-13` precision check, the intended change was about 0.004 per element. Near one, the upward spacing between BF16 numbers is 0.0078125. Even with no intervention the two calculations disagreed. Recomputing the measured core in FP32 reduced the reported control from about 1.34 to 0.0030 in `M_9` and 0.0015 in `M_8`. The estimated interaction fell from 1.34 to $8.3\times10^{-6}$. [Problem 4.3](#practice-iv) checks the arithmetic. The underlying traces are unavailable here.

### N9 · The price of recording position

The position features used four bins for the first, second, third and later words. Compare the two classifiers on the original inputs before measuring the effect of a change to those inputs.

| Test | Original inputs | After the change |
|---|---|---|
| TREC | The position model alone was right 23 times and the bag alone 20 times. | Adding “please” reduced the position count from 424 to 222 and the bag count from 421 to 419. |
| Banking77 | On the balanced training run the corresponding counts were 111 and 257. Position started 4.74 percentage points behind. | With “please” the position count fell from 2,150 to 2,058 and the bag count from 2,296 to 2,289. |
| MNIST | The richer patch summary gave 934 correct, the simpler one 927. | A one-pixel shift gave 925 and 926. |

[Chapter 3](#figure-fig02_sandwich) calculates the paired tests. The Banking77 value $p=1.85\times10^{-14}$ compares the classifiers on the original requests.

### N10 · When a local fit travels too far

A single-anchor fit matches attention near one query. The [earlier GPT-2 summary](https://github.com/LocalSymmetry/hidden-information-book/blob/d81928ffd05d4227e63eddef6238c370702af100/scripts/build_site.py) reported worse results than sparse controls in layers 5 and 10. It gave relative improvements from −105% to −3,935% and from −469% to −2,899%, respectively. The percentages alone give no absolute error.

[Chapter 19](#section-does-the-span-pick-a-compressor) distinguishes a bound for one query from the empirical choice of a median span cutoff of 8. A match at the anchor supplies no uniform guarantee far from it.

### N11 · Two paired tables, two directions of change

At the reported setting $\alpha=1$, `PQ4_MARGINAL` had 1.0165 times the KL of `TIED_RTN4`. The method that included cross-pass terms, `PQ4_Q10_ALT`, had 0.9211 times its KL. The first method also had lower negative log likelihood than the second on this test. [Chapter 18](#section-what-happened-at-equal-file-size) lists the comparators. The public summary leaves the meaning of $\alpha$ unspecified.

<a id="section-n12-one-target-and-five-seeds"></a>

### N12 · One target and five seeds

[Chapter 6](#section-where-should-five-extra-rows-go) compares two allocations on a target private to the first family of sensors. In `STABLE-CUT-04`, part C, the median paired amplification ratio of the 38-row to the 35-row design was 1.458. That cleared the primary threshold of one. The stronger predictions missed. The median was below two and only three of five seeds had ratios above one.

### N13 · Finding the control that changes just one choice

At 16× compression of the middle region, the combined fit in [Chapter 20](#section-what-did-the-comparisons-show) beat PA-AM on 21 of 24 documents. Against a method that also froze the values but selected by RMS, it won on 13 of 24 documents. The two-sided Wilcoxon test gave $p=0.143$ for that comparison. The evidence isolates the contribution of the selection rule less clearly than the first comparison suggests.

### N14 · A loop that lost to the unedited model

On the [64 two-digit pairs in Chapter 18](#section-the-control-that-won), a rule that could switch to early writes beat a last-only adapter by 19 choices. Both methods saw eight versions of each question. Simply aligning the eight unedited margins and averaging them beat the switch by 59 choices. The switch selected the loop on 43 of 64 pairs, then on none of 16 pairs with different wording. A reduction in worst-case loss against one fitted plan leaves open how good an inexpensive output rule can be.

## Seven counterexamples to try

| Claim to test | A case to compute |
|---|---|
| The largest-fiber count obeys the Shannon inequality. | On $(0,0),(1,0),(0,1)$, losing both coordinates costs $\log_2 3$ bits, less than the sum of the two single costs. [Chapter 4](#section-how-do-two-losses-combine) derives the Shannon inequality separately. |
| A larger dilation span rules out any finite collision. | For $s>0$ take $f(s)=s^{1.3}\exp(\cos(2\pi\log_2 s))$. It has infinitely many log frequencies but $f(2s)=2^{1.3}f(s)$. [Chapter 8](#section-where-can-the-smoothness-test-fail) removes even the proportional pair. |
| Enough ReLU layers can distinguish every pair of radii. | On a ray, $2F(v)-F(2v)=0$ for every bias-free ReLU network. [Figure 9.1](#figure-ray_wall) shows what a second layer does change. |
| A full-rank continuum guarantees a full-rank grid. | On the seven points in [Chapter 10](#section-how-narrow-is-the-useful-interval), a symmetric grid containing zero with step $\Delta$ and at least two positive samples gives rank 5 for $0<b\le\Delta$. The continuous family has rank 7. |
| Doubling a weight before rounding makes no difference. | With codewords $-1,0,1$, [Figure 16.1](#figure-quantizer_grid) gives $Q(0.4)=0$ and $Q(0.8)/2=0.5$. |
| The ordinary derivative detects every nonconstant polynomial. | Over $\mathbb F_2$, $X^2$ has zero derivative and second Hasse coefficient one. [Chapter 5](#section-which-polynomial-measurements-distinguish-the-inputs) expands the shift. |
| Eight shared value rows suffice for any 32 retrievals. | With orthonormal values and score 10 on each matching key, the RMS error is at least 0.8648 to four decimal places. [Chapter 21](#figure-needles) constructs a softmax cache attaining the bound. An arbitrary nonlinear decoder lies outside this argument. |

---

<a id="measurements"></a>

# Experiments and measurements

What was changed, what stayed fixed and what counted as a success? The comparisons below come from project records. The [source notes](#sources) link the study plans and amendments. Some earlier runs have only a summary. The [data file](../docs/evidence.json) gives the identifiers, reported values and status for each entry.

## How much noise can a measurement tolerate?

[Chapter 6](#section-where-should-five-extra-rows-go) distinguishes the worst amplification across all targets from the value for one interaction. In `STABLE-CUT-04-C` the median across five seeds for that interaction fell from 61.95 at 35 rows to 21.61 at 38 rows. A target private to the first family gave a different ordering. Two stronger predictions about that target [failed](#section-n12-one-target-and-five-seeds).

## What remains readable after a model changes?

| Record | Design and result | Limit |
|---|---|---|
| `READ-DIGITS-009` | Ten runs on one digit split. After full adaptation the original reader scored 36.35% and a refit reached 78.64%. A frozen-trunk refit reached 97.82%. | The 80% recovery prediction for full adaptation failed. Grouping the original probabilities won on parity. |
| `READ-PAIR-010` | For two pairs of fitted linear corrections, a shared width of 32 gave worst relative squared errors of 1.55024% and 0.00314%. | Isotropic inputs and a matrix calculation. No language task was scored. |

[Inspect the digit experiment](#figure-readers) and [the two-reader calculation](#theorem-18-3). The [reproduction scripts and per-seed results](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs) are in the book repository.

## Which predictions changed after rounding?

The [Chapter 17 comparison](#section-what-happened-on-the-held-out-questions) used Qwen3-4B, 32,768 calibration tokens, 100,000 scored positions across five domains, WikiText-103 test perplexity and 500 MMLU-Pro questions. Rows 1 through 4 compare the Gnomon encoder with stock llama.cpp at identical serialized byte counts. Row 5 compares a new allocation with uniform `Gnomon v2.1 IQ2_XS` at the same byte count. The last three rows have different file sizes.

| Row | Record and comparator | Change in bytes |
|---:|---|---:|
| 1 | `Q-SINK-IQ2XXS-001` · Stock `L_IQ2_XXS`, 1.241 GB | 0 |
| 2 | `Q-SINK-IQ2XS-002` · Stock `L_IQ2_XS`, 1.348 GB | 0 |
| 3 | `Q-SINK-Q4KM-003` · Stock `L_Q4_K_M`, 2.491 GB | 0 |
| 4 | `Q-SINK-IQ3XXS-004-FAIL` · Stock `L_IQ3_XXS`, 1.664 GB | 0 |
| 5 | `Q-RD-MILP-005-FAIL` · Uniform `IQ2_XS` | 0 |
| 6 | `Q-SINK-U-IQ2XXS` · Unsloth `UD_IQ2_XXS` | −8.7 MB |
| 7 | `Q-SINK-U-IQ3XXS` · Unsloth `UD_IQ3_XXS` | −4.2 MB |
| 8 | `Q-SINK-U-Q4KM` · Unsloth `UD_Q4_K_XL` | −49.1 MB |

Positive reductions mean lower KL. Brackets give the reported 95% intervals in percent. The tail statistic, `CVaR95`, averages the worst 5%. For perplexity a negative change is better.

| Row | Mean KL reduction | Tail reduction | Perplexity change |
|---:|---:|---:|---:|
| 1 | 37.96% [33.0, 42.9] | 26.54% | −20.55% |
| 2 | 25.00% [23.4, 26.7] | 12.61% | −6.90% |
| 3 | 21.47% [19.0, 23.9] | 18.32% | −4.00% |
| 4 | 25.10% [23.6, 26.6] | 19.65% | −3.71% |
| 5 | −9.16% [−10.7, −7.6] | −5.88% | −5.09% |
| 6 | 40.11% [34.8, 45.3] | 29.78% | −25.92% |
| 7 | 30.83% [29.5, 32.2] | 25.78% | −8.96% |
| 8 | 16.01% [13.3, 18.7] | 15.54% | −1.83% |

Which two rows missed the study’s decision criteria? Check the changes in correct answers. One net answer on this test is 0.2 percentage points.

| Row | Gains / losses | Accuracy | Mean margin change in nats | Decision |
|---:|---:|---:|---:|---|
| 1 | 43 / 21 | +4.4 pp | +7.18 | Pass |
| 2 | 49 / 16 | +6.6 pp | +5.30 | Pass |
| 3 | 25 / 6 | +3.8 pp | +0.75 | Pass |
| 4 | 30 / 48 | −3.6 pp | −1.17 | Fail |
| 5 | 41 / 47 | −1.2 pp | −4.15 | Fail |
| 6 | 55 / 39 | +3.2 pp | +10.73 | Pass |
| 7 | 29 / 23 | +1.2 pp | +0.71 | Pass |
| 8 | 18 / 13 | +1.0 pp | +0.52 | Pass |

[Compare rows 4 and 5](#section-n1-a-lower-loss-and-fewer-correct-answers). Both lost answers. Only row 5 increased mean KL.

## Two passes at the same file size

`LOOP-PQ4-27B-006` covers the `M_9 down_proj` matrices of Qwen3.8-27B. The project reports 183,828,768 serialized bytes for each of seven methods, about 4.125 bits per weight. In a separate packing check, 64 of 64 pages round-tripped at a payload of 4.000 bits per weight. The evaluation used 24 held-out blocks of 512 WikiText-103 tokens, numbered 100 through 123.

The table shows five of the methods. Parentheses give the KL ratio to `TIED_RTN4`. Compare within each column. The public report labels two settings by $\alpha$ without defining it. The last column gives negative log likelihood at $\alpha=1$.

| Method | KL at 0.30 | KL at 1.00 | NLL |
|---|---:|---:|---:|
| `TIED_GPTQ4` | 0.002915 (1.0441) | 0.016159 (1.0350) | 2.842900 |
| `PQ4_MARGINAL` | 0.002801 (1.0031) | 0.015871 (1.0165) | 2.830273 |
| `TIED_RTN4` | 0.002792 (1.0000) | 0.015612 (1.0000) | 2.841512 |
| `TIED_FIT16` | 0.002623 (0.9394) | 0.014727 (0.9433) | 2.841495 |
| `PQ4_Q10_ALT` | 0.002582 (0.9249) | 0.014381 (0.9211) | 2.834613 |

Against `TIED_RTN4` the alternating table gave reported KL comparisons of $p=0.00295$ and $p=0.00972$ in column order. Its NLL difference was $-0.00690$ at $\alpha=1$ ($p=0.0212$). The fitted single table changed NLL by $-0.000017$ ($p=0.417$).

Against `TIED_FIT16` at $\alpha=1$ the alternating table reduced the core output MSE by 3.67%, KL by 2.35% and NLL by 0.00688. The NLL comparison favored it on 19 of 24 blocks. The reported Wilcoxon test gave $p=0.00175$ and the one-sided sign test gave $p=0.00331$. [Chapter 18](#section-what-happened-at-equal-file-size) also reports what changed with a coupled fit.

## What can we keep in a smaller cache?

**`KV-EB-VFREEZE-007`.** The [WikiText-103 table](#section-what-did-the-comparisons-show) reports three middle-region compression ratios on Qwen3-4B. At 4×, 8× and 16×, the combined fit gave perplexities 11.3444, 11.5235 and 12.0751. It beat PA-AM on 23, 24 and 21 of 24 documents. The last count drops to 13 when the control also freezes the stored values.

The two-sided paired Wilcoxon tests use 24 document losses. A baseline check recorded an absolute difference of 0.002723 nats, above the planned tolerance of 0.001 and below the implemented tolerance of 0.01. The combined method used another injection path. These panels had already been inspected.

**`KV-QUALITY-007b`.** Full attention answered 121 of 179 questions correctly. At 10× with passage queries, the project’s PG2 run answered 63 correctly, TopK-RMS 100, PA-AM 103 and the combined method 106. With recent queries the counts were 75, 94, 96 and 91. The 20 records contain only 12 distinct articles. The reported question-level test for PA-AM against PG2 with passage queries ($p=4.71\times10^{-6}$) is descriptive. Resample whole articles for uncertainty.

**`KV-HYBRID-CUT-008`.** At cut 24 in the FP32 core of the hybrid Qwen3.8-27B model, the single-pass attributions to recurrent and cache paths were 83.9% and 16.1% in `M_9`. In `M_8` they were 78.3% and 21.5%. The recurrent path had the larger share on 20 and 22 of 24 blocks, respectively. With the cache frozen in pass two of `M_9`, the shares were 99.99% and 0.00%. Across three passes the cost was 0.00247 nats. [Chapter 20](#chapter-20) gives the scoring window and the limits of this intervention.

## A finite message in a frozen decoder

[Chapter 14](#section-can-we-read-a-decoder-s-intermediate-answer) reports `DECODER-MESSAGE-011`. The native swap failed the planned transfer test (40/256). A supervised attention head with marked spans solved 256/256, tying exact table lookup. The separate-chat baseline solved 177/256. Reversing the sentences exposed a separate failure. The [run notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge) include that failure, the example-based repair, controls and intervals.

## When both letters are right and the comparison is wrong

[Chapter 14](#section-can-we-change-one-fact) reports `TWO-BOXES-012`. The selected edit passed 80 of 80 held-out interventions with a matched second letter and 0 of 288 with a conflicting second letter. Of 16 conflict cases tested over all 128 whole-position subsets, eight had no successful subset. [Try the recorded edits](../docs/labs/two-boxes.html) or [recheck the data](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). The claim concerns restricted first-token choices on one template.

## The letter and its spelling

[Chapter 14](#section-where-was-the-letter) reports `ROLE-014E`. On 512 new prompts, recomputing coordinate 138 with the other 65 at recipient values under suppression took exact first-token hits from 5 to 401. After trimming spaces they went from 459 to 401. The [drawer lab](../docs/labs/feature-role.html) and [technical account](../docs/feature-roles.html) separate this sample from the swap and recovery tests.

## Two answers from the same cache

[Chapter 18](#section-what-must-stay-available-until-the-sign-arrives) reports `SIGN-018B`. On the fresh addition families, borrowed values produced both target answers in 105/144 cases, compared with 41/144 for a joint key and value edit. The second expression was supplied. [Inspect the original pairs and the scoring rule](../docs/records.html#glimmer-before-the-sign).

## Can two writes cancel?

[Chapter 18](#section-what-should-we-measure-on-each-pass) reports `LOOP-018C`. For Ouro-1.4B on 16 versus 25, the final position's contribution on pass one was −0.01507. The full pass gave +0.04350. In a separate finite comparison on 32 fitting pairs the sum of the worst full-loss changes was about +74.4 millionths of a nat per view. Holding the answer key fixed through all four runs gave −609.9. The [record](../docs/records.html#ouro-in-four-passes) distinguishes the local derivative, the finite changes and the normalized-exit resets.

## How good was the last pass alone?

[Chapter 18](#section-can-the-last-pass-do-the-job-alone) reports `LOOP-018D`. The [continuous bound](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) covers every last strength on 8,448 stored inputs. The comparison on 64 two-digit pairs used eight related views per pair. The last-only mixture, switch and aligned clean average made 434, 453 and 512 correct A/B choices respectively. The comparison is retrospective. It does not test a general ability to improve on new questions.

## Can the common prediction change its mind?

[Chapter 18](#section-when-can-a-different-choice-win) reports `LOOP-018E`. On 64 of 64 main pairs the larger geometric mean of the two aligned clean probabilities exceeded one half. On 7 of 32 fitting pairs both geometric means were below one half. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/common_choice.py) uses the unedited margins. It tests feasibility without labels. It checks correctness separately.

## What if A and B lose probability together?

[Figure 18.5](#figure-mass_room) reports `LOOP-018F`. On 64 stored groups of eight views, suppose each view retains the same fraction of its A/B mass. At 100%, 99%, 95% and 90%, respectively 64, 38, one and zero groups admit a common conditional prediction protecting both mean losses on either answer. The lone pair at 95% is 25 versus 36. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/mass_room.py) checks 101 retention settings on all 160 groups. These are hypothetical changes to probabilities, with no additional model executions.
