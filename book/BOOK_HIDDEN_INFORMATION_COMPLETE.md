<a id="preface"></a>

# Hidden Information
<a id="section-what-data-neural-networks-and-transformers-can-and-cannot-se"></a>

## What Data, Neural Networks, and Transformers Can and Cannot See

*LocalSymmetry · Gnomon Research Series · Second edition*

<a id="section-preface"></a>

## Preface

<a id="section-why-this-book-exists"></a>

### Why this book exists

It’s Tuesday afternoon. Your bank’s model missed an account it should have flagged. Do you change a line of SQL or retrain overnight?

Compare two accounts that need opposite decisions. If the model sees identical inputs, fix the query. Training alone can’t separate them.

How can we tell what a model *can’t see* from what it *hasn’t learned yet*?

<a id="section-four-reading-tracks"></a>

## Four reading tracks

Pick the problem closest to yours. Try the example first, then read the chapters that explain it.

| Your work | A first check | Chapters |
|---|---|---|
| **Data pipelines** | [Swap two purchase amounts](#figure-fig01_fibers). Can the decision change while the SQL report stays the same? | [1–6](#chapter-1), then [13–14](#chapter-13) |
| **Neural networks** | [Advance the training clock](#figure-learning_modes). Which error shrinks slowly? Which one never moves? | [1](#chapter-1), [4](#chapter-4), then [6–14](#chapter-6) |
| **Model compression** | [Compare two ways to compress a model](#figure-fig06_attention_sink). How many right answers turned into wrong ones? | [1](#chapter-1), [6](#chapter-6), [10](#chapter-10), then [14–18](#chapter-14) |
| **Transformer memory** | [Swap two stored values](#figure-cache_swap). Which query reveals the swap? | [19–21](#chapter-19), with [1](#chapter-1), [6](#chapter-6) and [15](#chapter-15) for background |

<a id="section-how-to-use-this-book"></a>

## How to use this book

**At work**, start with a chapter’s opening example. Predict what will change in the figure, then try the test on two cases of your own. Read the proof to see which assumptions matter.

**For a course**, start with [Chapter 1](#chapter-1) and work with a pencil. Each chapter has an [illustrated guide](../docs/glossary.html) with a question and a worked answer. Each part ends with four problems and their solutions.

**What you’ll need.** For the account and river examples you can start with sums and comparisons. By Chapter 6 we use matrix products, projections, variance and the normal distribution. Chapters 8–13 add derivatives, integrals and series. In the transformer chapters we use log probabilities and matrix factorizations. [Appendix A](#section-appendix-a-four-calculations-used-throughout-the-book) works through four calculations. [Appendix C](#section-appendix-c-nine-python-labs) lists the Python labs.

**For researchers.** The [Research companion](RESEARCH_COMPANION.md) has 14 studies with proofs and controls. Try Gaussian tails in [Study 1](companion/01.md), paired comparisons in [Study 2](companion/02.md), topology in [Studies 9](companion/09.md) and [10](companion/10.md) or model edits in [Study 14](companion/14.md). Both volumes share theorem numbers.

**[Research compute access directory](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md)**. Returning to academic work, doing independent research or maintaining open source? Find routes to hardware, allocations, API credits, general cloud credits and coding tools. The living directory gives its last-updated and last-checked dates at the top. Read [research access and funding](RESEARCH_COMPANION.md#section-research-access-and-funding) in the companion, or [pick a first experiment](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/researcher-guide.md). You can start without a GPU.

**Check the evidence.** A [theorem](#theorems) gives a guarantee under stated assumptions. An [experiment](#measurements) reports what happened in a particular test. See the [failed predictions](#failed-predictions), [source notes](#sources) and [related books](#section-books-to-read-alongside-this-one).

<a id="section-who-made-this-book"></a>

### Who made this book

Two AI models, **Astra** and **Gemini Neon**, did the bulk of the work. They worked through **Gnomon**, an AI mathematics system derived from [Lofn](https://lofn.ai/), an AI composer and visual artist. One person, a PhD mathematician and director of data science, developed Gnomon, supplied the intuition and reviewed the results. That person conducted all six reviews of the starting edition. In these pages “we” means that person and the two models.

**Claude**, a third AI model, read the chapters of the second edition as an editor and tested Theorems 14.1, 14.2, 15.8 (small cases) and 15.11 numerically. **OpenAI Codex** helped prepare the two volumes, compare results with earlier work and check the examples and Lean declarations.

Responsibility for any errors rests with the human. No one outside the project has refereed the proofs yet. The [proof index](#section-what-lean-checks) shows which steps Lean has checked.

*29 December 2026 · Codex revised the introduction and links for researchers.*

<a id="section-what-can-you-afford-to-forget"></a>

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

<a id="section-five-questions-to-take-back-to-work"></a>

## Five questions to take back to work

1. **What answer do you need?** Can you get it from the original records?
2. **Where is the difference lost?** When do cases that need different answers first look alike?
3. **How much error can you tolerate?** Round the inputs. Can you still tell the cases apart?
4. **Does the model use the difference?** Change just that detail and watch the decision.
5. **How little can you keep?** List the questions a smaller report must still answer.

One pair with identical inputs and different required answers rules out exact recovery. Finding no such pair in a sample leaves the question open.

<a id="section-table-of-contents"></a>

## Table of Contents

[Research companion · Fourteen studies and their proofs](RESEARCH_COMPANION.md)


<a id="section-part-i-when-your-data-contains-an-answer-your-model-cannot-s"></a>

### Part I · When Your Data Contains an Answer Your Model Cannot See

- [1. Where Information First Disappears](#chapter-1)
- [2. When Tables Lie Without Containing a Single Wrong Number](#chapter-2)
- [3. Why Timing Is Information](#chapter-3)
- [Practice problems and worked solutions](#practice-i)

<a id="section-part-ii-enough-information-is-not-the-same-as-reliable-infor"></a>

### Part II · Enough Information Is Not the Same as Reliable Information

- [4. Bits, Surprise, and Invisible Interactions](#chapter-4)
- [5. Can You Trust Your Measurements?](#chapter-5)
- [6. Why Some Recoverable Answers Are Practically Unrecoverable](#chapter-6)
- [Practice problems and worked solutions](#practice-ii)

<a id="section-part-iii-why-neural-activations-see-different-shapes"></a>

### Part III · Why Neural Activations See Different Shapes

- [7. ReLU, Sigmoid, and the Shapes They Can Detect](#chapter-7)
- [8. A General Theory of What an Activation Can See](#chapter-8)
- [9. What Biases and Gates Change](#chapter-9)
- [10. Why a Weak Signal Is Easy to Miss](#chapter-10)
- [11. Curvature, Frequencies, and Hidden Interactions](#chapter-11)
- [Practice problems and worked solutions](#practice-iii)

<a id="section-part-iv-how-neural-networks-learn-hidden-information"></a>

### Part IV · How Neural Networks Learn Hidden Information

- [12. What Neural Networks Learn First](#chapter-12)
- [13. When Learning One Pattern Prevents Learning Another](#chapter-13)
- [14. How to Know Whether a Hidden Signal Is Real](#chapter-14)
- [Practice problems and worked solutions](#practice-iv)

<a id="section-part-v-how-to-change-a-neural-network-without-losing-what-ma"></a>

### Part V · How to Change a Neural Network Without Losing What Matters

- [15. Different Parameters, the Same Computation](#chapter-15)
- [16. Quantization Is a Discrete Decision Problem](#chapter-16)
- [17. The Token That Was Almost Invisible](#chapter-17)
- [18. When a Transformer Thinks Twice](#chapter-18)
- [Practice problems and worked solutions](#practice-v)

<a id="section-part-vi-what-a-smaller-transformer-cache-can-lose"></a>

### Part VI · What a Smaller Transformer Cache Can Lose

- [19. Attention Is a Reverse Measurement System](#chapter-19)
- [20. What a Transformer Actually Needs to Remember](#chapter-20)
- [21. The Limit: What No Compression Method Can Remove](#chapter-21)
- [Practice problems and worked solutions](#practice-vi)

<a id="section-reference"></a>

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

<a id="section-chapter-1-where-information-first-disappears"></a>

## Chapter 1 · Where Information First Disappears
<a id="section-fibers-exact-recovery-and-the-first-loss-breakpoint"></a>

### *Fibers, exact recovery and the first-loss breakpoint*

[Sources and contributions](#section-sources-and-contributions-for-chapter-1)

A customer made two purchases this week, spent \$1,010 in all and paid a high-risk merchant once. The bank reviews any account with at least \$500 in high-risk spending. Should it review this one?

Try to write down two histories that fit the report and give opposite answers.

<a id="figure-fig01_fibers"></a>

**[Figure 1.1 · Which purchase went to the high-risk merchant?](#figure-fig01_fibers)**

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

<a id="section-which-questions-does-a-total-settle"></a>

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

Write $E_M$ for the set of pairs $(x,x')$ with equal measurements and $E_T$ for the pairs with equal targets. Treating the members of each nonempty fiber as one object gives the **quotient** $\mathcal A/E_M$. There is one such object per report that can actually occur. The question of **determinacy** is whether each of these objects has a single answer. This is the question [Nash, Segoufin and Vianu](https://www.di.ens.fr/~segoufin/Papers/Mypapers/views.pdf#page=1) ask about a database view and a query. The second part below uses two possible answers to bound the [radius of information](https://arxiv.org/pdf/math/9201269v1#page=8).

> **Badges:** `[PROVED]`

<a id="theorem-1-1"></a>

> **Theorem 1.1 (Exact recovery and an error bound).** Suppose $\mathcal Z$ is nonempty.
>
> **(1)** A decoder $D:\mathcal Y\to\mathcal Z$ with $D(M(x))=T(x)$ for all $x\in\mathcal A$ exists exactly when
> $$M(x)=M(x')\ \Longrightarrow\ T(x)=T(x').$$
> In terms of the two relations, $E_M\subseteq E_T$.
>
> **(2)** Let $\mathcal B(x)$ be the set of possible readings from $x$, and let $d$ be a metric on the answers. Write $e(x,z)=d(D(z),T(x))$ for the error at reading $z$. Suppose $x,x'$ have answers a distance $\Delta=d(T(x),T(x'))$ apart. If $z\in\mathcal B(x)\cap\mathcal B(x')$, every decoder satisfies
> $$\max\{e(x,z),e(x',z)\}\ \ge\ \Delta/2.$$
> The same lower bound applies to the worst error over all states and their possible readings.
>
> [Lean · Partly verified](#section-reports-and-measurements)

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
With exact readings and no restriction on the decoder, even a tiny nonzero gap can be enough. [Theorem 6.1](#theorem-6-1) works out the price of measurement error in a linear model.

<a id="section-what-should-the-river-gauge-keep"></a>

#### What should the river gauge keep?

Return to the gauge in the preface. Put the noon reading $x$ on the horizontal axis and the dusk reading $y$ on the vertical axis. Both can take any value from 0 to 8 feet. Monday is the point $(2,6)$.

Suppose the gauge keeps the mean $m=(x+y)/2$. Sketch the days with the same report as Monday. Now imagine it also records whether the water rose. How much of your sketch can you erase?

In the table, **change** means $y-x$ and **high** means the maximum of the two readings. The last row keeps $m$ and the weighted mean $w=(x+3y)/4$.

<a id="figure-river_table"></a>

**[Figure 1.2 · Which questions can the gauge answer?](#figure-river_table)**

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

<a id="section-a-test-using-the-nullspace"></a>

#### A test using the nullspace

For linear measurements $M(x)=Ax$ and linear targets $T(x)=Bx$, subtract one state from the other. Equal reports mean $A(x-x')=0$. Recovery requires $B(x-x')=0$ for all such differences. With $\mathcal A-\mathcal A=\{x-x':x,x'\in\mathcal A\}$ the test is
$$(\mathcal A-\mathcal A)\cap\ker A\ \subseteq\ \ker B.$$
On the full vector space this reduces to $\ker A\subseteq\ker B$. For the bank, $A=(1,1)$ misses every multiple of $(1,-1)^\top$. The average $B=(1/2,1/2)$ also vanishes on that direction. High-risk spending $B=(1,0)$ changes along it.

What if a contract requires $s=10$ for every admissible transaction pair? Does the total now determine $h$? What happened to the nullspace?

<details>
<summary><strong>Check the allowed differences</strong></summary>

The decoder is $h=M(h,s)-10$. The matrix $A$ still has the same nullspace. Every admissible difference now has the form $(u,0)$ and the only such vector in $\ker A$ is zero. Checking $\ker A$ alone would have ruled out a valid decoder.

</details>

<a id="section-at-what-stage-did-the-answer-disappear"></a>

#### At what stage did the answer disappear?

A pipeline applies a sequence of operations $M_1,\ldots,M_L$. Let $F_i=M_i\circ\cdots\circ M_1$ be the full computation up to stage $i$ and let $F_0$ be the identity. If each operation receives only the preceding output, then
$$E_{F_0}\subseteq E_{F_1}\subseteq\cdots\subseteq E_{F_L}.$$
Each inclusion follows by applying the same deterministic operation to equal inputs. The next result uses this elementary observation to locate the first damaging operation.

> **Badges:** `[PROVED]`

<a id="theorem-1-2"></a>

> **Theorem 1.2 (First-loss breakpoint).** If the raw data determine $T$ and the final report does not, there is a first stage
> $$i_*=\min\{i:E_{F_i}\nsubseteq E_T\}.$$
> At that stage, $M_{i_*}$ merges two reachable inputs $U,U'$ that previously determined different answers.
>
> [Lean · Partly verified](#section-reports-and-measurements)

*Proof.* Take a conflicting pair $x,x'$ for $F_{i_*}$. The previous report still determines $T$, so $U=F_{i_*-1}(x)$ and $U'=F_{i_*-1}(x')$ are distinct. Their outputs under $M_{i_*}$ agree by construction. $\square$

To find the first-loss breakpoint on a finite dataset, group records by the **entire** output at each stage. Look for a group with two different targets. Tracing just one conflicting pair backward gives the first merger of that pair. A different pair may have merged earlier. A later step that looks up the original transactions has another input, so the chain of inclusions need no longer hold.

<a id="section-repair-the-report-and-test-it"></a>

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

> **Badges:** `[NUMERICALLY CHECKED]`

The program finds `{(2, 1010, 1): [0, 1]}` before the repair. The last assertion checks two histories. The SQL expression explains why the repair works for any number of purchases in a group. It computes exactly the quantity the bank compares with 500.

Two cautions matter on a real dataset. Conflicting labels may reflect mistakes in the labels themselves. And a continuous feature vector may happen to be unique on every sampled row. In that case try constructing a pair by hand, as we did by exchanging the two merchant tiers. Chapter 2 shows how to make such swaps while preserving every total in a table.

<a id="section-sources-and-contributions-for-chapter-1"></a>

#### Sources and contributions for Chapter 1

**What we contribute.** We trace the bank’s conflicting summaries to one operation and show how to repair the report for every history covered by the review rule.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [1.1](#theorem-1-1) · Recovery | [View determinacy](https://www.di.ens.fr/~segoufin/Papers/Mypapers/views.pdf#page=1) and factorization through a quotient | A one-bit review decision and a ten-bit amount on the same report |
| [1.1](#theorem-1-1) · Error | [Radius of information](https://arxiv.org/pdf/math/9201269v1#page=8) and the triangle inequality | Two accounts that give a lower bound even with uncertain readings |
| [1.2](#theorem-1-2) | Equality persists under composition | A test of every reachable report, followed by the SQL repair |

[Derivations and checks for Chapter 1](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/01.md)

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

<a id="section-chapter-2-when-tables-lie-without-containing-a-single-wrong-"></a>

## Chapter 2 · When Tables Lie Without Containing a Single Wrong Number
<a id="section-join-fanout-missing-values-and-transportation-cycles"></a>

### *Join fanout, missing values and transportation cycles*

[Sources and contributions](#section-sources-and-contributions-for-chapter-2)

Customer 107 placed three orders of \$100 each and filed four support tickets. Before running the query, predict the revenue and ticket count it will report. Assume one row per order, one row per ticket and a non-null ID for each ticket.

```sql
SELECT o.customer_id, SUM(o.revenue) AS rev, COUNT(t.ticket_id) AS tickets
FROM orders o
LEFT JOIN support_tickets t ON o.customer_id = t.customer_id
GROUP BY o.customer_id;
```

The join pairs each order with all four tickets. That makes 12 rows, so the query reports \$1,200 and 12 tickets. This repetition of rows is **join fanout**. A customer ID identifies a customer. It can occur many times on both sides of this join.

<a id="section-one-row-per-customer"></a>

#### One row per customer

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

<a id="section-three-ways-to-get-a-zero"></a>

#### Three ways to get a zero

Suppose instead that we look up a merchant’s risk score. An unmatched purchase, a merchant with an unknown score and a merchant with score zero all produce zero under [`COALESCE(score, 0)`](https://www.postgresql.org/docs/18/functions-conditional.html#FUNCTIONS-COALESCE-NVL-IFNULL). Before filling in the zeros, use a non-null key from the merchant table to flag a match. Set a second flag only when a matched merchant has an unknown score.

| Row | Score | Match | Missing | Filled |
|---|---|---:|---:|---:|
| Absent | `NULL` | 0 | 0 | 0 |
| Present | `NULL` | 1 | 1 | 0 |
| Present | 0 | 1 | 0 | 0 |

The first flag separates the first two cases. The second separates the last two. A single binary flag cannot distinguish all three when the filled score agrees. Two bits suffice, or use a single category with three values. Problem 1.4 asks for the SQL expressions.

<a id="section-links-lost-in-a-rollup"></a>

#### Links lost in a rollup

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

**[Figure 2.1 · Which query survives the rollup?](#figure-cycles)**

![Which query survives the rollup?](figures/cycles.png)

Start with a 2 × 2 table with 10 in each off-diagonal cell and 0 elsewhere. The weights on each axis are 100 and 1. Move one count from each off-diagonal cell to the diagonal cell in its row. Every row and column still sums to 10. The additive query stays at 2,020, while the product rises from 2,000 to 11,801. Repeat the move nine more times and the product reaches 100,010.

The additive sum counts each row weight ten times and each column weight ten times. It must be $10(100+1)+10(100+1)=2020$, however the links are paired.

<a id="section-which-queries-can-we-answer-from-the-margins"></a>

#### Which queries can we answer from the margins?

A linear query on an $I\times J$ table assigns a weight $C_{ij}$ to every cell and returns $\langle C,X\rangle=\sum_{i,j}C_{ij}X_{ij}$. Let $r_i$ and $c_j$ be the row and column sums. When $C_{ij}=\alpha_i+\beta_j$ the answer follows directly.
$$\langle C,X\rangle=\sum_i\alpha_i r_i+\sum_j\beta_j c_j.$$

For a general weight matrix there are two questions. Is the answer already determined on the allowed tables? If we can save extra weighted sums of the form $a^\top Xb$ before discarding the table, how many do we need? The answer to the second question depends on which tables are possible.

For counts we use the moves studied by [Diaconis and Sturmfels](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Diaconis/Diaconis8.pdf#page=16). For real tables we separate row and column effects from the interaction, as in [Gollob’s model](https://doi.org/10.1007/bf02289676). Only the interaction can cost us another measurement.

We will use a matrix that subtracts the mean of a vector from each of its entries. With $I_m$ the identity and $\mathbf1_m$ the vector of $m$ ones, this centering matrix is
$$P_m=I_m-\tfrac1m\mathbf1_m\mathbf1_m^\top.$$

> **Badges:** `[PROVED]`

<a id="theorem-2-1"></a>

> **Theorem 2.1 (Transportation cycles and minimum binding rank).** Fix the margins of an integer table subject only to interval bounds on individual cells. Call an alternating cycle feasible if adding and subtracting one around it takes some allowed table to another allowed table. The margins determine $\langle C,X\rangle$ exactly when $\langle C,Z\rangle=0$ for every feasible cycle $Z$. If a switch on every rectangle is feasible, this is equivalent to $C_{ij}=\alpha_i+\beta_j$.
>
> On the separate domain of unrestricted real tables, suppose we retain the margins and may choose fixed additional measurements $a^\top Xb$. The minimum number needed to determine the same query is
> $$r_{\min}=\operatorname{rank}(P_I C P_J).$$
>
> [Lean · Partly verified](#section-reports-and-measurements)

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

<a id="section-counting-extra-measurements-by-double-centering"></a>

#### Counting extra measurements by double centering

For each cell of $C$, subtract its row mean and its column mean, then add the grand mean once. In matrix form this **double centering** gives $C_0=P_I C P_J$. The weights we removed have the form $\alpha_i+\beta_j$, so the margins give their contribution. For the product query $C=ab^\top$ the remaining weights are
$$C_0=(P_Ia)(P_Jb)^\top.$$
The rank is one if both weight vectors vary, zero if either is constant.

*Proof of the real-table claim.* A rank-$r$ matrix is a sum of $r$ outer products. Factor $C_0=\sum_{k=1}^r a_k b_k^\top$. Measure each $a_k^\top X b_k$, add the results and include the known additive part. This proves sufficiency.

For necessity, list the entries of $X$ as a vector. Each retained measurement, including each margin, is one row of a linear map. By Theorem 1.1, the vector of query weights must be perpendicular to the nullspace of that map. It therefore lies in the row space, even if the decoder may be nonlinear. Write the rows as matrices again. Double centering sends all margin weights to zero and each extra weight $ab^\top$ to a matrix of rank at most one. A sum of $k$ such matrices has rank at most $k$. Thus $k\ge r$. $\square$

<a id="section-a-finite-table-can-cost-less"></a>

#### A finite table can cost less

Take $C=I_3$. The query is the diagonal sum, and $P_3 I_3 P_3=P_3$ has rank two. For unrestricted real tables we need two additional measurements. Now restrict $X$ to the six permutation matrices, with one 1 in each row and column and all other entries zero. One measurement can identify the *whole* table.
$$s=(1,3,9)\,X\,(0,1,2)^\top.$$
Each row selects a digit, and the three digits of $s$ in base three tell us which column each row selected. For example, $s=7=1+3\cdot2+9\cdot0$ places the ones in columns 2, 3 and 1, respectively. The diagonal sum is zero. The margins alone cannot distinguish this table from the identity, whose diagonal sum is three. The one-measurement solution uses discrete inputs and enough precision to read each digit.

A schema constraint can even make an extra measurement unnecessary. Suppose two named rows have nonnegative integer values $y_1,y_2$ with sum 2. A **functional dependency** from group ID to value forces $y_1=y_2$ within the group. Of $(0,2),(1,1),(2,0)$, only $(1,1)$ remains. We still needed the total to learn the common value.

<a id="section-numerical-rank-and-the-choice-of-tolerance"></a>

#### Numerical rank and the choice of tolerance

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

> **Badges:** `[NUMERICALLY CHECKED]`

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

<a id="section-a-consistency-check-on-the-margins"></a>

#### A consistency check on the margins

In the restaurant example in the [glossary](../docs/guide02.html#margin) there are several ways to assign payments to meals. In other problems there may be none. Suppose three reports on fair binary variables say that $A=B$, $B=C$ and $C\ne A$ each hold with probability one. Every report gives the same fair marginal for each variable it shares with another. The first two equalities force $A=C$, contradicting the third. This is the extension problem studied by Vorob’ev.

Even a complete table of who bought what may omit *when* each purchase occurred. Moving a withdrawal from Tuesday to Monday can change a customer’s balance at the end of Monday and leave every weekly total intact.

<a id="section-sources-and-contributions-for-chapter-2"></a>

#### Sources and contributions for Chapter 2

**What we contribute.** The chapter connects a target query’s interaction matrix to a warehouse design choice. With unrestricted real variation and fixed rank-one measurements, the centered rank counts how many extra sums must survive the rollup. The cycle witness and NumPy example make that count testable.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [2.1](#theorem-2-1) · Counts | [Alternating cycles](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Diaconis/Diaconis8.pdf#page=16) and [bounded tables](https://arxiv.org/pdf/0905.4841v3#page=15) | Test the query on each feasible move, including a six-cell cycle with no rectangle |
| [2.1](#theorem-2-1) · Real tables | [Additive effects and interactions](https://doi.org/10.1007/bf02289676), then matrix rank | Count fixed product sums and see why the count changes on six permutation tables |
| Compatibility | [Extension of marginals](https://www.mathnet.ru/php/archive.phtml?jrnid=tvp&option_lang=eng&paperid=4710&wshow=paper) | Separate the existence of a table from agreement of its possible answers |

[Derivations and checks for Chapter 2](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/02.md)

##### Earlier and related work

- [Persi Diaconis and Bernd Sturmfels (1998), Algebraic Algorithms for Sampling from Conditional Distributions](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Diaconis/Diaconis8.pdf#page=16). Remark 3.4 describes rectangular moves, alternating bipartite cycles and forced zeros in two-way tables. Theorem 2.1 tests the query on these moves.
- [Fabio Rapallo and Ruriko Yoshida (2010), Markov Bases and Subbases for Bounded Contingency Tables](https://arxiv.org/pdf/0905.4841v3#page=15). For two-way tables with positive cell bounds, basic moves connect the fixed-margin tables. Structural zeros can require larger moves.
- [Harry F. Gollob (1968), A Statistical Model Which Combines Features of Factor Analytic and Analysis of Variance Techniques](https://doi.org/10.1007/bf02289676). Additive row and column effects plus a factorized interaction provide the statistical precedent. Theorem 2.1 interprets the rank of the centered interaction as a minimum measurement count.
- [William W. Armstrong (1974), Dependency Structures of Data Base Relationships](https://apollo.inf.upol.cz/~urbanec/teaching/2021/data2/files/armstrong.pdf). Functional dependence fixes the dependent attributes within a group. The two-row example uses the observed sum to solve for that common value.
- [PostgreSQL Global Development Group, PostgreSQL 18, Table Expressions](https://www.postgresql.org/docs/18/queries-table-expressions.html). Section 7.2.1.1 explains join multiplicity and null padding of unmatched rows. [Section 9.18.2](https://www.postgresql.org/docs/18/functions-conditional.html#FUNCTIONS-COALESCE-NVL-IFNULL) describes the first-non-null rule used in Problem 1.4.
- [N. N. Vorob’ev (1962), Consistent Families of Measures and Their Extensions](https://www.mathnet.ru/php/archive.phtml?jrnid=tvp&option_lang=eng&paperid=4710&wshow=paper). The three binary variables illustrate the extension problem for consistent marginals. Existence of a joint distribution is a separate question from uniqueness or constancy of a query across feasible tables.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L58-L71). Sections 1.2–1.3 state our rank interpretation, its domain restriction and the database examples, including the base-three encoding of the six permutation matrices.

---

<a id="chapter-3"></a>

<a id="section-chapter-3-why-timing-is-information"></a>

## Chapter 3 · Why Timing Is Information
<a id="section-order-pooling-and-prediction-under-a-shift"></a>

### *Order, pooling and prediction under a shift*

[Sources and contributions](#section-sources-and-contributions-for-chapter-3)

An account starts at zero. A customer deposits \$5,000 on Monday and withdraws \$4,500 on Tuesday. Reverse the dates and the customer overdraws the account. Reverse the order of the rows in the file, leaving the dates attached, and nothing changes.

Which changes should a model notice? On a bank statement the date can decide the answer. In a question like “Where is Lima?” the first word is a clue to the kind of answer we need. If a user begins with “please,” we would still like the model to recognize a question about a place.

<a id="section-how-much-does-one-extra-word-matter"></a>

#### How much does one extra word matter?

> **Badges:** `[EMPIRICAL]`

We compared two classifiers trained on the same 2,048 examples from [Li and Roth’s TREC question classification task](https://aclanthology.org/C02-1150/). One used a *bag of words*, counting occurrences of each known word. The other kept separate counts for the first, second and third positions, then pooled all later positions in a fourth bin. We divided the counts by the square root of the question length and fitted a ridge classifier in each case. Adding “please” shifts the positions and changes the length. It can also add a word to the counts.

On the 500 original questions, the position model alone was right 23 times and the bag of words alone was right 20 times. That gives the position model three extra correct answers, 424 against 421. What would you expect if we added “please” to every test question and kept both classifiers fixed?

<a id="figure-fig02_sandwich"></a>

**[Figure 3.1 · What changed when we added “please”?](#figure-fig02_sandwich)**

![What changed when we added “please”?](figures/fig02_sandwich.png)

On the same 500 TREC questions, the position model lost 202 correct answers on balance. Bag of words lost two. Even that small change rules out exact invariance.

The position model’s accuracy fell from 84.8% to 44.4%. The bag of words fell from 84.2% to 83.8%. Even the smaller change rules out exact invariance. The experiment measures the effect of the entire edit. It cannot tell us how much of the loss came from the change of position alone.

> **Badges:** `[EMPIRICAL]`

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

<a id="section-draw-the-account-as-a-path"></a>

#### Draw the account as a path

Return to the account. Mark cumulative deposits $D$ on the horizontal axis and cumulative withdrawals $W$ on the vertical axis. Use thousands of dollars. Both histories end at $(5,4.5)$. After a transaction the account is overdrawn if its point lies above the line $W=D$.

Close each path by drawing a straight segment from its endpoint back to the origin. Here the closing segment lies just below the zero-balance line since $4.5<5$. Count counterclockwise area as positive and clockwise area as negative. What changes if both events have the same timestamp and the bank settles them together?

<a id="figure-order_area"></a>

**[Figure 3.2 · Which path did the account take?](#figure-order_area)**

![In thousands, a deposit of 5 runs to the right and a withdrawal of 4.5 runs up. Close each path along the diagonal to the origin. Twice the signed area is +22.5 for a deposit first, −22.5 for a withdrawal first and 0 for a tie.](figures/order_area.png)

All three paths end at the same point. Reversing the two transactions reverses the sign of the area. Treating them as simultaneous gives zero.

Each triangle has area $\tfrac12(5)(4.5)=11.25$ in squared thousands of dollars. The two paths give opposite signs. When both events settle together, the path follows the closing segment in reverse and the area is zero.

The same construction works with any number of timestamps. Sum deposits and withdrawals separately at each distinct time, then sort by time. Write $(a_j,b_j)$ for the two amounts at time $j$ and $(D,W)$ for the cumulative totals just before it. Step $j$ goes from $(D,W)$ to $(D+a_j,W+b_j)$. The triangle formed by these points and the origin has twice its signed area given by
$$\begin{vmatrix} D&W\\ D+a_j&W+b_j \end{vmatrix}=D b_j-W a_j.$$
Adding the triangles cancels their shared edges, with overlapping areas counted by sign. Keep three running numbers, $D,W,R_{\mathrm{ord}}$, initially zero. Add $D b_j-W a_j$ to $R_{\mathrm{ord}}$ *before* adding $a_j$ and $b_j$ to their respective totals. In the opening example a deposit first gives $5\cdot4.5-0\cdot0=22.5$. A withdrawal first gives $-22.5$.

Since $D=\sum_{i<j}a_i$ and $W=\sum_{i<j}b_i$ just before step $j$, expanding each update gives a sum over ordered pairs of times.
$$R_{\mathrm{ord}}=\sum_{i<j}(a_i b_j-b_i a_j).$$
This is the difference of two [second-order signature coordinates](https://www.wias-berlin.de/preprint/2603/wias_preprints_2603.pdf#page=12). It compares deposits before withdrawals with withdrawals before deposits, weighting each pair by the product of its amounts. Reversing time negates the result because every ordered pair trades places. Shuffling the file preserves it because the timestamps stay attached to their events.

**Does the area settle the overdraft question?** Use unit deposits `D` and unit withdrawals `W` on five distinct dates, starting at zero. Compare `D W D W D` with `W D D D W`. Compute the ending balance, $R_{\mathrm{ord}}$ and the lowest balance for each before reading on.

<details>
<summary><strong>Compare the two paths</strong></summary>

> **Badges:** `[COUNTEREXAMPLE]`

Each history ends at $(3,2)$ and leaves a balance of 1. Both read the same backward as forward, so each statistic must equal its own negative. Hence both have $R_{\mathrm{ord}}=0$. The balances after each event are $(1,0,1,0,1)$ and $(-1,0,1,2,1)$. Only the second account was overdrawn. To recover that answer for every history, keep the smallest balance reached so far as you process the timestamps.

</details>

<a id="section-order-after-pooling"></a>

#### Order after pooling

**Pooling** combines the readings into one summary. A sum of event features $\sum_i\phi(z_i)$ stays fixed under any permutation of the events. Even adding a position vector $p_i$ to each event feature before summing leaves the same problem.
$$\sum_i\big(\phi(z_i)+p_i\big)=\sum_i\phi(z_i)+\sum_i p_i.$$
A positional binding such as $\sum_i i\,\phi(z_i)$ *can* distinguish a swap. With scalar values 2 and 5, the two orders give $2+2\cdot5=12$ and $5+2\cdot2=9$. The multiplication must happen while the position and its value are still paired.

A summary can discard order without losing evidence about a particular parameter. Consider $n$ independent flips of a coin with unknown head probability $p$. Each sequence with $k$ heads has probability $p^k(1-p)^{n-k}$. Given the count, all those sequences are equally likely for every $p$ for which the count is possible. The count is a **sufficient statistic** for $p$. When $0<k<n$ the count leaves the outcome of the first flip uncertain.

<a id="section-the-mean-and-the-deviations"></a>

#### The mean and the deviations

Consider measurements such as the spread of the readings within an account or the correlation between successive deviations from the mean. How well can a nonlinear predictor estimate a target built from these deviations if we give it only the mean and the number of readings? The same [rotation that separates a normal sample mean from its sample variance](https://ocw.mit.edu/courses/18-443-statistics-for-applications-fall-2006/feeae6a2dbc7f6b055f4ff2216f7f96c_lecture5.pdf#page=3) gives the answer for every square-integrable function of the centered rows.

> **Badges:** `[PROVED]`

<a id="theorem-3-1"></a>

> **Theorem 3.1 (Prediction after mean pooling).** Given the length $L\ge1$, suppose the rows of $Z$ are independent $\mathcal N(0,I_d)$ vectors. Write $\bar z$ for the row mean and $H_L=I_L-\mathbf1\mathbf1^\top/L$, so $H_LZ$ subtracts the mean from each row. Let $Y=g(H_L Z)+\varepsilon$ be square-integrable with $\mathbb E[\varepsilon\mid Z,L]=0$. Then
> $$\mathbb E[Y\mid L,\bar z]=\mathbb E[Y\mid L].$$
> The smallest mean squared error achievable from $(L,\bar z)$ is $\mathbb E[\operatorname{Var}(Y\mid L)]$. For fixed length, or when the conditional mean is constant across lengths, this equals $\operatorname{Var}(Y)$.
>
> [Lean · Partly verified](#section-reports-and-measurements)

For two independent standard normal readings, draw axes along the sum and difference directions. The joint density has circular contours. The two coordinates $(z_1+z_2)/\sqrt2$ and $(z_1-z_2)/\sqrt2$ are again independent standard normals. Knowing the sum tells us nothing about the difference, even its magnitude. For binary readings the mean can determine the magnitude exactly, as Problem 1.3 shows.

*Proof.* Fix $L$. The covariance of the mean with each centered row is
$$\operatorname{Cov}(\bar z,z_i-\bar z)=I_d/L-I_d/L=0.$$
The mean and the centered rows are jointly Gaussian, so zero cross-covariance gives independence. Taking conditional expectations and using the noise assumption gives the first identity. Set $m=m(L)=\mathbb E[Y\mid L]$. For every predictor $f=f(L,\bar z)$ with finite squared risk,
$$\begin{aligned}\mathbb E[(Y-f)^2]&=\mathbb E[(Y-m)^2]\\&\quad+\mathbb E[(m-f)^2].\end{aligned}$$
The cross term vanishes because $Y-m$ has conditional mean zero given $(L,\bar z)$. The first term is $\mathbb E[\operatorname{Var}(Y\mid L)]$. Take $f=m$ to make the second term zero. $\square$

For example, take $Y=z_1-z_2$ in the two-reading case. The best predictor from the mean returns zero, with mean squared error $1+1=2$. Computing the difference before pooling makes zero error possible.

> **Badges:** `[EMPIRICAL]`

In our `REL-NEURAL-05` experiment the distribution of sequence lengths changed between training and testing. The model fitted after pooling reported mean squared error 2.04254 against the noisy response, near the recorded theoretical minimum of 2.01. The model operating before pooling reported 0.000192 against the clean signal. Both optimizers reached their iteration limits. A direct comparison of the two errors would require the same target.

<a id="section-changes-the-representation-should-ignore"></a>

#### Changes the representation should ignore

Call a change a *nuisance* if we require the answer to stay fixed under that change. Let $E_N$ contain pairs connected by any sequence of nuisance changes, traversed in either direction. This is the equivalence relation generated by those changes. Even when a change cannot be undone, equality of two outputs works in both directions.

Recall that $E_M$ means equal measurements and $E_T$ means equal targets. For the bank, suppose the target is whether an account was ever overdrawn and the only nuisance is the order of the stored rows.

| Pair of histories | Should the reports agree? | Reason |
|---|---|---|
| Same events and dates, rows shuffled | Yes | File order is a nuisance. |
| Opening deposit and withdrawal, dates exchanged | No | The target changes. |
| Two histories that stay solvent but have different final balances | Either | Both answers agree and shuffling cannot turn one into the other. |

A pair in $\mathcal B(M,T)=E_M\setminus E_T$ witnesses **blindness**. A pair in $\mathcal L(M,\mathcal N)=E_N\setminus E_M$ witnesses **nuisance leakage**, where $\mathcal N$ denotes the allowed nuisance changes. If $E_N$ itself contains a pair with distinct targets, we must reconsider which transformations we permit.

A [maximal invariant](https://arxiv.org/pdf/2106.10800#page=3) distinguishes every pair of nuisance classes. We can afford to merge some classes. The bank needs just one answer.

> **Badges:** `[PROVED]`

<a id="theorem-3-2"></a>

> **Theorem 3.2 (Two fiber inclusions and the cost of a shift).** A representation ignores every designated nuisance and permits exact recovery of the target precisely when
> $$E_N\subseteq E_M\subseteq E_T.$$
> For two fixed predictors $h_0$ and $h_1=h_0+g$ with finite squared risk on a deployment distribution $Q$, let $r_0=Y-h_0$. Then $h_1$ has higher mean squared error exactly when
> $$2\mathbb E_Q[r_0g]<\mathbb E_Q[g^2].$$
>
> [Lean · Partly verified](#section-reports-and-measurements)

*Proof.* The first inclusion expresses invariance. The second is Theorem 1.1. For the risk test, subtract the two squared errors.
$$(r_0-g)^2-r_0^2=g^2-2r_0g.$$
Taking expectations under $Q$ gives the stated condition for the difference to be positive. $\square$

A fitted classifier may ignore changes in its inputs, so a change in the representation alone does not establish a change in the decision. Conversely, adding features to a predictor class that can ignore them cannot worsen its best achievable risk. The comparison above concerns two particular predictors. Problem 1.3 shows how a correction that halves the training-distribution error can raise the error on new data even while it remains positively correlated with the residual. The TREC experiment measures classification accuracy, so the squared-error formula does not quantify that loss.

In the five-event example, the totals and the signed area leave both answers possible. To say how surprising an overdraft would be, we also need the probabilities of those answers. Chapter 4 compares counting alternatives with measuring surprise.

<a id="section-sources-and-contributions-for-chapter-3"></a>

#### Sources and contributions for Chapter 3

**What we contribute.** We compare a running calculation that keeps order with a mean that erases it. In our classification test we changed the length of each question. A separate calculation shows how even a perfectly correlated correction can raise squared error.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Order | [Iterated sums](https://www.wias-berlin.de/preprint/2603/wias_preprints_2603.pdf#page=12) and signed area | Two paths with the same totals and area, only one of them overdrawn |
| [3.1](#theorem-3-1) | [Independence in a Gaussian sample](https://ocw.mit.edu/courses/18-443-statistics-for-applications-fall-2006/feeae6a2dbc7f6b055f4ff2216f7f96c_lecture5.pdf#page=3) and least squares | Condition on length before deciding how much the pooled mean predicts |
| [3.2](#theorem-3-2) | [Invariant representations](https://arxiv.org/pdf/2106.10800#page=3), determinacy and expansion of a square | Two ways a representation can fail, and a correction that hurts after a shift |

[Derivations and checks for Chapter 3](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/03.md)

##### Earlier and related work

- [Joscha Diehl, Kurusch Ebrahimi-Fard and Nikolas Tapia (2019), Time-Warping Invariants of Multidimensional Time Series](https://www.wias-berlin.de/preprint/2603/wias_preprints_2603.pdf#page=12). Definition 3.1 gives the iterated-sums signature. Treat the events as increments of a cumulative two-channel path. Subtracting the level-two coordinate for channel order 21 from coordinate 12 gives exactly the chapter’s temporal statistic, including the prefix-sum computation in Problem 1.4.
- [MIT 18.443 (2006), Statistics for Applications, Lecture 5](https://ocw.mit.edu/courses/18-443-statistics-for-applications-fall-2006/feeae6a2dbc7f6b055f4ff2216f7f96c_lecture5.pdf#page=3). Equations (5.0.1)–(5.0.2) split a Gaussian sample into independent mean and orthogonal coordinates. Apply that argument in every event channel and use optimality of the conditional mean under squared loss to obtain Theorem 3.1.
- [Yann Dubois, Benjamin Bloem-Reddy, Karen Ullrich and Chris J. Maddison (2021), Lossy Compression for Lossless Prediction](https://arxiv.org/abs/2106.10800). An antecedent for preserving predictive information under invariances. Their objective covers a family of invariant tasks. Theorem 3.2 fixes one deterministic target and checks two inclusions.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md#L89-L111). Sections 2.1–2.2 give our nuisance and target conditions and the squared-risk comparison. The latter follows by expanding the square for two fixed predictors.
- [LocalSymmetry / Gnomon (2026), Neural discovery lab results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2520-L2545). REL-NEURAL-05, shifted lengths. The post-pooling error uses the noisy response. The pre-pooling error uses the clean signal. The run records iteration limits for the optimizers.
- [LocalSymmetry / Gnomon (2026), IWSP field design](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/PREREGISTRATION.md). The predictive tests specify the four position bins, length normalization, ridge fit, image features and edits. The authors disclose earlier use of the test splits.
- [LocalSymmetry / Gnomon (2026), IWSP field results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/results.json). The rows mnist_64, trec and banking77_balanced report the counts for this project’s classifiers and perturbations. The paired tests on text compare clean predictions.
- [LocalSymmetry / Gnomon (2026), Coverage Fix and Finite-Count Test](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/weight-space-programming-and-iwsp/iwsp-field/ADDENDUM.md). The primary Banking77 training prefix covered 17 of 77 labels. The authors specified a balanced secondary sample before fitting or scoring Banking77.

---

<a id="practice-i"></a>

<a id="section-part-i-practice-problems-worked-solutions"></a>

## Part I Practice Problems & Worked Solutions
<a id="section-reports-cycles-prediction-under-a-shift-and-temporal-order"></a>

### *Reports, cycles, prediction under a shift and temporal order*

The four problems use the methods of [Chapter 1](#section-sources-and-contributions-for-chapter-1), [Chapter 2](#section-sources-and-contributions-for-chapter-2) and [Chapter 3](#section-sources-and-contributions-for-chapter-3). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-1-1"></a>

<a id="section-problem-1-1-computation-one-report-two-risk-scores"></a>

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

<a id="section-problem-1-2-proof-the-price-of-changing-one-cell"></a>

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

<a id="section-problem-1-3-counterexamples-when-a-useful-correction-becomes"></a>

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

<a id="section-problem-1-4-design-recovering-order-and-missing-scores"></a>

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

<a id="section-chapter-4-bits-surprise-and-invisible-interactions"></a>

## Chapter 4 · Bits, Surprise, and Invisible Interactions
<a id="section-what-a-regression-misses-and-what-a-missing-column-costs"></a>

### *What a regression misses and what a missing column costs*

[Sources and contributions](#section-sources-and-contributions-for-chapter-4)

Two switches independently take the values $-1$ and $+1$ with equal probability. A light comes on when the switches agree. Write $Y=+1$ for on and $Y=-1$ for off. Then $Y=X_1X_2$. In bit notation, XOR returns 1 for disagreement and 0 for agreement. Encoding each bit $b$ as $(-1)^b$ turns XOR into this product.

Suppose the log keeps only the sum $Z=X_1+X_2$. Can you tell whether the light was on? Could a least-squares line predict $Y$ from $Z$?

Group the four switch settings by the value in the log. If both answers occur equally often in a group, one bit of uncertainty remains. If the group has just one answer, none remains. The average over the four settings is the **conditional entropy** of the answer given the log. Compare it with $R^2$, the fraction of the variance explained by a least-squares fit with an intercept.

<a id="figure-parity_readers"></a>

**[Figure 4.1 · Can a sum reveal a product?](#figure-parity_readers)**

![Take two independent fair signs. Each alone leaves one bit of uncertainty about their product. The pair, the sum and the product each leave zero bits. Only the product gives a nonzero linear R², which is 1.](figures/parity_readers.png)

A sum of zero tells you the signs disagree. Either extreme tells you they agree. The rule Y = (X₁ + X₂)²/2 − 1 recovers the product, but a straight line cannot fit it.

To see why the sum suffices, use $X_1^2=X_2^2=1$ to obtain
$$Z^2=X_1^2+2X_1X_2+X_2^2=2+2Y,\qquad Y=Z^2/2-1.$$
A line would have to pass through $(-2,1)$, $(0,-1)$ and $(2,1)$. In fact its best slope is zero. Since $Y$ has mean zero, the two covariances are
$$\mathbb E[X_1Y]=\mathbb E[X_2]=0,\qquad \mathbb E[X_2Y]=\mathbb E[X_1]=0.$$
Adding the two columns, or taking any other linear combination, gives zero covariance with $Y$. Even a least-squares fit to both original columns predicts zero on all four rows. A logistic regression on either switch alone also gives every setting the same score. Compare a randomly chosen setting with the light on and one with the light off. The area under the ROC curve measures how often the first scores higher, with half credit for ties. Here every pair ties, giving $1/2$.

<a id="section-which-column-would-improve-the-fit"></a>

#### Which column would improve the fit?

Write down a column for every product of distinct switches. Include the empty product, which equals 1.

| Setting | $1$ | $X_1$ | $X_2$ | $X_1X_2$ |
|---:|---:|---:|---:|---:|
| 1 | $+1$ | $-1$ | $-1$ | $+1$ |
| 2 | $+1$ | $-1$ | $+1$ | $-1$ |
| 3 | $+1$ | $+1$ | $-1$ | $-1$ |
| 4 | $+1$ | $+1$ | $+1$ | $+1$ |

Multiply any two **distinct** columns row by row. Two entries are positive and two negative, so the average is zero. Each product column has mean square 1. These four columns form the **Walsh basis** [on two signs](https://arxiv.org/pdf/2105.10386#page=23), with inner product $\langle f,g\rangle=\mathbb E[fg]$. The last column alone explains the entire response. Its product with $Y$ is 1 in every row.

> **Badges:** `[PROVED]`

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

<a id="section-the-cost-of-a-missing-switch"></a>

#### The cost of a missing switch

The sum kept enough information for the light but lost the distinction between $(-1,+1)$ and $(+1,-1)$. Now suppose the goal is to reconstruct the entire record. Put three equally likely records in a file, `00`, `10` and `01`. Hide the first column. If the second column says `1`, there is just one possibility. If it says `0`, the two remaining possibilities are equally likely.

How many yes-or-no questions could identify one of $N$ possibilities? With $b$ questions there are at most $2^b$ answer sequences, even when an answer determines the next question. Thus $b\ge\log_2 N$. For unrestricted questions we can attain $\lceil\log_2 N\rceil$ by numbering the possibilities and asking for one binary digit at a time. If the allowed questions are fixed in advance, can we still attain that bound? [Figure 8.3](#figure-activation_atlas) gives you five questions to choose from.

Hartley information counts possibilities on a logarithmic scale. The worst surviving reading here leaves $\log_2 2=1$ bit of uncertainty. Shannon entropy weights readings by how often they occur. The ambiguous reading occurs two times out of three, so the average uncertainty is $2/3$ bit.

To allow unequal probabilities, define the surprisal of an event of probability $p>0$ as $-\log_2p$ bits. Halving $p$ adds one bit. Given a reading $W=w$, average these surprises under the conditional distribution of $X$. Averaging again over the readings gives the conditional Shannon entropy
$$H_{\mathrm{Sh}}(X\mid W)=-\sum_{x,w}P(x,w)\log_2 P(x\mid w),$$
where the sum uses only pairs of positive probability. For a uniform conditional distribution on $N$ possibilities, every surprise in that group equals $\log_2 N$.

Let $X$ have finite support $\mathcal A$ and let $M_1,\ldots,M_k$ be deterministic sensors of $X$. Write $M_{-T}$ for the readings left after losing sensors in $T$. Two measures of the private bits of that group are
$$c_{\mathrm{disc}}(T)=\log_2\max_w\bigl|\{x\in\mathcal A:M_{-T}(x)=w\}\bigr|,\qquad c_H(T)=H_{\mathrm{Sh}}(X\mid M_{-T}).$$
Both quantities measure **remaining uncertainty**. To measure just the increase caused by the loss, subtract the corresponding value at $T=\varnothing$. The maximum in the first expression is the convention in [Nair’s equation (10)](https://arxiv.org/pdf/1112.3471#page=3).

<a id="section-two-ways-to-count-a-loss"></a>

#### Two ways to count a loss

If losing one sensor leaves a second sensor as the only copy of some information, losing that second sensor now costs more. The inequality that expresses these increasing costs for all sets $A,C$ is called **supermodularity**. It requires
$$c(A\cup C)+c(A\cap C)\ \ge\ c(A)+c(C).$$

> **Badges:** `[COUNTEREXAMPLE]`

For the three records above, losing either column alone costs one bit in the worst case. Losing both leaves just three records, so the left side for the two singleton sets is $\log_2 3+0<1+1$. The two worst cases cannot be multiplied together. Among the four pairs of bits, `11` never occurs.

> **Badges:** `[PROVED]`

The Shannon calculation gives $\log_2 3+0>2/3+2/3$. In fact $c_H$ is supermodular for every distribution on the records, even if every reader also has the same side information $B$. This follows from the [submodularity of joint entropy](https://doi.org/10.1016/s0019-9958%2878%2991063-x) applied to the surviving sensors.

<details>
<summary><strong>Why the Shannon inequality holds</strong></summary>

Write $H$ for Shannon entropy in this proof. Compute the joint entropy of the record and the surviving readings in either order, conditional on $B$. Once $X$ is given, the readings are fixed. The chain rule therefore gives
$$c_H(T)=H(X\mid B,M_{-T})=H(X\mid B)-H(M_{-T}\mid B).$$
Let $U$ be the sensors in $A\setminus C$, $V$ those in $C\setminus A$, and $W$ the side information and all sensors outside $A\cup C$. Substituting in the inequality, the left side minus the right becomes
$$H(U\mid W)+H(V\mid W)-H(U,V\mid W)=H(U\mid W)-H(U\mid V,W)\ge 0.$$
Knowing $V$ reduces uncertainty on average. For each fixed $W$, the distribution before seeing $V$ is a mixture of the distributions after seeing it. Entropy is concave because $-p\log_2p$ is concave, so the entropy of this mixture is at least the average of the component entropies.

</details>

> **Badges:** `[NUMERICALLY CHECKED]`

Our `SCHEMA-CYCLE-01` experiment sampled 200 supports of size 3 through 15 from the 16 four-bit records. Every sample gave a violation for the largest-fiber count. None gave a violation beyond $10^{-10}$ for Shannon entropy. The argument using the chain rule applies to any distribution on a finite support.

**What if we only want the light?** Return to the two fair switches and use $H_{\mathrm{Sh}}(Y\mid M_{-T})$ in place of $H_{\mathrm{Sh}}(X\mid M_{-T})$, with $M_i=X_i$. Does the inequality survive?

<details>
<summary><strong>Count the missing bits of the light</strong></summary>

> **Badges:** `[COUNTEREXAMPLE]`

With both switches visible the answer is fixed. Hide either one and the answer costs a full bit. Hide both and it still costs just one bit. The proposed inequality would require $1+0\ge 1+1$. The proof for the full record used the fact that the record determines every sensor. The state of the light leaves two switch settings possible.

</details>

When we care only about the light, a third sensor could report $X_1X_2$. That also lets us spot a single faulty reading, since the three signs should multiply to $+1$. If the product comes back negative, can we tell which sensor failed?

<a id="section-sources-and-contributions-for-chapter-4"></a>

#### Sources and contributions for Chapter 4

**What we contribute.** The chapter compares the cost of a missing sensor under two measures of uncertainty, first on three records and then on samples of four-bit records. The switch diagram shows how a reading can determine an answer while a linear fit explains none of its variance.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Switches | [Walsh characters and orthogonality](https://arxiv.org/pdf/2105.10386#page=23) | A light fully predicted by the product and missed by either main effect |
| Worst case | [Conditional order-zero entropy](https://arxiv.org/pdf/1112.3471#page=3) | Three equally likely records violate the proposed inequality for lost sensors |
| Average | [Shannon’s chain rule](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf#page=12) and [Fujishige’s entropy inequality](https://doi.org/10.1016/s0019-9958%2878%2991063-x) | Verify the inequality for a whole record and break it for the light alone |

[Derivations and checks for Chapter 4](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/04.md)

##### Earlier and related work

- [Tishby, Pereira and Bialek (1999), The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057). They trade the information a description retains about the input against the information it preserves about a target. [Tishby and Zaslavsky (2015)](https://arxiv.org/abs/1503.02406) apply this idea to deep networks. Both quantities depend on a probability law. The bank’s exact test asks whether even one admissible pair can disagree.
- [Ralph V. L. Hartley (1928), Transmission of Information](https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1928.tb01236.x). The logarithm of a count of possibilities. Maximizing over surviving sensor readings is an additional conditional convention.
- [Girish N. Nair (2013), A Nonstochastic Information Theory for Communication and State Estimation](https://arxiv.org/abs/1112.3471). Equation (10) gives the worst-case conditional order-zero entropy, crediting Shingin and Ohta [8]. On a finite support it is the log of the largest fiber.
- [Claude E. Shannon (1948), A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). Part I defines entropy and conditional entropy and derives the chain rule. Problem 2.1(a) averages over the retained reading.
- [Satoru Fujishige (1978), Polymatroidal dependence structure of a set of random variables](https://doi.org/10.1016/s0019-9958%2878%2991063-x). Joint entropy is submodular as a function of the set of variables. Conditioning on common side information preserves that inequality. Subtracting the entropy of the retained sensors gives the lost-set inequality here.
- [Joseph L. Walsh (1923), A Closed Set of Normal Orthogonal Functions](https://www.maths.ed.ac.uk/~v1ranick/papers/walsh.pdf). Historical source for the Walsh system on the interval. The finite sign-cube formulation uses products of coordinate signs.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Chapter 1 gives the parity basis, Fourier inversion and Parseval’s identity under the uniform measure. These are the tools used in Problem 2.1(b).

##### Project records

- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). SCHEMA-CYCLE-01 records the three-state example and the 200 sampled supports. The companion [lab script](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L425-L437) specifies the generator and tolerance.

---

<a id="chapter-5"></a>

<a id="section-chapter-5-can-you-trust-your-measurements"></a>

## Chapter 5 · Can You Trust Your Measurements?
<a id="section-detecting-faults-correcting-them-and-checking-agreement-acro"></a>

### *Detecting faults, correcting them and checking agreement across sensors*

[Sources and contributions](#section-sources-and-contributions-for-chapter-5)

The three sensors from Chapter 4 report the two switches and their product. They should always multiply to $+1$. One day they read $(+1,+1,-1)$. Exactly one sign is wrong.

Which one? Flip the last sign and you get $(+1,+1,+1)$, a valid record with the light on. Flip the first and you get $(-1,+1,-1)$, a valid record with the light off. The check detects the fault. Correcting it requires enough information to tell these two explanations apart.

Suppose instead that each sensor reports the light. Encode on as 1 and off as 0. Compare two copies with three.

<a id="figure-fig03_codes_svd"></a>

**[Figure 5.1 · Can you tell which bit was sent?](#figure-fig03_codes_svd)**

![Can you tell which bit was sent?](figures/fig03_codes_svd.png)

With two copies, 01 and 10 can each come from either 00 or 11. With three copies, a single error still leaves two votes for the original bit.

The distinction also matters for ordinary linear measurements. The states $(1,0)$ and $(0,1)$ cast the same shadow under the projection $x_1+x_2$. Adding the reading $x_1-x_2$ separates them. But changing that second reading from $+1$ to $-1$ turns the first state's report into the second state's report. Both solve the equations exactly.

<a id="section-separation-between-conflicting-answers"></a>

#### Separation between conflicting answers

A measurement bank $F$ sends each state $x\in\mathcal A$ to a word of $n$ readings in an alphabet $\Sigma$. Call $F(x)$ a **codeword**. Its Hamming distance from another word counts the positions where they differ, regardless of the size of each difference. To recover a target $T(x)$, the distance that matters is
$$d_T=\min_{T(x)\ne T(x')} d_H\bigl(F(x),F(x')\bigr).$$
Use $d_T=+\infty$ for a constant target. Distance zero means that two different answers already share a reading before any fault occurs.

[Lenz and colleagues](https://arxiv.org/pdf/2102.03094#page=3) require separation only when the answers differ. To handle a marked erasure, cross out that position before measuring the distance.

> **Badges:** `[PROVED]`

<a id="theorem-5-1"></a>

> **Theorem 5.1 (Recovering a target after errors and erasures).**
> Suppose at most $s$ readings are missing and their positions are known. Up to $t$ of the remaining readings may be changed arbitrarily, at unknown positions. A decoder can always recover $T(x)$ if and only if
> $$d_T\ge 2t+s+1.$$
>
> [Lean · Partly verified](#section-reports-and-measurements)

*Proof.* Erasing $s$ positions can reduce any distance by at most $s$. If the stated inequality holds, words for different answers are still more than $2t$ positions apart. No received word can be within $t$ changes of both, by the triangle inequality.

Conversely, suppose two different answers have words at distance $d_T\le 2t+s$. Erase up to $s$ of their differing positions. Split the remaining differences into two groups of at most $t$ each. Copy the first word on one group and the second word on the other. Keep their common readings everywhere else. Either answer could have produced the result. $\square$

A missing position costs one unit of distance because both explanations discard the same position. A wrong reading costs two because each explanation can blame a different position.

<a id="section-which-bit-gets-protection"></a>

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

<a id="section-thirteen-bits-and-five-checks"></a>

#### Thirteen bits and five checks

Tripling every bit of a 13-bit message would take 39 readings. A **parity check** lets one extra reading help with several bits. Arithmetic is modulo two, so a check passes if an even number of the selected bits are 1.

Choose a matrix $P_{\mathrm{check}}$ whose 18 columns are the five-bit binary labels of positions 1 through 18, with the low bit first. Require every valid column vector $c$ to satisfy $P_{\mathrm{check}}c=0$. The columns numbered $1,2,4,8,16$ form the identity. Fill the other 13 positions with any message, then fill these five positions to make the checks pass.

The list of check results for a received word $y$ is the **syndrome** $P_{\mathrm{check}}y$. A single flip at position $j$ adds precisely column $j$ to the zero syndrome. Every column is different and none is zero, so the syndrome identifies the position. For example, $(0,1,1,0,0)^\top$ means $2+4=6$.

> **Badges:** `[PROVED]`

No change in one or two positions can preserve all the checks. Changing positions 1, 2 and 3 together can, since their three labels sum to zero modulo two. Thus the minimum distance is exactly 3. The notation $[18,13,3]_2$ records length, number of message bits and minimum distance, with subscript 2 for the binary alphabet. This is a shortened Hamming code.

**Could four extra bits do it?** For 17 readings each message would need 18 possible reports, counting the clean report and one flip at each position. Those sets must be disjoint. But $2^{13}\cdot18>2^{17}$, so even a nonlinear binary encoder cannot fit them all.

<a id="section-check-the-decoder-on-every-allowed-error"></a>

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

> **Badges:** `[NUMERICALLY CHECKED]`

The program finds 19 distinct syndromes for zero or one error in 18 positions. For 36 positions it finds $1+36+\binom{36}{2}=667$ for zero, one or two errors. Outside the promised range, a syndrome can point to a valid but wrong word. Problem 2.3 gives an example.

Our `Signs.lean` proves one-error recovery for a related 18-reading bank of signed queries. It uses the label 28 in place of 15, which makes the all-ones word valid. This distinction matters if you compare the query masks with the columns used here. `Recovery.lean` proves a deletion argument for full-state recovery. The proof of Theorem 5.1 also covers nonlinear banks, arbitrary alphabets and targets that can assign the same answer to several states.

<a id="section-the-records-that-pass-every-check"></a>

#### The records that pass every check

Suppose two sensors each agree with a reference on nine of ten records. Their reports could look like either row below.

| Records missed by A | Records missed by B | Records passing both |
|---|---|---:|
| 10 | 10 | 9 |
| 10 | 1 | 8 |

> **Badges:** `[COUNTEREXAMPLE]`

Knowing which records failed matters. Ten sensors that miss ten different records leave no record that passes all ten checks, although every sensor scores 90%.

> **Badges:** `[PROVED]`

Let $S_i$ contain the records passed by sensor $i$ out of $n$ records. A record fails the joint test if it belongs to the union of the failure sets. Counting those failures separately gives the **joint pass bound**,
$$\left|\bigcap_{i=1}^m S_i\right|\ge\max\left\{0,\ n-\sum_{i=1}^m(n-|S_i|)\right\}.$$
It is sharp. Place failures on fresh records until all failures are assigned or every record has failed at least once. In the latter case, any remaining failures can overlap. No assumptions about independence are needed.

Some tests check a random combination of tables, or compare polynomials whose values agree. Those need more algebra. [Study 1](RESEARCH_COMPANION.md#section-checks-on-a-random-combination) in the companion works through both.

Hamming distance charges the same amount for a reading off by a millionth and one off by a thousand. If a sensor specification instead gives the size of the possible error, we can ask how much the answer changes for each unit of that error.

<a id="section-sources-and-contributions-for-chapter-5"></a>

#### Sources and contributions for Chapter 5

**What we contribute.** We apply the distance criterion to a sensor bank and count how many records pass every check. We give a signed-query implementation and compare the short bank with the doubled one.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [5.1](#theorem-5-1) | [Function-correcting distance](https://arxiv.org/pdf/2102.03094#page=3) and [Hamming separation](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf#page=9) | Allow missing positions, an arbitrary alphabet and reports that omit the input |
| Binary banks | [Parity checks](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf#page=9) | Test all 19 and 667 allowed patterns and compare the signed-query variant |
| Joint checks | [Fréchet bounds](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/25/0/93246/generalisation-du-theoreme-des-probabilites-totales) | Count records that pass together |

[Derivations and checks for Chapter 5](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/05.md)

##### Earlier and related work

- [Richard W. Hamming (1950), Error Detecting and Error Correcting Codes](https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf). Minimum distance, parity checks and single-error correction. The lab selects 18 columns of a binary Hamming check matrix and repeats each codeword for its 36-symbol example.
- [Andreas Lenz, Rawad Bitar, Antonia Wachter-Zeh and Eitan Yaakobi (2021 preprint, 2023 journal), Function-Correcting Codes](https://arxiv.org/abs/2102.03094). Definition 1 already requires distance at least 2t + 1 only between inputs with different function values in a systematic binary code. Theorem 5.1 allows a general measurement map and adds the usual erasure argument.
- [Maurice Fréchet (1935), Généralisation du théorème des probabilités totales](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/25/0/93246/generalisation-du-theoreme-des-probabilites-totales). Classical bounds on joint events given their marginals. CODE.U2-A follows immediately from Boole’s union bound on the complements and the trivial lower bound zero.

##### Project records

- [LocalSymmetry / Gnomon (2026), Signs.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean). Theorems `systematic`, `decode`, `unique` and `query_columns` treat our 13-bit single-mode message and 18 signed queries. Theorem `length_bound` checks the counting bound for shorter words. The doubled bank is a separate example.
- [LocalSymmetry / Gnomon (2026), Recovery.lean](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean). IWSP.deletion_iff_unique and four_iff_two connect deletion injectivity to full-state uniqueness. The proof in the chapter applies the argument to target-distinct pairs and also allows known erasures.

---

<a id="chapter-6"></a>

<a id="section-chapter-6-why-some-recoverable-answers-are-practically-unrec"></a>

## Chapter 6 · Why Some Recoverable Answers Are Practically Unrecoverable
<a id="section-noise-in-a-particular-answer-and-the-value-of-an-extra-measu"></a>

### *Noise in a particular answer and the value of an extra measurement*

[Sources and contributions](#section-sources-and-contributions-for-chapter-6)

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

**[Figure 6.1 · Which way should you push the two readings?](#figure-noise)**

![Which way should you push the two readings?](figures/noise.png)

Give the noise vector length 0.01. At a sensor gap of 0.001, equal errors cancel in the estimate of x₂. Opposite errors of size 0.01/√2 change it by 14.14. The sum x₁ + x₂ is the first reading and its error never exceeds 0.01. At zero gap, averaging the duplicate readings tightens that bound to 0.01/√2, while the worst possible error on x₂ becomes infinite.

The largest difference $|\eta_2-\eta_1|$ is $0.01\sqrt{2}$, by Cauchy–Schwarz. The same number 14.14 now measures a worst-case error. In the first calculation the variance of a weighted sum of independent errors uses the sum of the squared weights. In the second, the error is greatest when the noise points along the vector of weights.

<a id="section-could-another-decoder-do-better"></a>

#### Could another decoder do better?

[Optimal recovery](https://arxiv.org/pdf/2111.02601#page=2) asks for a decoder with the smallest worst error. Here the state can be arbitrarily large. Only its measurement error has a fixed budget.

Take $n$ readings of $m$ unknowns. The matrix $A$ has size $n\times m$ and the required answer is $Bx$. A decoder $D$ sees $z=Ax+\eta$. For each decoder, take the supremum of its error over all states and all errors of length at most $\delta$. The **minimax error** is the infimum of those worst cases over all decoders.
$$R_\delta^\star=\inf_D\sup_{x\in\mathbb R^m,\,\|\eta\|_2\le\delta}\|D(Ax+\eta)-Bx\|_2.$$

> **Badges:** `[PROVED]`

<a id="theorem-6-1"></a>

> **Theorem 6.1 (Linear target recovery).**
> For a linear measurement and a linear target, the minimax error over all decoders, including nonlinear ones, is
> $$R_\delta^\star=\begin{cases}\delta\|BA^\dagger\|_2,&\ker A\subseteq\ker B,\\+\infty,&\text{otherwise}.\end{cases}$$
> Here $A^\dagger$ is the Moore–Penrose pseudoinverse and the matrix norm is the largest singular value.
>
> [Lean · Partly verified](#section-reports-and-measurements)

*Proof.* If a vector $v$ lies in the nullspace of $A$ but $Bv\ne0$, the two states $\pm tv$ give identical readings with no noise. Their answers get arbitrarily far apart as $t$ grows.

Otherwise $x-A^\dagger Ax$ lies in $\ker A$ and hence in $\ker B$. Thus $BA^\dagger A=B$. The decoder $D(z)=BA^\dagger z$ has error $BA^\dagger\eta$, of norm at most $\delta\|BA^\dagger\|_2$.

To see why this bound is best possible, choose a unit vector $u$ attaining $\|BA^\dagger u\|_2=\|BA^\dagger\|_2$. Consider two states and two errors,
$$x_\pm=\pm\delta A^\dagger u,\qquad \eta_\pm=\mp\delta AA^\dagger u.$$
The errors are allowed because $AA^\dagger$ is an orthogonal projection. Both readings are zero. The two answers are $2\delta\|BA^\dagger\|_2$ apart, so the larger of the two errors must be at least half this distance (Theorem 1.1). $\square$

<a id="section-singular-values-seen-by-the-target"></a>

#### Singular values seen by the target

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

<a id="section-two-extra-rows-and-a-finite-mean"></a>

#### Two extra rows and a finite mean

Suppose the rows themselves are random. Draw an $n\times m$ matrix $A$ with independent standard normal entries and set $r=n-m\ge0$. Choose a fixed unit target $\ell$ before seeing the matrix. Among linear unbiased estimates, the one with the smallest coefficient norm has conditional mean squared error $\kappa^2$ when reading errors are centered, independent of the design and have identity covariance.

> **Badges:** `[PROVED]`

To calculate this norm, rotate the coordinates so that $\ell=e_1$. Standard Gaussian rows have the same law after rotation. Write $a$ for the first column of $A$, and project it perpendicular to the other columns to get $a_\perp$. An exact linear estimate of $x_1$ needs weights orthogonal to every other column and must satisfy $u^\top a=1$. On that perpendicular space $u^\top a=u^\top a_\perp$, so the shortest choice is
$$u=\frac{a_\perp}{\|a_\perp\|_2^2},\qquad \kappa^2=\frac1{\|a_\perp\|_2^2}.$$
The other $m-1$ columns span $m-1$ dimensions almost surely. Conditional on them, the remaining $r+1$ components of $a$ in an orthonormal basis are independent standard normals. The sum of their squares has a chi-square distribution. Thus
$$\kappa(A,\ell)^2\ \overset{d}{=}\ \frac1{\chi^2_{r+1}}.$$
This is the projection argument behind the [inverse Wishart calculation](https://arxiv.org/pdf/1903.07571#page=5).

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

> **Badges:** `[NUMERICALLY CHECKED]`

With this seed the largest $\kappa^2$ is about $2.27\times10^8$ at $r=0$ and $104.4$ at $r=2$. Even the second case has an infinite variance for $\kappa^2$, because a fourth moment of $\kappa$ would require $r+1>4$. A sample maximum alone cannot establish that a moment is finite.

<a id="section-sensors-with-different-fields-of-view"></a>

#### Sensors with different fields of view

One family of sensors can measure any combination of $x_1,x_2$. Another can measure any combination of $x_2,x_3$. Suppose all rows are independent Gaussian draws with positive variance in every direction of their allowed planes. Five readings leave two extra rows for three unknowns. Can they give a finite mean squared amplification for every direction?

Imagine assigning two rows to the first family and three to the second. If $x_2$ and $x_3$ were known, only those first two rows would say anything about $x_1$. For standard normal coefficients, that is a one-dimensional problem with just one surplus row. Even with this extra knowledge, its expected squared amplification is infinite. Reversing the allocation gives the same problem for $x_3$. We need at least three rows on each side.

A sixth reading solves this example if it goes to the short side. Counting the whole bank would have missed the problem. When you inspect a proposed purchase, cover the rows supplied by one site. Which directions have just disappeared? Only that site can help with those directions.

[Study 1 in the research companion](RESEARCH_COMPANION.md#study-1) gives the exact budget for overlapping sensor families and proves it, including the case of known erasures. It also shows why protecting just one answer can be cheaper. For [Problem 2.4](#problem-2-4), each group of sensors needs one row per private dimension, one more per allowed erasure and $\lfloor p\rfloor$ more for a finite moment of order $p>0$. Apply the rule only when the private dimension is positive.

The meters at the start of the chapter take two linear projections. A neuron applies a nonlinear function to a projection. If we compare two populations by the average response of the neuron, can its choice of function make them indistinguishable in every direction?

<a id="section-sources-and-contributions-for-chapter-6"></a>

#### Sources and contributions for Chapter 6

The pseudoinverse supplies the estimate. Two states producing the same noisy reading prove that no other decoder can improve its worst error. The companion extends the Gaussian example to families whose fields of view overlap.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [6.1](#theorem-6-1) | [Generalized inverse](https://doi.org/10.1017/S0305004100030401) and [worst-case recovery](https://arxiv.org/pdf/2111.02601#page=2) | Match a decoder with a pair of opposite states, even when the state itself is lost |
| One family | [Inverse Wishart calculation](https://arxiv.org/pdf/1903.07571#page=5) and [Gaussian inverse moments](https://arxiv.org/pdf/2602.21487v2#page=9) | Read the threshold for a single preselected direction from the row surplus |
| Overlapping families | [Partition bound](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf#page=35) for intersecting supermodular demands | Identify the cuts to charge and prove necessity at the moment threshold |
| One target | Minimum-norm estimation and independence of projected rows | Find the largest surplus maximizer and repeat after each allowed deletion |

[Full references and proof](RESEARCH_COMPANION.md#section-sources-and-contributions-for-chapter-6) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/06.md)

---

<a id="practice-ii"></a>

<a id="section-part-ii-practice-problems-worked-solutions"></a>

## Part II Practice Problems & Worked Solutions
<a id="section-interactions-fault-correction-and-the-cost-of-a-reliable-est"></a>

### *Interactions, fault correction and the cost of a reliable estimate*

These exercises use the methods and sources in [Chapter 4](#section-sources-and-contributions-for-chapter-4), [Chapter 5](#section-sources-and-contributions-for-chapter-5) and [Chapter 6](#section-sources-and-contributions-for-chapter-6). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-2-1"></a>

<a id="section-problem-2-1-computation-the-cost-of-a-missing-column-and-a-m"></a>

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

<a id="section-problem-2-2-proof-locate-an-error-then-find-the-correction-l"></a>

#### Problem 2.2 (★★ Proof) · Locate an error, then find the correction limit

**(a)** In the binary Hamming code $[7,4,3]_2$, the check matrix has the labels 1 through 7 as columns, least significant bit first,
$$P_{\mathrm{check}}=\begin{pmatrix}1&0&1&0&1&0&1\\0&1&1&0&0&1&1\\0&0&0&1&1&1&1\end{pmatrix}.$$
Assume at most one bit changed. The received word is $y=(1,1,0,1,0,1,1)^\top$. Compute the syndrome $P_{\mathrm{check}}y$ modulo two, identify the changed bit and recover the original codeword.

**(b)** A different bank has target distance $d_T=4$. Explain why it can correct one error together with one known erasure. Without erasures, can three changes turn a valid word into a valid word for a different target? Can the bank always correct two errors? Explain how your two answers fit together.

<details>
<summary><strong>Worked solution to Problem 2.2</strong></summary>

**(a)** Add columns 1, 2, 4, 6 and 7 of $P_{\mathrm{check}}$. The row sums are $2,3,3$, so the syndrome is $(0,1,1)^\top$. This is column $0\cdot1+1\cdot2+1\cdot4=6$. Flip bit 6 to obtain $\widehat c=(1,1,0,1,0,0,1)^\top$. Its syndrome vanishes because the flip adds the original syndrome a second time.

**(b)** One erasure leaves distance at least 3, enough to correct one error by Theorem 5.1. Three changes without erasures fall short of the distance 4 to any conflicting valid word.

Now choose two words at distance 4 with different targets. On the four differing positions, take two readings from the first word and two from the second. The resulting word is two changes away from each. It must be invalid because any assigned target would conflict with at least one of the originals at distance 2. We can detect this fault but cannot correct it. Changes between valid words for the *same* target can still go undetected.

</details>


<a id="problem-2-3"></a>

<a id="section-problem-2-3-diagnosis-a-repair-that-adds-an-error-and-four-t"></a>

#### Problem 2.3 (★★★ Diagnosis) · A repair that adds an error and four tests with no common pass

**(a)** Use the code in Problem 2.2(a). Starting from the all-zero codeword, flip bits 1 and 2. Apply the decoder that assumes at most one error. How many positions are wrong after the repair? Why does a second check fail to detect the mistake?

**(b)** Four sensors each pass three out of four records. Give explicit agreement sets $S_1,\ldots,S_4$ for which no record passes all four sensors. For ten sensors, how high must each pass rate be to guarantee that at least half the records pass all ten, using only the joint pass bound from Chapter 5? Give a bound that works for any number of records.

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

<a id="section-problem-2-4-design-a-sensor-perpendicular-to-the-target-and-"></a>

#### Problem 2.4 (★★★★ Design) · A sensor perpendicular to the target and a budget for four families

**(a)** Use the two meters from Chapter 6 with $\epsilon=10^{-3}$,
$$A=\begin{pmatrix}1&1\\1&1+\epsilon\end{pmatrix},\qquad y=Ax+\eta,\qquad\|\eta\|_2\le\delta.$$
Find the amplification $\kappa(A,\ell)$ for the unit targets $e_1=(1,0)^\top$ and $\ell_{\mathrm{sum}}=(1,1)^\top/\sqrt2$. Why is the second below 1 when the condition number of $A$ is about 4,002?

Add a row $(0,1)$ measuring only $x_2$. Call the enlarged matrix $A_{\mathrm{new}}$. With the same bound on the length of the entire error vector, by what factor does the worst-case error for $x_1$ decrease? Explain why the extra row helps.

**(b)** Four families of independent Gaussian sensors must survive two arbitrary erasures. Each family has private dimension 3, meaning three independent directions that no other family can measure. Consider the largest amplification over all unit targets and all choices of two lost rows. Apply the rule at the end of Chapter 6 to one family at a time. How many rows are needed, at least, for almost-sure recovery, a finite mean and a finite mean square? What further check would establish that these bounds are attainable?

<details>
<summary><strong>Worked solution to Problem 2.4</strong></summary>

**(a)** The inverse transpose sends $e_1$ to $(1001,-1000)^\top$. For the second target divide the first reading by $\sqrt2$. By Theorem 6.1, the two amplifications are
$$\kappa(A,e_1)=\sqrt{1001^2+1000^2}\approx1414.92,\qquad \kappa(A,\ell_{\mathrm{sum}})=1/\sqrt2\approx0.7071.$$
The condition number compares the longest and shortest axes of the image of the unit circle. The sum already has its own measurement, so it needs no subtraction of nearly equal readings.

For the new matrix, the minimum-norm weights are $u=A_{\mathrm{new}}(A_{\mathrm{new}}^\top A_{\mathrm{new}})^{-1}e_1$. The squared norm is the first diagonal entry of the inverse of
$$A_{\mathrm{new}}^\top A_{\mathrm{new}}=\begin{pmatrix}2&2+\epsilon\\2+\epsilon&3+2\epsilon+\epsilon^2\end{pmatrix}.$$
Its determinant is $2+\epsilon^2$, so
$$\kappa(A_{\mathrm{new}},e_1)=\sqrt{\frac{3+2\epsilon+\epsilon^2}{2+\epsilon^2}}\approx1.225153.$$
Dividing the old amplification by the new gives the reduction factor
$$\sqrt{\frac{2{,}002{,}001(2+\epsilon^2)}{3+2\epsilon+\epsilon^2}}\approx1{,}154.89.$$
One simple estimator already explains most of the gain. Use $y_1-y_3$ to cancel $x_2$ directly. It has amplification $\sqrt2$ even when the first two rows coincide. The optimal estimate uses all three rows.

**(b)** Each family requires $3+2+\lfloor p\rfloor$ rows. Adding the four separate demands gives

| Requirement | Rows per family, at least | Total, at least |
|---|---:|---:|
| Recovery after erasures ($p=0$) | 5 | 20 |
| Finite first moment ($p=1$) | 6 | 24 |
| Finite second moment ($p=2$) | 7 | 28 |

Check the balanced allocations against every larger group of families with positive private dimension. [Study 1](RESEARCH_COMPANION.md#section-sensors-with-different-fields-of-view) proves that passing every such check is enough. For example, with four mutually orthogonal three-dimensional subspaces spanning $\mathbb R^{12}$, a group of $h$ families has private dimension $3h$. Each balanced allocation supplies $h(3+2+\lfloor p\rfloor)\ge3h+2+\lfloor p\rfloor$, so all three bounds are attained.

</details>


---

# Part III · Why Neural Activations See Different Shapes

Two samples can have the same mean before a neuron processes them and different means afterward. What can the new averages tell us about the original samples? We return to the same few points as we change the activation, the architecture and the scale of the weights. This part is mostly theory. Chapter 9 trains a network that runs into it.

---

<a id="chapter-7"></a>

<a id="section-chapter-7-relu-sigmoid-and-the-shapes-they-can-detect"></a>

## Chapter 7 · ReLU, Sigmoid, and the Shapes They Can Detect
<a id="section-lines-rays-and-antipodal-pairs"></a>

### *Lines, rays and antipodal pairs*

[Sources and contributions](#section-sources-and-contributions-for-chapter-7)

One batch contains the numbers 1 and 3. A second contains 2 and 2. Both average to 2. Pass each number through a neuron, then average again. Can the two averages differ?

Try a ReLU with weight $w$ and no bias. Write $s_+=\max(0,s)$. Twice the difference of the new averages is

$$(w)_+-2(2w)_++(3w)_+.$$

> **Badges:** `[COUNTEREXAMPLE]`

For $w>0$ this is $w-4w+3w=0$. For $w\le 0$ the neuron returns zero at all three points. Use a hundred different ReLU weights and the batches still agree, feature by feature. A single tanh neuron at $w=1$ gives

$$\tanh(1)-2\tanh(2)+\tanh(3)\approx-0.1714.$$

All three inputs lie on the same ray. ReLU is linear along that ray. The three tanh values lie on a curve that bends between 1 and 3.

**Does this happen in a real network?** Sometimes. The blind spots in this part are exact, but most of them need every bias to be zero. Let the bias vary and they vanish on any finite set of points, as Chapter 9 shows. Most networks have biases, gates or several layers. Finding a blind spot here does not mean that your model has one.

One common design does have one. Subtract two items, drop the biases and ask one hidden layer which item is larger. [Chapter 9 trains that network](#section-a-trained-network-with-a-blind-spot) on handwritten digits. Its hidden layer adds nothing to logistic regression. If you want the practical payoff first, start there.

<a id="section-comparing-two-signed-populations"></a>

#### Comparing two signed populations

Give each input a signed mass. In our example, subtracting the second batch's counts from the first gives $t_1=1$, $t_2=-2$, $t_3=1$. Using frequencies would divide each mass by two and leave the zero tests unchanged.

On a finite set $V\subset\mathbb R^d$, take any real masses $t_v$. They could be the differences $P_A(v)-P_B(v)$ of two population frequencies, or the weights $P_X(v)g(v)$ for a target $g$. A zero-bias probe with activation $\phi$ reads

$$\mathcal O_\phi(t)(w)=\sum_{v\in V}t_v\,\phi(w^\top v).$$

**One nonzero reading proves visibility.** If the reading vanishes for every $w\in\mathbb R^d$, we call the contrast silent and write $t\in K_\phi(V)$, the kernel of this measurement. Linear combinations of silent contrasts remain silent.

Recall the fibers of [Chapter 1](#chapter-1). Two mass vectors give the same readings exactly when their difference belongs to $K_\phi(V)$. The fiber through $t$ is $t+K_\phi(V)$, restricted to the mass vectors we allow. The quotient groups vectors by this test of agreement.

For two populations, silence says that the means of all these features agree. The distributions can still differ. At $w=1$, the two batches give ReLU outputs $(1,3)$ and $(2,2)$. Their variances are 1 and 0 when each batch has equal weights. Squaring the outputs before averaging would separate the batches.

<a id="section-what-changes-when-a-weight-reverses"></a>

#### What changes when a weight reverses?

Set $c=\phi(0)$. Split the curve into a constant and two parts that vanish at zero,

$$f_+(s)=\frac{\phi(s)+\phi(-s)}{2}-c,\qquad f_-(s)=\frac{\phi(s)-\phi(-s)}{2}.$$

Then $\phi=c+f_++f_-$. The even part $f_+$ stays fixed under reflection. The odd part $f_-$ changes sign.

<a id="figure-fig04_activations"></a>

**[Figure 7.1 · What survives when the input changes sign?](#figure-fig04_activations)**

![What survives when the input changes sign?](figures/fig04_activations.png)

At ±1 the two tanh responses cancel in the average. ReLU and SiLU both have odd part 0.5 at +1, but their even parts differ. All three activations vanish at the origin.

> **Badges:** `[PROVED]`

Write $M_0=\sum_v t_v$ and $M_1=\sum_v t_v v$. At $w=0$ the reading is $cM_0$. Subtract it from the readings at $w$ and $-w$. Their average now measures $f_+$ and half their difference measures $f_-$. Thus silence requires each of the three parts to vanish separately. The Lean declaration `silent_parity_decouple` verifies this step.

An antipodal pair consists of a nonzero $v$ and its opposite $-v$. Count each pair once and assign zero mass to a missing point. Define

$$P_v=t_v+t_{-v},\qquad D_v=t_v-t_{-v}.$$

The pair contributes $P_v f_+(w^\top v)+D_v f_-(w^\top v)$ after removing the constant. To read the odd part you must choose which end to call $v$. Reversing that choice reverses both $D_v$ and $f_-(w^\top v)$, leaving their product intact.

<a id="section-a-second-test-for-the-same-neurons"></a>

#### A second test for the same neurons

Place masses $(1,-2,2,-2,1)$ at $(-2,-1,0,1,2)$. This symmetric ring uses two radii and a center. Predict the tanh reading before changing the weight in the figure.

<a id="figure-cancellation"></a>

**[Figure 7.2 · Does a zero at one weight imply zero at every weight?](#figure-cancellation)**

![Does a zero at one weight imply zero at every weight?](figures/cancellation.png)

The ring carries masses +1, −2, +2, −2, +1 at −2, −1, 0, 1, 2 on a diameter. The ray carries +1, −2, +1 at 1, 2, 3. At w = 0 all three probes read zero. At w = 1, tanh cancels within each pair. ReLU cancels across radii, giving −2 + 2. The two SiLU subtotals give −0.924234 + 1.523188 ≈ 0.598954. On the ray, ReLU gives 1 − 4 + 3 = 0. A nonzero reading proves visibility. A sweep of zeros still needs a cancellation argument.

> **Badges:** `[COUNTEREXAMPLE]`

Each antipodal difference is zero. That explains tanh. The logistic sigmoid $\sigma(s)=1/(1+e^{-s})$ satisfies $\sigma(s)+\sigma(-s)=1$, so its reading is $1-2+2(1/2)=0$. ReLU cancels for a different reason. On the positive side the mass at 2 contributes twice as much per unit as the mass at 1. The negative side has the same balance.

For SiLU, $\phi(s)=s\sigma(s)$. The sum of its two values at $\pm s$ is $s\tanh(s/2)$. At $w=1$ the ring gives $2\tanh(1)-2\tanh(1/2)\approx0.598954$. SiLU also sees the opening batches. Its reading on the ray is about $0.06559$ at $w=1$ and is $w^2/2+O(w^4)$ near zero.

<a id="section-from-pairs-to-lines"></a>

#### From pairs to lines

ReLU splits into $|s|/2+s/2$. The linear term contributes $w^\top M_1/2$ across the entire sample. On a line $L$ through zero choose either unit direction $u_L$. For $v\in L$, $|w^\top v|=\|v\|\,|w^\top u_L|$. All the radii on that line therefore enter through a single number $R_L$.

$$R_L=\sum_{v\in L}\|v\|t_v,\qquad \mathcal O_{\rm ReLU}(t)(w)=\frac12\left(w^\top M_1+\sum_L R_L|w^\top u_L|\right).$$

The reading is a linear function of $w$ plus an even one. The same restriction holds for the output of a whole bias-free hidden layer as a function of its input, as [Zhang, Saxe and Latham](https://arxiv.org/pdf/2406.12615#page=4) show. Chapter 9 trains networks that run into it.

On one line let $A$ and $B$ be the sums of radius times mass on the two opposite rays. Then $R_L=A+B$ and $u_L^\top M_1=A-B$, so we can recover both. With several lines, first moments from different lines can cancel.

<a id="figure-geometry"></a>

**[Figure 7.3 · Which activations can tell the two triangles apart?](#figure-geometry)**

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

**[Figure 7.4 · What changes as the axis turns?](#figure-turn_triangles)**

![Project the two triangles onto the horizontal axis. Their coordinates are (1, −½, −½) and (−1, ½, ½). A ReLU gives both a sum of 1. Squaring its responses gives 1 and ½.](figures/turn_triangles.png)

At 30° the projections of the two triangles coincide, so every activation gives equal sums at that angle. At 0° both tanh and squared ReLU distinguish them.

> **Badges:** `[COUNTEREXAMPLE]`

At $30^\circ$ the three projections of each triangle are $0$ and $\pm\sqrt{3}/2$, in different orders. Once the lists agree, no function of a single projection can distinguish them by averaging. The angle that gives a nonzero reading matters just as much as the choice of activation.

The ring and the triangles reverse the roles of tanh and SiLU. Suppose one pair has a nonzero $P_v$. Could all the other pairs cancel its contribution to SiLU at every weight? Chapter 8 answers this for any finite collection of points.

<a id="section-sources-and-contributions-for-chapter-7"></a>

#### Sources and contributions for Chapter 7

**What we contribute.** We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| ReLU and reflection | [Zhang, Saxe and Latham, Theorem 1](https://arxiv.org/pdf/2406.12615#page=4) | A first moment across lines and an absolute radial moment on each line |
| SiLU and GELU | [Sigmoid weighting](https://arxiv.org/pdf/1702.03118#page=1) and [normal weighting](https://arxiv.org/pdf/1606.08415#page=2) | An odd part shared by both activations and two even parts that differ |
| Reading a distribution | [Tanh identifiability](https://doi.org/10.1016/S0893-6080%2805%2980037-1) | Compare a contrast that cancels within every antipodal pair with one that cancels across pairs |

[Derivations and checks for Chapter 7](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/07.md)

##### Earlier and related work

- [Héctor J. Sussmann (1992), Uniqueness of the weights for minimal feedforward nets with a given input-output map](https://doi.org/10.1016/S0893-6080%2805%2980037-1). The main theorem identifies irreducible single-hidden-layer tanh networks up to sign changes and permutations. Reading the signed input points as neuron weights gives the antecedent for tanh contrasts. The logistic case follows by centering and rescaling.
- [Yedi Zhang, Andrew Saxe and Peter E. Latham (2025), When Are Bias-Free ReLU Networks Effectively Linear Networks?](https://arxiv.org/abs/2406.12615). Theorem 1 and Corollary 2 give the linear-plus-even restriction for a bias-free ReLU network with one hidden layer. Applied to a signed contrast, the odd part measures its first moment.
- [Jamie Simon (2025), A complete characterization of the expressivity of shallow, bias-free ReLU networks](https://jamiesimon.io/blog/the-expressivity-of-shallow-relu-nets/). This expository note gives the converse in uniform approximation on the sphere. It explains why an even angular signal can survive while radial information is lost.
- [Dan Hendrycks and Kevin Gimpel (2016), Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415). Section 2 gives the Gaussian CDF and sigmoid gates defining GELU and SiLU. Their parity decompositions here follow by reflection.
- [Elfwing, Uchibe & Doya (2017 preprint), Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning](https://arxiv.org/abs/1702.03118). Defines the sigmoid-weighted linear unit. The signed-mass examples here use that activation.

---

<a id="chapter-8"></a>

<a id="section-chapter-8-a-general-theory-of-what-an-activation-can-see"></a>

## Chapter 8 · A General Theory of What an Activation Can See
<a id="section-how-an-activation-groups-directions-radii-and-opposite-point"></a>

### *How an activation groups directions, radii and opposite points*

[Sources and contributions](#section-sources-and-contributions-for-chapter-8)

Every bias in this chapter is zero. Chapter 9 puts them back.

Place four points on the unit circle, one at each compass point. Give the east and west points mass $+1$ each and the north and south points mass $-1$ each. The total at radius 1 is zero. Is that enough to make the contrast invisible?

<a id="figure-same_radius"></a>

**[Figure 8.1 · Can we add all the masses on the same circle?](#figure-same_radius)**

![Place +1 at both ends of the horizontal diameter of a unit circle and −1 at both ends of the vertical diameter. The two antipodal sums are +2 and −2.](figures/same_radius.png)

Point a ReLU probe to the right. Only the rightmost point contributes, giving +1. Point it up and the answer is −1. Pooling the whole circle would erase both readings. This is why the profile keeps a line index as well as a radius.

The ReLU reading is $|w_1|-|w_2|$. A diagonal weight gives zero, but a horizontal one need not. Even when the radii agree, the directions can matter.

<a id="section-points-on-a-common-line"></a>

#### Points on a common line

Draw a line through a point and the origin. Choosing one side of zero picks out a ray. Fixing a distance on the line picks out an antipodal pair. Each choice gives a different way to group signed masses.

<a id="figure-geometry_key"></a>

**[Figure 8.2 · Which points does the probe group together?](#figure-geometry_key)**

![One bias-free ReLU layer keeps a distance-weighted total per line and the global first moment. Two such layers can separate the two rays. At each radius tanh and sigmoid keep the difference of opposite masses, while SiLU and GELU keep their sum. Sigmoid also keeps total mass. SiLU and GELU also keep the first moment.](figures/geometry_key.png)

The two ReLU drawings group different distances. The other two keep each radius separate. On a second diameter, repeat the same construction.

Try the [five patterns](#section-the-activation-table) or go straight to the [geometric table](#section-building-a-contrast-that-disappears). To derive the grouping from the curve, we will first compare lines, then compare radii on one line.

<a id="section-cancellation-between-lines"></a>

#### Cancellation between lines

Group the nonzero points of a finite set $V\subset\mathbb R^d$ by their $q$ distinct lines through the origin. Pick a unit direction $u_\ell$ on each line. At each represented radius $r>0$ use the sum and difference

$$p_{\ell r}=t_{r u_\ell}+t_{-r u_\ell},\qquad d_{\ell r}=t_{r u_\ell}-t_{-r u_\ell}.$$

Take missing masses as zero. Let $f_+$ and $f_-$ be the centered even and odd parts from Chapter 7. The contributions on one line are functions of the single coordinate $s=w^\top u_\ell$,

$$h_{\ell,+}(s)=\sum_r p_{\ell r} f_+(rs),\qquad h_{\ell,-}(s)=\sum_r d_{\ell r} f_-(rs).$$

Each term $h_{\ell,\pm}(w^\top u_\ell)$ is a ridge function of the weight. A step perpendicular to $u_\ell$ leaves that whole term unchanged. With two lines, step perpendicular to the first. The second coordinate can change by any amount. If the two functions always sum to zero, the second function must be constant. It vanishes at zero, so it vanishes everywhere. The same holds for the first.

With three lines the answer changes. For instance, put unit masses at $(1,0),(0,1),(-1,-1)$. Under the identity activation, the three projections $w_1,w_2,-w_1-w_2$ cancel for every $w$ even though each is nonzero for some $w$. The next theorem bounds the degree of any such cancellation.

The step from many lines to a degree bound is a [ridge-function uniqueness result](https://doi.org/10.1016/j.indag.2012.10.004). Our question is what can still cancel once each line has passed that test.

> **Badges:** `[PROVED]`

<a id="theorem-8-1"></a>

> **Theorem 8.1 (Exact activation quotient).** For continuous $\phi$ and all weights $w\in\mathbb R^d$, a contrast is silent precisely when these three tests hold.
> 1. The constant contribution $\phi(0)M_0$ is zero.
> 2. Each $h_{\ell,\sigma}$, for $\sigma=+$ or $-$, is a polynomial on $\mathbb R$ of degree at most $q-2$. For one line it must vanish identically.
> 3. For each parity and each degree $j\ge 1$, let $a_{\ell,\sigma,j}$ be the coefficient of $s^j$ in that polynomial. Then $\sum_\ell a_{\ell,\sigma,j} u_\ell^{\otimes j}=0$.
>
> [Lean · Partly verified](#section-activations-and-readers)

The last test means that $\sum_\ell a_{\ell,\sigma,j}(w^\top u_\ell)^j$ vanishes as a polynomial in $w$. For $j=1$ it tests a weighted sum of vectors. For $j=2$ it tests a weighted sum of matrices $u_\ell u_\ell^\top$. The profiles have no constant term. If all points lie at zero, only the first test remains.

<details>
<summary><strong>Why the degree bound is q minus two</strong></summary>

By Chapter 7 we may treat the two parities separately. For either one write $H(w)=\sum_\ell h_\ell(w^\top u_\ell)=0$. With one line this says $h_1=0$. Otherwise, isolate line $i$. For each $j\ne i$ pick $a_j$ perpendicular to $u_j$ with $u_i^\top a_j=1$. This is possible because the two directions are nonparallel. Take the projection of $u_i$ onto $u_j^\perp$ and rescale it.

Apply one difference $H(w+s_j a_j)-H(w)$ for each $j\ne i$, taking successive differences of the previous result. Each difference removes one unwanted line. On line $i$ it changes the argument by $s_j$. We obtain

$$\Delta_{s_1}\cdots\Delta_{s_{q-1}}h_i(x)=0,\qquad \Delta_s h(x)=h(x+s)-h(x),$$

where we have renumbered the $q-1$ arbitrary steps. Set all steps equal to $1/n$ for a positive integer $n$. On the grid $n^{-1}\mathbb Z$ the values must agree with a polynomial of degree at most $q-2$. Indeed, interpolate through the first $q-1$ grid points starting at zero. The vanishing difference determines each subsequent and preceding value, and the interpolating polynomial obeys the same recurrence.

Every such grid contains $0,1,\ldots,q-2$, so all these polynomials agree at $q-1$ distinct points. They are one polynomial. The grids cover the rationals, and continuity extends the equality to the real line. This proves the bound. Now substitute the polynomials into $H$. Collecting each degree gives the last test. Conversely, those tests cancel every term in the original reading.

</details>

<a id="section-can-two-radii-cancel"></a>

#### Can two radii cancel?

Changing the radius from 1 to $r$ replaces $f(s)$ by its dilation $f(rs)$. For the even part of ReLU, doubling the radius doubles every value of the curve. For tanh, doubling the radius steepens the curve near zero but leaves the limiting height unchanged.

Call a function **dilation-independent modulo polynomials** (DIP) if, for any distinct positive radii, the implication

$$\sum_{i=1}^m a_i f(r_i s)=P(s)\quad\Longrightarrow\quad a_1=\cdots=a_m=0$$

holds whenever $P$ is a polynomial and the equality holds throughout the domain. Theorem 8.1 explains the polynomial qualification. A line can contribute to a cancellation with other lines only through a polynomial. Thus a DIP even part forces every $p_{\ell r}=0$, and a DIP odd part forces every $d_{\ell r}=0$.

We can often test this on $s\ge 0$ alone. Say $f$ has a complete integer-power expansion at $0^+$ if for every integer $N\ge 0$,

$$f(s)=\sum_{n=0}^N c_n s^n+o(s^N)\qquad(s\downarrow 0).$$

Smoothness up to zero from the right suffices. The series need never converge to $f$. For instance, $e^{-1/s^2}$ extended by zero at the origin has every $c_n=0$.

For an analytic activation, infinitely many nonzero coefficients can certify independence. [Zhang, Zhang and Luo](https://arxiv.org/pdf/2309.00508#page=13) use this kind of test. The flat example above has no such coefficients. We will need a second argument.

> **Badges:** `[PROVED]`

<a id="theorem-8-2"></a>

> **Theorem 8.2 (One-sided dilation rigidity).** Let $f$ be continuous on $[0,\infty)$ and have a complete integer-power expansion at $0^+$. Either one polynomial agrees with $f$ on the entire half-line, or $f$ is DIP there.
>
> [Lean · Partly verified](#section-activations-and-readers)

The odd part of tanh is tanh itself. It is smooth, bounded and nonconstant, so it cannot be a polynomial on the half-line. As a result, all antipodal differences must vanish in a silent contrast. The same argument works for the centered sigmoid. For SiLU, the even part is $s\tanh(s/2)/2$. It approaches $s/2$ with an error tending to zero as $s\to\infty$. A polynomial doing this would have to equal $s/2$ everywhere. It differs already at 1, so all antipodal sums must vanish.

<details>
<summary><strong>Proof of Theorem 8.2, including functions flat at zero</strong></summary>

Suppose $\sum_i a_i f(r_i s)=P(s)$ with $0<r_1<\cdots<r_m$ and $a_m\ne0$. Write $A_n=\sum_i a_i r_i^n$. Since $A_n/r_m^n\to a_m$, the numbers $A_n$ are eventually nonzero. Matching the coefficient of $s^n$ gives $c_n A_n=0$ above the degree of $P$. Thus only finitely many $c_n$ can be nonzero.

Let $J$ be the polynomial formed from these coefficients. The remainder $h=f-J$ satisfies $h(s)=o(s^N)$ for every $N$. Then $\sum_i a_i h(r_i s)$ is a polynomial with every coefficient zero. Isolating its last term and writing $x=r_m s$ gives

$$h(x)=\sum_{i<m} b_i h(\rho_i x),\qquad b_i=-a_i/a_m,\qquad \rho_i=r_i/r_m<1.$$

Choose $N$ large enough that $\gamma=\sum_{i<m}|b_i|\rho_i^N<1$. For any $R>0$, continuity and flatness give a finite bound $C_R=\sup_{0<x\le R}|h(x)|/x^N$. Divide the recurrence by $x^N$ and take absolute values. The right side is bounded by $\gamma C_R$. Taking a supremum gives $C_R\le\gamma C_R$, hence $C_R=0$. Every $R$ works, so $f=J$ on the whole half-line.

The Lean file checks the largest-radius limit argument, the choice of contraction degree and the final contraction in `largest_dilation_eventually_nonzero`, `exists_contraction_degree` and `flat_dilation_contraction_zero`. The argument matching the asymptotic coefficients is given here.

</details>

<a id="section-polynomial-profiles-on-a-half-line"></a>

#### Polynomial profiles on a half-line

Take the power $s^j$ on $s\ge 0$. Extending it with the same parity as $j$ gives an ordinary polynomial on $\mathbb R$. Its coefficient tests the global polynomial moment $M_j=\sum_v t_v v^{\otimes j}$. Extending it with the opposite parity gives a change of formula at zero. For example, extending $s$ evenly gives $|s|$, and extending $s^2$ oddly gives $s|s|$.

Those changes of formula have to cancel on each line by Theorem 8.1. For the power $j$ extended with opposite parity the required sum on line $L_\ell$ is

$$R_{L_\ell}^{(j)}=\begin{cases}\sum_r r^j p_{\ell r},&j\ \text{odd},\\ \sum_r r^j d_{\ell r},&j\ \text{even}.\end{cases}$$

Thus $R_L^{(1)}=R_L$ from Chapter 7. Squared ReLU tests a global second moment and a separate *signed* second moment on each line. [Problem 3.1](#problem-3-1) works this out.

<details>
<summary><strong>How many radius measurements do the powers provide?</strong></summary>

Consider one parity on one line with $m$ distinct positive radii. The $k$ distinct powers with opposite parity and nonzero coefficients give a matrix with row $a$, column $i$ and entry $r_i^{j_a}$. Its rank is $\min(m,k)$ on the $m$ pair statistics. Pick a square submatrix of that size. A dependence among its rows would give a nonzero polynomial with at most that many monomials and at least that many distinct positive roots.

A polynomial with $n$ nonzero monomials has at most $n-1$ distinct positive roots. Divide out the lowest power. The remaining polynomial has a nonzero constant, so differentiating leaves $n-1$ monomials. Rolle's theorem puts a derivative root between each consecutive pair of roots. Induction from a single monomial gives the bound.

</details>

<a id="section-the-activation-table"></a>

#### The activation table

<a id="figure-activation_atlas"></a>

**[Figure 8.3 · Which probes can see each pattern?](#figure-activation_atlas)**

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

<a id="section-building-a-contrast-that-disappears"></a>

#### Building a contrast that disappears

Take the squared ReLU. Put four units of mass at $u$ and subtract one at $2u$. For any weight $w$, write $s=w^\top u$. The reading is
$$4\max(s,0)^2-\max(2s,0)^2=0.$$
Figure 8.3 has no column for this contrast. How would you test it against another family?

<a id="figure-activation_reference"></a>

**[Figure 8.4 · What can we recover from all the weights?](#figure-activation_reference)**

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

<a id="section-counting-independent-readings"></a>

#### Counting independent readings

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

<a id="section-the-smoothness-assumption"></a>

#### The smoothness assumption

The curve $s^2\log s$ extends continuously to zero with value zero, but the logarithm prevents an expansion through order two. The curves $s^2$ and $s^2\log s$ for $s>0$ span a two-dimensional space closed under dilation. For example, changing $s$ to $2s$ gives $4s^2\log s+4(\log 2)s^2$ for the second curve. This is an Euler–Cauchy module.

> **Badges:** `[COUNTEREXAMPLE]`

Even a curve with infinitely many linearly independent stretches can have two particular stretches that are proportional. Take the log-periodic example

$$f(s)=|s|^{1.3}\exp\bigl(\cos(2\pi\log_2|s|)\bigr)\quad(s\ne0),\qquad f(0)=0.$$

Doubling $s$ adds one full turn to the cosine, so $f(2s)=2^{1.3}f(s)$. Masses $2^{1.3}$ and $-1$ at 1 and 2 cancel for every weight. The modulation repeats on a logarithmic axis. In Problem 3.1 you can see how its infinitely many Fourier modes yield infinitely many independent stretches. For any fixed $K$, replacing 1.3 by a noninteger $p>K$ makes the curve $C^K$ at zero while keeping this kind of collision. Each derivative of order $j\le K$ away from zero is bounded near zero by a constant times $|s|^{p-j}$.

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
2. A nonpolynomial with finite-dimensional span gives finitely many power and logarithmic moments on each line. On $s>0$ the profile is a finite sum of $s^\lambda P_\lambda(\log s)$ with polynomial $P_\lambda$ and $\operatorname{Re}\lambda>0$. Complex terms occur in conjugate pairs. The substitution $s=e^x$ turns dilation into translation, so the finite-dimensional translation theorem of Anselone and Korevaar gives this form. The binomial expansion of $(\log r+\log s)^k$ yields the moments. Ordinary polynomial terms with matching parity still contribute globally.
3. An infinite-dimensional span may admit a finite dilation relation, as in the example above. A polynomial right side can always be removed by taking dilation differences, as in Chapter 9.
4. In the DIP case every finite set of distinct positive radii is separated in that parity.

A nonzero continuous function with compact support is DIP. A polynomial sum of its dilations would have compact support and hence vanish. Choose the smallest dilation factor with nonzero coefficient. Its support extends farthest from zero. At a nonzero value sufficiently near that outer edge, every other term vanishes, a contradiction.

A nonconstant continuous real-valued periodic function on $\mathbb R$ is also DIP. A bounded polynomial must be constant. Take the smallest positive frequency with a nonzero Fourier coefficient in the original real curve. The smallest dilation factor with a nonzero coefficient produces a frequency below the lowest frequency of every other term. Averaging against that frequency over longer and longer intervals isolates its nonzero coefficient. The constant has zero average against that frequency.

</details>

<details>
<summary><strong>A collision at four radii with no proportional pair</strong></summary>

For $a=2,3$ use the example above with logarithm base $a$, taking exponent $p=1.3$ for $f_2$ and $q=2.1$ for $f_3$. Let $F=f_2+f_3$. The commuting dilations $D_aF(s)=F(as)$ satisfy $(D_2-2^p I)(D_3-3^q I)F=0$, since one factor annihilates each summand. In full,

$$F(6s)-3^q F(2s)-2^p F(3s)+2^p3^q F(s)=0.$$

Could $F(as)=cF(s)$ for some $a>1$? Iterating toward infinity gives $c=a^q$, since the cosine factors in the exponent are bounded and the larger power dominates. Iterating toward zero gives $c=a^p$. These disagree. Taking reciprocals rules out $0<a<1$ as well. Thus checking pairs of radii would miss this collision.

> **Badges:** `[NUMERICALLY CHECKED]`

The first experiment in `labs/verify_unified_theory_lab.py` tests the two-radius and four-radius identities at 1,200 positive inputs. For each, it divides the residual norm by the norm of the largest-radius column. Both relative errors are below $5\times10^{-13}$ in double precision.

</details>

The weights matter too. Restrict a sine probe on the integers to weights in $\pi\mathbb Z$ and every reading is zero. The table assumes that the weight can vary freely. In Chapter 9 we vary a second parameter, the bias, and see what changes when a hinge can move.

<a id="section-sources-and-contributions-for-chapter-8"></a>

#### Sources and contributions for Chapter 8

**What we contribute.** We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [8.1](#theorem-8-1) | [Pinkus, Proposition 3.1](https://doi.org/10.1016/j.indag.2012.10.004) and [Buhmann and Pinkus](https://doi.org/10.1006/aama.1998.0623) | Classify all silent contrasts by line, parity and a final tensor test |
| [8.2](#theorem-8-2) | [Analytic coefficients](https://arxiv.org/pdf/2309.00508#page=13) and [independence in a continuous integrable class](https://arxiv.org/pdf/1210.6825#page=13) | Allow a polynomial right side and a full one-sided expansion, even with all coefficients zero |
| Finite span | [Anselone and Korevaar](https://doi.org/10.1090/S0002-9939-1964-0169048-7) | Change variables from radius to log radius before applying the translation theorem |

[Derivations and checks for Chapter 8](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/08.md)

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

<a id="section-chapter-9-what-biases-and-gates-change"></a>

## Chapter 9 · What Biases and Gates Change
<a id="section-moving-the-hinge-multiplying-features-and-adding-a-layer"></a>

### *Moving the hinge, multiplying features and adding a layer*

[Sources and contributions](#section-sources-and-contributions-for-chapter-9)

Return to the two batches $(1,3)$ and $(2,2)$. A ReLU at zero gives the same average for both. Move the hinge to 2. Now $(x-2)_+$ returns $(0,1)$ on the first batch and $(0,0)$ on the second. The averages differ by $1/2$.

Could we have reached the same result by stacking more ReLU layers with no bias? What if we multiplied the original output by $x$? The answers depend on which parts of the input geometry these operations preserve.

<a id="section-moving-a-threshold-between-two-projections"></a>

#### Moving a threshold between two projections

Appending one coordinate lets us write the affine input as a dot product,

$$w^\top v+b=(w,b)^\top(v,1).$$

This is **affine lifting**. The points 1 and 2 on the same ray become $(1,1)$ and $(2,1)$ on different lines through zero. In general, $(v_2,1)=\lambda(v_1,1)$ forces $\lambda=1$ and $v_2=v_1$. Even the old origin moves to a nonzero point.

> **Badges:** `[PROVED]`

Each lifted line now contains just one data point. A continuous nonpolynomial activation must have at least one nonpolynomial centered parity part on $\mathbb R$. On any line with nonzero mass, a single rescaled copy of that part would have to be a polynomial by Theorem 8.1. This is impossible. Thus on every finite set,

$$\bigcap_{b\in\mathbb R} K_{\phi(\cdot+b)}(V)=\{0\}.$$

This conclusion allows the weights and biases to vary independently. It says that for each nonzero contrast some choice of parameters works. It also follows on finite sets from the [nonpolynomial approximation theorem](https://doi.org/10.1016/S0893-6080%2805%2980131-5). Fixing the bias changes the question.

<a id="section-does-a-single-fixed-bias-suffice"></a>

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

For a continuous activation the condition is $\phi(b)\ne0$ together with DIP on $\mathbb R$ for both centered parity profiles of $\psi_b$. Sufficiency follows from Theorem 8.1. Necessity of $\phi(b)\ne0$ follows by testing the origin.

Suppose one profile $f$ fails DIP. There are distinct positive $r_i$ and a nontrivial relation $\sum_i a_i f(r_i s)=P(s)$ with $P$ a polynomial of degree at most $m$, where we can take $m=0$ if $P=0$. Apply $\prod_{j=0}^{m}(D_2-2^j I)$ to both sides, with $D_2 h(s)=h(2s)$. Each factor removes a power of $s$. The resulting left side is a sum of dilations equal to zero. The largest radius with nonzero coefficient contributes a unique largest new dilation, so the relation remains nontrivial.

After combining equal radii, the new coefficients sum to zero because the product contains $D_2-I$. For an even profile, split each coefficient equally between the two ends of its diameter. For an odd profile, put half at one end and its negative at the other. These masses have zero total, the other parity cancels and the selected profile gives zero. Separation therefore fails on the constructed set. A particular prescribed set may still admit separation.

</details>

<a id="section-the-extra-measurement-supplied-by-a-gate"></a>

#### The extra measurement supplied by a gate

First try a multiplication on the opening example. Along the positive ray, $x\operatorname{ReLU}(x)=x^2$. The signed reading changes from $1-4+3=0$ to $1-8+9=2$.

For a general gate $g$, the same calculation works by moving the factor onto the mass,

$$\sum_v t_v\,g(v)\phi(w^\top v)=\sum_v (g(v)t_v)\phi(w^\top v).$$

> **Badges:** `[PROVED]`

The gating pullback (`silent_gate_iff` in Lean) lets us use the old activation test with new masses. Write $g_u(v)=u^\top v$ and $(g_u\odot t)_v=g_u(v)t_v$. The gate changes sign at the opposite point, so

$$P_v(g_u\odot t)=(u^\top v)D_v(t),\qquad D_v(g_u\odot t)=(u^\top v)P_v(t).$$

Its first moment is $M_1(g_u\odot t)=M_2(t)u$, where $M_2(t)=\sum_v t_v vv^\top$. More generally, a linear gate contracts one index of the next higher moment with $u$.

A bias-free SwiGLU unit multiplies SiLU by this linear gate, as in [Shazeer’s formulas](https://arxiv.org/pdf/2002.05202#page=2). GEGLU uses GELU in its place. The ungated families test $P$ and $M_1$. With $u$ and $w$ varying independently, their gated versions therefore test $D$ and $M_2$. For a single fixed $u$ the weaker conditions $(u^\top v)D_v=0$ for every pair and $M_2u=0$ suffice and are necessary.

What if the network keeps both the ungated and gated features? Suppose an antipodal pair passes the two sum tests $P_v(t)=P_v(g\odot t)=0$. When can either mass be nonzero?

<details>
<summary><strong>Solve the two equations for one pair</strong></summary>

The equations are $t_v+t_{-v}=0$ and $g(v)t_v+g(-v)t_{-v}=0$. Substitution gives $(g(v)-g(-v))t_v=0$. If the gate takes different values at the two ends, both masses vanish. If it takes equal values, the second equation adds no restriction on this pair.

On a finite set we can choose $u$ outside the finitely many hyperplanes $u^\top v=0$ for nonzero $v$. The ungated SiLU family together with this one fixed gate applied to the same family then tests every nonzero mass (`antipodal_complement_sum` in Lean). The analogous calculation for pair differences is `antipodal_complement_diff`. At the origin SiLU still returns zero.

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

> **Badges:** `[COUNTEREXAMPLE]`

The second moment is $8+2a$, so $a=-4$. The total is $2+2a+c$, giving $c=6$. Every antipodal difference already vanishes. Thus the weights $(1,-4,6,-4,1)$ are silent for every SwiGLU.

An ELU with parameter 1 and unit weight reads

$$(e^{-2}-1)-4(e^{-1}-1)-4+2=1+e^{-2}-4e^{-1}\approx-0.33618.$$

Squared ReLU also misses this contrast. On each ray the outer mass contributes $4$ times the response at the inner point, exactly canceling the inner mass of $-4$.

Now reverse just the signs on the right and set the center to zero. The masses in order are $(1,-4,0,4,-1)$. Each ray still balances for squared ReLU. The antipodal differences are now $8$ and $-2$, so SwiGLU sees the contrast. In fact $F(x)=x\operatorname{SiLU}(x)$ gives $4\tanh(1/2)-4\tanh(1)\approx-1.19791$. Even the identity responds, with first moment 4.

On these five positions we have proved strict inclusions,

$$K_{\rm ELU}\subsetneq K_{\rm SwiGLU}\subsetneq K_{\rm ReLU^2}.$$

ELU misses only the origin, which both other families miss too. Any contrast silent for SwiGLU has $M_2=0$ and every $D_v=0$, so it passes both tests for squared ReLU. The two examples show that neither inclusion can be reversed.

</details>

<a id="section-a-second-hidden-layer"></a>

#### A second hidden layer

One ReLU layer missed the two triangles in [Figure 7.3](#figure-geometry). A second layer can distinguish them. It can make a narrow sector that contains just the vertex $(1,0)$.

<a id="figure-ray_wall"></a>

**[Figure 9.1 · Can a second ReLU layer pick out just one vertex?](#figure-ray_wall)**

![Use the six vertices of Figure 7.3. From the positive parts of x, −x, y and −y in the first hidden layer, form F(x, y) = ReLU(x − |y|) in the second.](figures/ray_wall.png)

At v = (1, 0) the probe returns 1. At the other five vertices it returns zero. Now put +2 at v and −1 at 2v. Every bias-free ReLU network gives 2F(v) − F(2v) = 0, however many layers we use.

Every linear layer and every ReLU satisfies $F(rx)=rF(x)$ for $r\ge0$. This positive homogeneity survives composition (`pos_homog_comp` in Lean). On a ray with unit direction $u$ the total response is therefore

$$\sum_{r>0} t_{ru}F(ru)=F(u)\sum_{r>0} r\,t_{ru}.$$

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

If each weighted ray sum vanishes, every bias-free ReLU network built from these layers is silent (`pos_homog_ray_blind`). In particular the two opening batches remain indistinguishable by their mean outputs at any depth. The five-layer calculation in `labs/verify_unified_theory_lab.py` checks the doubling identity on two opposite rays.

<details>
<summary><strong>How to isolate any one of finitely many rays</strong></summary>

Choose the desired unit direction $u$ and an orthonormal basis $e_1,\ldots,e_{d-1}$ of its perpendicular space. Consider

$$F(x)=\left(u^\top x-C\sum_{j=1}^{d-1}|e_j^\top x|\right)_+.$$

On $u$ the answer is 1 and on $-u$ it is zero. Every other represented unit direction has a strictly positive sum of absolute projections. Choose $C$ larger than the finitely many ratios of positive $u$-projection to that sum. Then the output is zero on every other represented ray.

The first hidden layer computes positive and negative parts of each projection, using both signs of each weight vector. Their sums give absolute values and their differences give signed projections. The second layer computes the displayed ReLU. Thus two hidden layers of sufficient width can test each ray sum separately, even when different lines' first moments cancel.

</details>

For SiLU or GELU two hidden layers suffice to test every nonzero point. Choose $w$ so that the projections $p_v=w^\top v$ are distinct and nonzero on the nonzero inputs. Again we need only avoid finitely many hyperplanes. The first layer returns

$$\bigl(\phi(p_v),\phi(-p_v)\bigr).$$

The difference of the coordinates equals $p_v$, so these vectors are distinct. Their sum is strictly positive for $p_v\ne0$, so no two are antipodes. Each pair sum in the second layer now contains just one mass. Chapter 8 shows that the second layer can detect every such sum.

These are existence results. A very small positive bias suffices for the ReLU argument with unrestricted weights. If we sample the weights on a grid, we may miss every weight that separates the opening batches. Chapter 10 computes the width of that interval.

<a id="section-a-trained-network-with-a-blind-spot"></a>

#### A trained network with a blind spot

So far we have chosen the points and the weights. Now let a network choose its own weights on real images. Does a blind spot ever limit what it can learn?

Show a network images of two different handwritten digits, A and B. Ask whether A shows the larger digit. A natural design subtracts the images and scores $x=A-B$. A positive score means yes. Swapping the images turns $x$ into $-x$ and must reverse the answer. Since a zero input should give a zero score, it is tempting to drop the biases.

Use one hidden layer of ReLU units with no bias. How much will it improve on logistic regression, which has no hidden layer at all? Guess before you read the table.

Chapter 7 gives the answer. ReLU is $s/2$ plus an even function, so the whole network computes $f(x)=L(x)+E(x)$ with $L$ linear and $E(-x)=E(x)$. The answers we want are odd. The even part pushes both orders of a pair toward the *same* answer, so whatever it does for one order it undoes for the other. SiLU and GELU also have odd part $s/2$, so the same argument applies to them.

<details>
<summary><strong>Why the even part cannot lower the loss</strong></summary>

Take one question $x$ with the correct sign $y=\pm1$. The swapped question is $-x$ with sign $-y$. Write $\ell(m)=\log(1+e^{-m})$ for the logistic loss at margin $m$. The two margins are $yL(x)+yE(x)$ and $yL(x)-yE(x)$. Since $\ell$ is convex, their average loss is at least the loss at the average margin,
$$\frac{\ell(yL+yE)+\ell(yL-yE)}2\ge\ell(yL).$$
Delete the even part and the loss on the two orders cannot rise. What remains is a linear rule. So if every question appears in both orders, then for each network of this kind some linear rule has a training loss at least as low. The width of the hidden layer never enters.

</details>

> **Badges:** `[EMPIRICAL]`

We trained nine models, with ten random starts each. The pairs came from 1,200 images for training and 597 other images for testing. Every pair appeared in both orders. Lower loss is better. The table gives medians on 5,000 test pairs.

| Model | Log loss | Right | Right in both orders |
|---|---:|---:|---:|
| Logistic regression, no hidden layer | 0.427 | 80.4% | 80.4% |
| 64 ReLU units, no bias | 0.429 | 80.2% | 79.3% |
| 256 ReLU units, no bias | 0.430 | 80.2% | 79.5% |
| 64 SiLU units, no bias | 0.429 | 80.2% | 79.8% |
| 64 GELU units, no bias | 0.429 | 80.2% | 79.7% |
| 64 ReLU units with biases | 0.227 | 90.8% | 89.3% |
| Two ReLU layers, no bias | 0.186 | 93.1% | 90.8% |
| 64 tanh units, no bias | 0.190 | 92.8% | 92.8% |
| 32 SwiGLU units, no bias | 0.182 | 93.7% | 92.5% |

**Four networks learned nothing from their hidden layer.** They match logistic regression, and four times as many units did not help. Each way out from this part worked. Adding biases, adding a layer, using a curve with a bent odd part or adding a gate cut the loss to about half. Those four networks have nearly the same number of weights as the 64-unit networks that failed.

**When should you check for this?** Check whenever swapping two items negates the input and must reverse the answer. Comparing two items by the difference of their features is the usual case. If the network has one hidden layer with no biases and no gates, fit logistic regression to the same inputs. If it does as well, the hidden layer is not helping.

This is one small dataset and a set of small networks. The argument in the box is general, but the sizes of the gains belong to this experiment. [Run it or inspect all ninety fits](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/comparison).

<a id="section-sources-and-contributions-for-chapter-9"></a>

#### Sources and contributions for Chapter 9

**What we contribute.** We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers. A digit comparison shows the same restriction in nine trained models.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Variable bias | [Leshno and colleagues](https://doi.org/10.1016/S0893-6080%2805%2980131-5) | Lift the finite point set by one coordinate |
| Fixed shift | [Ridge uniqueness](https://doi.org/10.1016/j.indag.2012.10.004) | Test both parity profiles and the value at the origin |
| Linear gate | [GLU](https://proceedings.mlr.press/v70/dauphin17a/dauphin17a.pdf) and [SwiGLU](https://arxiv.org/pdf/2002.05202#page=2) | Identify the antipodal sums and moments that change after gating |
| Depth | [Positive homogeneity](https://arxiv.org/pdf/2308.02836#page=6) | Isolate a chosen ray with a finite two-layer network |
| Training on swapped pairs | [Zhang, Saxe and Latham](https://arxiv.org/abs/2406.12615) | Extend the linear limit to SiLU and GELU and test four ways out on handwritten digits |

[Derivations and checks for Chapter 9](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/09.md)

##### Earlier and related work

- [Moshe Leshno, Vladimir Ya. Lin, Allan Pinkus and Shimon Schocken (1993), Multilayer feedforward networks with a nonpolynomial activation function can approximate any function](https://doi.org/10.1016/S0893-6080%2805%2980131-5). The main density theorem with variable thresholds implies separation on any finite set for continuous nonpolynomial activations. With only finitely many points, a dense linear subspace of the response vectors already spans the whole space.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). The discussion after Theorem 2 explicitly appends a constant coordinate to make distinct inputs nonproportional. This is the lifting used in ACT.2a. A fixed offset gives a different family of probes.
- [Yann N. Dauphin, Angela Fan, Michael Auli and David Grangier (2017), Language Modeling with Gated Convolutional Networks](https://proceedings.mlr.press/v70/dauphin17a.html). Section 2 introduces the gated linear unit as a product of two branches. The multiplication of the signed masses by a fixed gate is the dual description of that operation.
- [Yedi Zhang, Andrew Saxe and Peter E. Latham (2025), When Are Bias-Free ReLU Networks Effectively Linear Networks?](https://arxiv.org/abs/2406.12615). The authors show that a bias-free ReLU network with one hidden layer can express no odd function except a linear one. They also study when such networks train like linear ones on symmetric data. The digit comparison is an example of that setting.
- [Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). The source of the images. We compare pairs of images from the copy in scikit-learn.
- [Noam Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). The GLU variants include GEGLU and SwiGLU. The chapter analyzes their bias-free form with independently variable linear projections.
- [Stefan Bamberger, Reinhard Heckel and Felix Krahmer (2023), Approximating Positive Homogeneous Functions with Scale Invariant Neural Networks](https://arxiv.org/abs/2308.02836). Theorem 2.5 covers the approximation of continuous positively homogeneous functions with at least two hidden layers, including bias-free ReLU. On a finite set this gives separation between distinct oriented rays subject to the homogeneity constraint.

---

<a id="chapter-10"></a>

<a id="section-chapter-10-why-a-weak-signal-is-easy-to-miss"></a>

## Chapter 10 · Why a Weak Signal Is Easy to Miss
<a id="section-probe-gain-rare-inputs-small-biases-and-rmsnorm"></a>

### *Probe gain, rare inputs, small biases and RMSNorm*

[Sources and contributions](#section-sources-and-contributions-for-chapter-10)

Give a ReLU a fixed bias of $0.01$. Try weights $0,\pm0.02,\pm0.04,\ldots$ on the batches $(1,3)$ and $(2,2)$. Every weight in that list gives equal averages. But at $w=-0.005$ the first batch gives outputs $(0.005,0)$ and the second gives $(0,0)$.

Chapter 9 says a separating weight exists. To find it we need to know how wide a range of weights works. To use it on noisy data we also need to know how large the response is relative to variation in the measurements.

<a id="section-the-width-of-the-useful-interval"></a>

#### The width of the useful interval

For $b>0$ write $w=-bu$. The signed reading from the three points is

$$A_b t(-bu)=b\bigl[(1-u)_+-2(1-2u)_++(1-3u)_+\bigr].$$

As $u$ increases the three arguments cross zero at $1/3$, $1/2$ and 1. Checking which terms remain gives

| Value of $u$ | Reading divided by $b$ |
|---|---:|
| $u\le1/3$ | $0$ |
| $1/3<u\le1/2$ | $3u-1$ |
| $1/2<u<1$ | $1-u$ |
| $u\ge1$ | $0$ |

> **Badges:** `[PROVED]`

The reading is a triangle of height $b/2$ over $-b<w<-b/3$. For a uniform draw from $[-1,1]$ and $0<b\le1$, the chance of hitting it is $b/3$. At $b=0.01$ that is one draw in 300 on average. A grid can miss it indefinitely.

If the weights are drawn independently, the chance that all $m$ miss is $(1-b/3)^m$. At $b=0.01$ it takes 898 draws to get the miss probability below 5%. A fixed grid can keep missing forever.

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

<a id="section-best-fit-with-one-probe"></a>

#### Best fit with one probe

If we multiply every observation from a probe by 10, its covariance with the target scales by 10 and its variance by 100. Squared correlation stays fixed. We use this **normalized gain** to compare probes measured in different units.

Fix $n$ design points and use $\langle u,v\rangle=n^{-1}\sum_i u_i v_i$. Center the target $g$ and scale it to variance one. Do the same for a nonconstant feature $h_\omega(X)=\phi(w^\top X+b)$, where $\omega=(w,b)$. Call the resulting feature $a_\omega$. Its gain on the target is

$$G_\omega(g)=\langle g,a_\omega\rangle^2.$$

The average gain for probes drawn from a law $\mu$ is $\langle g,C_\phi g\rangle$, where the operator $C_\phi$ averages projections onto their directions,

$$C_\phi g=\mathbb E_{\omega\sim\mu}\big[a_\omega\langle a_\omega,g\rangle\big].$$

For a sample interpretation, suppose $Y_i=\theta g_i+\varepsilon_i$. Given the design, take independent mean-zero errors of variance $\sigma^2>0$. Choose a probe independently of these errors and compute $\langle a_\omega,Y\rangle$. Conditional on the probe, its mean is $\theta\langle a_\omega,g\rangle$ and its variance is $\sigma^2\sum_i a_{\omega,i}^2/n^2=\sigma^2/n$. Thus its squared signal-to-noise ratio is $n\theta^2G_\omega(g)/\sigma^2$. If we select the probe by searching for a large correlation on these same noisy responses, that variance calculation no longer justifies the selection.

<details>
<summary><strong>How a small bias affects the weakest contrast on seven points</strong></summary>

Give $V_7=\{-3,\ldots,3\}$ and $w\in[-1,1]$ their uniform laws. Write $A_bt(w)=\sum_{x\in V_7}t_x(wx+b)_+$, with Euclidean input norm and root mean square output norm. Let $C_b$ be the preceding operator for ReLU at fixed bias $b$, standardizing each feature over $V_7$ and ignoring $w=0$ of measure zero. As $b\downarrow0$,

$$s_{\min}(A_b)=\Theta(b^{3/2}),\qquad \lambda_{\min}(C_b|_{\mathbf 1^\perp})=\Theta(b).$$

For the upper bounds use the opening contrast, extended by zeros on the other points and rescaled to unit norm in each calculation. Its raw squared reading averages to a constant times $b^3$. The standardized reading also vanishes outside the same interval because the contrast has zero total. Inside, normalized gain is at most 1. The interval has probability $b/3$.

To get lower bounds, restrict the weights to $|w|\le 2b$. Set $s=w/b$. On $[-2,2]$ the seven functions $(1+sx)_+$ are linearly independent. Six have distinct interior corners, so a zero combination must have zero coefficient at each slope change. The seventh is constant. Their Gram matrix is positive definite, with a smallest eigenvalue independent of $b$. A factor $b^2$ from squaring the amplitude and $b$ from the interval length give the raw lower bound.

Standardizing removes the common factor $b$ in the amplitude. Centering projects the feature vectors onto the space of zero-total contrasts, which they still span. The resulting Gram matrix is positive definite there, so the remaining interval factor gives a lower bound of order $b$.

On a symmetric grid of step $\Delta$ containing zero and at least two positive weights, the raw rank is exactly five for $0<b\le\Delta$. For $w>0$ the vector is $wx_+ + b\mathbf1_{x\ge0}$, and two such weights span both terms. Negative weights give $(-x)_+$ and $\mathbf1_{x\le0}$. Zero adds the constant vector. These five vectors are independent on $V_7$, as can be checked first on the positive points, then the negative points, then zero.

</details>

<a id="section-three-targets-on-the-same-three-points"></a>

#### Three targets on the same three points

Let $X$ be uniform on $\{-1,0,1\}$. A probe $h$ takes only three values. Its slope and bend are

$$A=\frac{h(1)-h(-1)}{2},\qquad B=\frac{h(1)+h(-1)}2-h(0).$$

On these points $h(X)=h(0)+AX+BX^2$. The centered directions $X$ and $X^2-2/3$ are orthogonal with variances $2/3$ and $2/9$. The third target, $\mathbf1_{X=1}$, equals $(X+X^2)/2$. For any nonconstant probe put $D=3A^2+B^2$. Squared correlations with the three targets are

$$\rho_{\rm odd}^2=\frac{3A^2}{D},\qquad \rho_{\rm even}^2=\frac{B^2}{D},\qquad \rho_{\rm right}^2=\frac{(3A+B)^2}{4D}.$$

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

ReLU has $A=B=1/2$, so $D=1$. That gives $3/4$ for the slope, $1/4$ for the bend and 1 for the right endpoint. Lean checks the three identities in `three_point_identities`.

| Probe at unit weight | Odd | Even | Right endpoint |
|---|---:|---:|---:|
| ReLU | 0.7500 | 0.2500 | **1.0000** |
| tanh or sigmoid | **1.0000** | 0.0000 | 0.7500 |
| SiLU | 0.9335 | 0.0665 | 0.9325 |
| GELU | 0.8655 | 0.1345 | 0.9782 |
| SwiGLU, $X\operatorname{SiLU}(X)$ | 0.3905 | 0.6095 | 0.8677 |
| Square, $X^2$ | 0.0000 | **1.0000** | 0.2500 |

The odd and even scores add to one because they partition the variance of the centered probe. The last column asks about a different direction in that same plane.

<a id="section-what-can-one-percent-of-the-inputs-change"></a>

#### What can one percent of the inputs change?

Give $X$ a random sign independent of its magnitude. Use both signs equally often, and set $|X|=1$ with probability $1-\eta$ and $|X|=R$ with probability $\eta=0.01$. At $R=100$ the rare group contributes 100 to the second moment while the rest contributes $0.99$.

> **Badges:** `[PROVED]`

For the target $\operatorname{sign}(X)$, put $m_j=\mathbb E|X|^j$. ReLU has mean $m_1/2$, second moment $m_2/2$ and covariance $m_1/2$ with the sign. Therefore

$$\rho_{\rm ReLU}^2=\frac{m_1^2}{2m_2-m_1^2}\longrightarrow\frac{\eta}{2-\eta}\quad(R\to\infty).$$

The odd probe $\tanh(aX)$ has squared correlation $(\mathbb E\tanh(a|X|))^2/\mathbb E[\tanh^2(a|X|)]$. As $a$ and $R$ both tend to infinity this approaches 1. The ratio of squared correlations approaches $(2-\eta)/\eta=199$.

At slope one and $R=100$ the ratio is about 50. Change the target to centered magnitude and the same tanh probe has correlation zero by symmetry. ReLU still responds. [Problem 3.3](#problem-3-3) computes both comparisons.

<a id="section-the-turn-of-a-short-key"></a>

#### The turn of a short key

[Qwen3](https://arxiv.org/pdf/2505.09388#page=3) normalizes queries and keys. This is a different use of normalization from standardizing an entire feature across inputs. For a key $k$ in dimension $d$, write RMSNorm before its learned gains as

$$N(k)=\frac{k}{r(k)},\qquad r(k)=\sqrt{\|k\|_2^2/d+\epsilon}.$$

For $r(k)>0$, a small step $h$ changes the denominator to first order by $Dr(k)h=k^\top h/(d\,r(k))$. The quotient rule gives the Jacobian

$$DN(k)=\frac{I}{r(k)}-\frac{kk^\top}{d\,r(k)^3}.$$

For a tangent step $k^\top h=0$, so only the first term acts. For a radial step parallel to $k$, the two terms nearly cancel when $\epsilon$ is small relative to $\|k\|^2/d$. The remaining gain is $\epsilon/r(k)^3$.

<a id="figure-fig05_outliers_rmsnorm"></a>

**[Figure 10.1 · What happens to the same sideways error on a smaller key?](#figure-fig05_outliers_rmsnorm)**

![Draw a circle centered at zero through the tip of the key. From the tip, draw two equal steps, one tangent to the circle and one along the outward radius.](figures/fig05_outliers_rmsnorm.png)

For a tangential perturbation, reducing the stabilized RMS from 1 to 0.1 multiplies the local gain by ten. The radial gain is ε/r³ and vanishes at zero stabilizer for a nonzero key.

A learned gain vector $\gamma$ changes the derivative to $\operatorname{diag}(\gamma)DN(k)$. To assess the effect on attention, follow the perturbation one step further. With a fixed query $q$, the first-order change of its dot product with the normalized key is $q^\top\operatorname{diag}(\gamma)DN(k)h$. Even an amplified error can be perpendicular to that query. [Chapter 17](#chapter-17) measures how much the output actually changes.

<a id="section-sources-and-contributions-for-chapter-10"></a>

#### Sources and contributions for Chapter 10

**What we contribute.** We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Narrow response | [Random feature sampling](https://jmlr.org/papers/v18/15-178.html) | Compute the hit probability and integrated square of one contrast |
| Three-point targets | [Odd and even components](https://arxiv.org/pdf/2406.12615#page=4) | Compare squared correlations for slope, bend and endpoint |
| Normalized keys | [RMSNorm, Eq. 4](https://arxiv.org/pdf/1910.07467#page=3) and [Qwen3, §2](https://arxiv.org/pdf/2505.09388#page=3) | Separate tangential changes from radial changes |

[Derivations and checks for Chapter 10](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/10.md)

##### Earlier and related work

- [Francis Bach (2017), On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions](https://jmlr.org/papers/v18/15-178.html). Section 2, especially the integral-operator factorization on page 5, gives the operator construction for random features. The chapter applies it to centered, variance-normalized scalar probes.
- [Biao Zhang and Rico Sennrich (2019), Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). The RMSNorm definition and its gradient analysis precede this exercise. The displayed Jacobian differentiates the stabilized map before the learned gain.
- [Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar and Yuxuan Chen (2020), Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245). The attention modification normalizes queries and keys by their Euclidean lengths with a learned logit scale. It provides context for angular sensitivity. Its scaling differs from the stabilized RMS map in Exercise 3.4.
- [Mostafa Dehghani et al. (2023), Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442). The query-key normalization intervention uses LayerNorm for training stability. An RMS-only Jacobian applies to architectures that specifically use RMS normalization.
- [Qwen Team (2025), Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). Section 2 describes Qwen3 pre-normalization and QK-Norm. The trace share and quantization effects in Chapter 17 belong to the book’s own experiment.

---

<a id="chapter-11"></a>

<a id="section-chapter-11-curvature-frequencies-and-hidden-interactions"></a>

## Chapter 11 · Curvature, Frequencies, and Hidden Interactions
<a id="section-hinge-responses-hermite-polynomials-and-walsh-coefficients"></a>

### *Hinge responses, Hermite polynomials and Walsh coefficients*

[Sources and contributions](#section-sources-and-contributions-for-chapter-11)

In Chapter 10 we varied the weight and held a tiny bias fixed. This time hold the weight at 1 and slide the hinge of $(x-s)_+$ to the right. Follow the difference between the two batches from Chapter 7 as each input crosses the hinge.

<a id="figure-hinge_sweep"></a>

**[Figure 11.1 · Where can a hinge detect the balanced ray?](#figure-hinge_sweep)**

![Put masses +1, −2, +1 at 1, 2, 3. At threshold 1.5 the three hinge values are 0, 0.5 and 1.5, so H(1.5) = 0.5. The sum is 1 at 2 and zero outside [1, 3].](figures/hinge_sweep.png)

The graph of H is a tent with base 2 and height 1. Its area is 1. A function with constant curvature 2, such as x², therefore has weighted sum 2.

The difference of the two batch totals is a tent,

$$H(s)=(1-s)_+-2(2-s)_++(3-s)_+=(1-|s-2|)_+.$$

Direct substitution for the square function confirms the prediction in the figure, $1^2-2(2^2)+3^2=2$. For a curve whose second derivative varies across the tent, we must weight each strip of area separately.

<a id="section-area-weighted-by-curvature"></a>

#### Area weighted by curvature

Choose a direction $w$ and project each input to $z=w^\top x$. Denote the resulting signed masses by $\nu_w$. For finite data, integrating against $\nu_w$ means summing with those weights. Suppose the total mass and first projected moment vanish,

$$\int d\nu_w=0,\qquad \int z\,d\nu_w(z)=0.$$

Take $a$ below all projected points. For a twice continuously differentiable activation, integrating twice gives

$$\phi(z)=\phi(a)+(z-a)\phi'(a)+\int_a^\infty (z-s)_+\phi''(s)\,ds.$$

> **Badges:** `[PROVED]`

The first two terms disappear in the signed sum. Interchanging the sum and the integral leaves the hinge response $H_w(s)=\int(z-s)_+\,d\nu_w(z)$ inside. Above the last point every hinge is zero. Below the first point every hinge is linear and the moment conditions make the sum zero. We may therefore extend the integral over the whole line,

$$\int \phi(z)\,d\nu_w(z)=\int H_w(s)\phi''(s)\,ds.$$

This is the order-two Peano kernel formula, applied here to each projection (Radon curvature transfer). It holds for compactly supported finite signed measures. At a corner include the jump in slope as a point mass. More generally, for a continuous activation whose distributional second derivative is a locally finite signed measure, the right side is $\int H_w(s)\,d\phi'(s)$. In the same sense $H_w''=\nu_w$.

| Activation | Curvature | Effect on a hinge sweep |
|---|---|---|
| ReLU with offset $b$ | Unit mass at $-b$ | Reads $H_w(-b)$ |
| Softplus | $\sigma'(s)$ | Averages with positive, symmetric weights |
| Sigmoid and tanh | Odd, negative for $s>0$ | Subtract opposite sides |
| GELU | $(2-s^2)\varphi(s)$ | Adds the center and subtracts the tails |
| Exponential | $e^s$ | Gives greater weight to larger projections |

> **Badges:** `[NUMERICALLY CHECKED]`

Here $\sigma$ is the logistic sigmoid and $\varphi$ the standard normal density. The third experiment in `labs/verify_unified_theory_lab.py` uses the [sixth pattern from Chapter 9](#section-can-the-swiglu-and-elu-rows-disagree). The masses $(1,-4,6,-4,1)$ give a piecewise linear sweep with heights $(0,1,-2,1,0)$ at $-2,-1,0,1,2$. The positive and negative areas cancel, so a constant curvature gives zero. Weight the sweep by the GELU curvature instead and the integral is about $-0.82176$. The script compares it with the direct signed sum.

For a sign check on the original three points, take the tent on $[1,3]$. The tanh curvature is strictly negative there. This explains the negative reading we computed in Chapter 7.

Move the three points two units left without changing their masses. What happens to the tanh and ReLU readings?

<details>
<summary><strong>Center the tent at zero</strong></summary>

The tent becomes $(1-|s|)_+$. Its product with the odd tanh curvature is odd, so the integral is zero. ReLU samples the peak and gives 1. Direct evaluation at $-1,0,1$ agrees. An odd signed contrast with zero first moment has a different property. It gives zero against ReLU because the $|s|/2$ part cancels in opposite pairs and the $s/2$ part sums to zero.

</details>

<a id="section-degrees-under-a-gaussian-input"></a>

#### Degrees under a Gaussian input

When the inputs follow a known probability law, we can ask how a feature correlates with particular targets. For $X\sim\mathcal N(0,I_d)$ and $\|w\|=1$, the projection $Z=w^\top X$ is standard normal. Its first three orthonormal Hermite polynomials are

$$h_0(z)=1,\qquad h_1(z)=z,\qquad h_2(z)=(z^2-1)/\sqrt2.$$

For example, $\mathbb E Z^2=1$ and $\mathbb E Z^4=3$, so $Z^2-1$ is centered with variance 2. It is perpendicular to $Z$ by symmetry. The next direction is $h_3(z)=(z^3-3z)/\sqrt6$. Subtracting $3z$ removes the correlation of $z^3$ with $z$.

In general $h_k=\operatorname{He}_k/\sqrt{k!}$ using the probabilists' Hermite polynomials. Write $c_k=\mathbb E[\phi(Z)h_k(Z)]$. For a square-integrable probe and target the expansion gives

$$\mathbb E[g(X)\phi(Z)]=\sum_{k\ge0}c_k\,\mathbb E[g(X)h_k(Z)].$$

For a smooth probe, Gaussian integration by parts gives $c_k=\mathbb E[\phi^{(k)}(Z)]/\sqrt{k!}$ when the integrals exist and the boundary terms vanish. For ReLU, its linear odd part immediately gives $c_1=1/2$ and $c_3=c_5=\cdots=0$. Its even coefficients persist. For the sigmoid and tanh every positive even order vanishes and every odd order survives. The constant term is $1/2$ for the sigmoid and zero for tanh.

<details>
<summary><strong>Computing the ReLU coefficients</strong></summary>

The standard normal density satisfies $\operatorname{He}_k(z)\varphi(z)=(-1)^k\varphi^{(k)}(z)$. On the positive half-line ReLU equals $z$. For $k\ge2$, integrating by parts gives

$$c_k=\frac{(-1)^k}{\sqrt{k!}}\int_0^\infty z\varphi^{(k)}(z)\,dz=\frac{(-1)^k\varphi^{(k-2)}(0)}{\sqrt{k!}}.$$

Odd derivatives at zero vanish. Expand $e^{-z^2/2}$ to read off the even derivatives. For $m\ge1$ this yields

$$c_{2m}=\frac{(-1)^{m-1}(2m-3)!!}{\sqrt{2\pi(2m)!}}.$$

The double factorial multiplies the positive odd integers through $2m-3$, with empty product 1. Stirling's formula gives $|c_{2m}|\asymp m^{-5/4}$. The constant term is $\mathbb E Z_+=1/\sqrt{2\pi}$. The formula and decay rate appear in [Zhou and Ge, Lemma A.1](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf#page=14).

</details>

[Goel and colleagues, Remark A.11](https://arxiv.org/pdf/2006.12011#page=23) report numerical evidence for the odd sigmoid coefficients and leave their nonvanishing unproved there. The next calculation determines their signs.

<details>
<summary><strong>Why every odd sigmoid coefficient is nonzero</strong></summary>

Odd symmetry after centering rules out even degrees. To check the odd degrees we use a Fourier integral. With $\widehat f(\xi)=\int e^{-i\xi x}f(x)\,dx$, substitute $u=\sigma(x)$. The beta integral gives

$$\widehat{\sigma'}(\xi)=\int_0^1 u^{-i\xi}(1-u)^{i\xi}\,du=|\Gamma(1+i\xi)|^2>0.$$

The gamma function has no zeros. Each pair of derivatives of $\sigma'$ multiplies its Fourier transform by $-\xi^2$. Averaging against the standard normal density then gives

$$\mathbb E[\sigma^{(2m+1)}(Z)]=\frac{(-1)^m}{2\pi}\int_{\mathbb R}\xi^{2m}\widehat{\sigma'}(\xi)e^{-\xi^2/2}\,d\xi.$$

The integral is strictly positive, so each odd coefficient is nonzero. Since $\tanh x=2\sigma(2x)-1$, its derivative also has a strictly positive Fourier transform and the same argument applies.

</details>

Whitening alone sets the covariance. A fair random sign already has mean zero and variance one, yet $X^2=1$ identically. Its second Hermite direction vanishes. For binary inputs we return to the Walsh basis from [Chapter 4](#chapter-4).

<a id="section-a-gate-and-a-three-way-interaction"></a>

#### A gate and a three-way interaction

On the uniform binary cube each $X_i$ is an independent random sign. The Walsh coefficient for a set $S$ is the average of the feature times $\chi_S(X)=\prod_{i\in S}X_i$. Averaging over one sign with its multiplier takes a finite difference,

$$\mathbb E_{X_i}[X_i\phi(z+w_i X_i)]=\frac{\phi(z+w_i)-\phi(z-w_i)}2=\delta_{w_i}\phi(z).$$

> **Badges:** `[PROVED]`

Repeat for all signs in $S$, then average over those left over,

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

<a id="section-check-the-coefficients-by-enumeration"></a>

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

> **Badges:** `[NUMERICALLY CHECKED]`

At $a=0.01$ the two nonzero coefficients are about $-2.00\times10^{-6}$ and $5.00\times10^{-5}$. At $a=0.005$ they are about $-2.50\times10^{-7}$ and $1.25\times10^{-5}$. The ReLU residual is within rounding error of zero.

Only the SiLU argument was scaled. Multiplying the $X_1$ branch by $a$ as well would restore a cubic leading term. These raw coefficients describe a probe with access to a useful input. How does a network learn such a direction in the first place? Chapter 12 studies that process.

<a id="section-sources-and-contributions-for-chapter-11"></a>

#### Sources and contributions for Chapter 11

**What we contribute.** We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Curvature | [Peano’s integral formula, historical account](https://dolecki.perso.math.cnrs.fr/dolecki_greco_pro_Peano_II.pdf#page=11) | Turn a balanced projected contrast into an area calculation |
| Gaussian inputs | [Normalized Hermite basis](https://arxiv.org/pdf/1602.05897#page=15) and [ReLU coefficients](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf#page=14) | Use the sign of the Fourier transform of the logistic density |
| Binary inputs | [O’Donnell, Proposition 2.19](https://arxiv.org/pdf/2105.10386#page=47) | Evaluate one coefficient with and without an observed factor |

[Derivations and checks for Chapter 11](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/11.md)

##### Earlier and related work

- [Giuseppe Peano (1913), Resto nelle formule di quadratura espresso con un integrale definito](https://dolecki.perso.math.cnrs.fr/dolecki_greco_pro_Peano_II.pdf). Peano’s order-two kernel formula is the hinge integral in ACT.3d after the signed functional annihilates constants and linear terms. The link points to the historical account by Dolecki and Greco, page 12 and reference 48, which identifies the original, pp. 562–569.
- [Amit Daniely, Roy Frostig and Yoram Singer (2016), Toward Deeper Understanding of Neural Networks: The Power of Initialization and a Dual View on Expressivity](https://arxiv.org/abs/1602.05897). The normalized Hermite discussion on page 15 gives the orthonormal convention for Gaussian activation expansions. Correlating with a target keeps the signed coefficients. A dual kernel uses their squares.
- [Surbhi Goel, Sushrut Karmalkar and Adam Klivans (2019), Time/Accuracy Tradeoffs for Learning a ReLU with respect to Gaussian Marginals](https://arxiv.org/abs/1911.01462). Claim 1 computes the univariate ReLU Hermite coefficients. The odd orders above one vanish.
- [Surbhi Goel, Aravind Gollakota, Zhihan Jin, Sushrut Karmalkar and Adam Klivans (2020), Superpolynomial Lower Bounds for Learning One-Layer Neural Networks using Gradient Descent](https://arxiv.org/abs/2006.12011). Lemma A.2 reproduces the ReLU expansion. Remark A.11 explicitly leaves nonvanishing of every odd sigmoid coefficient unproved there. The Fourier calculation in the chapter supplies a separate justification.
- [Mo Zhou and Rong Ge (2024), How does Gradient Descent Learn Features – A Local Analysis for Regularized Two-Layer Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf). Lemma A.1 gives the explicit ReLU coefficients and Stirling estimate. The exponent −5/4 concerns the nonzero even subsequence under orthonormal normalization.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Definition 2.16 and Proposition 2.19 give the discrete derivative and its Fourier action. Iterating and averaging on the uniform cube yields the Walsh finite-difference formula used here.

---

<a id="practice-iii"></a>

<a id="section-part-iii-practice-problems-worked-solutions"></a>

## Part III Practice Problems & Worked Solutions
<a id="section-activation-kernels-gates-outliers-and-sensitivity"></a>

### *Activation kernels, gates, outliers and sensitivity*

The exercises use the methods and sources in [Chapter 7](#section-sources-and-contributions-for-chapter-7), [Chapter 8](#section-sources-and-contributions-for-chapter-8), [Chapter 9](#section-sources-and-contributions-for-chapter-9), [Chapter 10](#section-sources-and-contributions-for-chapter-10) and [Chapter 11](#section-sources-and-contributions-for-chapter-11). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-3-1"></a>

<a id="section-problem-3-1-computation-which-radii-can-cancel"></a>

#### Problem 3.1 (★ Computation) · Which radii can cancel?


For each activation find the even and odd parts and determine which signed masses $t$ give zero at every weight with no bias. Use Theorem 8.2 where its hypotheses hold. For the first and fourth functions, exhibit a nonzero contrast on just two points of one ray.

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

<a id="section-problem-3-2-proof-multiplying-a-feature-and-stacking-layers"></a>

#### Problem 3.2 (★★ Proof) · Multiplying a feature and stacking layers


**(a)** Let $g_u(x)=u^\top x$ and let $t$ assign signed masses on a finite set closed under negation. For $P_v(t)=t_v+t_{-v}$ and $D_v(t)=t_v-t_{-v}$, prove the gating identities

$$P_v(g_u\odot t)=(u^\top v)D_v(t),\qquad D_v(g_u\odot t)=(u^\top v)P_v(t).$$

Which odd contrasts can SwiGLU detect that an ungated SiLU misses? What restriction arises for a fixed $u$?

**(b)** Define $F_1(x)=W_1x$ and $F_j(x)=W_j\operatorname{ReLU}(F_{j-1}(x))$ for $2\le j\le L$. Allow arbitrary compatible widths and no biases. Prove by induction that $F_L(\lambda x)=\lambda F_L(x)$ for $\lambda\ge0$. Apply this to masses $+2$ at $v$ and $-1$ at $2v$.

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

<a id="section-problem-3-3-comparison-when-the-preferred-probe-changes"></a>

#### Problem 3.3 (★★★ Comparison) · When the preferred probe changes


**(a)** Let $X$ be uniform on $\{-1,0,1\}$ and take $g(X)=\mathbf1_{X=1}-1/3$. Compute the squared correlations of ReLU and tanh with $g$ at unit weight.

**(b)** Now give $X$ probabilities $0.495$ each at $\pm1$ and $0.005$ each at $\pm100$. Compute both squared correlations for the sign target $\operatorname{sign}(X)$ and then for the magnitude target $|X|-\mathbb E|X|$. Why does the first comparison differ from the limiting ratio 199 in Chapter 10?

**(c)** On the seven points $\{0,\pm e_1,\pm e_2,\pm e_3\}\subset\mathbb R^3$, consider the family $\sin(w^\top x+b)$ for unrestricted $w$. Explain the change in rank as the fixed offset goes from $0.3$ to $\pi/2$.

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

<a id="section-problem-3-4-application-two-directions-of-error-and-two-smoo"></a>

#### Problem 3.4 (★★★★ Application) · Two directions of error and two smooth activations


**(a)** In dimension four let $N(k)=k/r(k)$ with $r(k)=\sqrt{\|k\|_2^2/4+\epsilon}$ and $\epsilon=10^{-6}$. At $k=(0.1,0,0,0)^\top$, compute the Jacobian. Compare the local gains $\|DN(k)e_2\|$ and $\|DN(k)e_1\|$ for the unit tangent and radial directions. What else would you need to predict the downstream effect on the attention sink in Chapter 17?

**(b)** For the hinge representation in Chapter 11, compute the curvature at zero of $\operatorname{SiLU}(s)=s\sigma(s)$ and $\operatorname{GELU}(s)=s\Phi(s)$. Here $\sigma$ is the logistic sigmoid and $\Phi$ the standard normal distribution function. What happens to a rapidly oscillating component of the hinge response when integrated against these curvatures? Compare ReLU.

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

<a id="section-chapter-12-what-neural-networks-learn-first"></a>

## Chapter 12 · What Neural Networks Learn First
<a id="section-learning-rates-a-cubic-target-and-the-cost-of-an-imperfect-s"></a>

### *Learning rates, a cubic target and the cost of an imperfect signal*

[Sources and contributions](#section-sources-and-contributions-for-chapter-12)

<a id="section-which-errors-will-disappear-if-we-wait"></a>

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

<a id="section-the-time-scale-of-one-mode"></a>

#### The time scale of one mode

The same calculation works when the columns of the feature matrix are correlated. Let $A$ map weights to predictions, with adjoint $A^*$ taking inner products with the features. On $n$ equally weighted rows, $A^*=A^\top/n$ when the weights use the ordinary Euclidean inner product. With $r=g-Aw$, the gradient of the loss is $-A^*r$, so

$$w^+=w+\eta A^*r,\qquad r^+=(I-\eta K)r,\qquad K=AA^*.$$

This fixed matrix is the simplest setting for the [least-squares dynamics of Jacot, Gabriel and Hongler](https://arxiv.org/pdf/1806.07572#page=6).

> **Badges:** `[PROVED]`

Choose an orthonormal eigenbasis of $K$. Each residual coefficient $r_j$ changes by a factor $1-\eta\lambda_j$. A positive eigenvalue gives decay when $0<\eta\lambda_j<2$. A zero eigenvalue leaves the initial error intact. In the limit of small steps with elapsed time $t$ equal to step count times $\eta$, we get **gradient flow**.

$$\dot r=-Kr,\qquad r_j(t)=r_j(0)e^{-\lambda_j t}.$$

<a id="figure-learning_modes"></a>

**[Figure 12.1 · Is the last term slow or impossible to learn?](#figure-learning_modes)**

![For x + y + xy with independent fair signs, let all three residuals start at 1. Under the fixed training operator they evolve as exp(−10t), exp(−0.01t) and 1.](figures/learning_modes.png)

After 1,000 time units, less than 0.00005 of the y coefficient remains in the residual. The residual on xy is still 1. Waiting helps only when the rate is positive.

For a positive rate, reducing the residual amplitude to a fraction $0<\epsilon<1$ takes $\log(1/\epsilon)/\lambda_j$. To reach one tenth takes about $0.23$ time units for $x$ and $230$ for $y$. The contribution to squared loss has then fallen to one hundredth of its original size.

These rates belong to a reader with fixed features. In Chapter 10 each normalized probe has unit mean square, and $C_\phi$ averages their outer products. Here the training operator **sums** the outer products of the scaled features. With probabilities $1000/1001$ and $1/1001$ for the unit probes $x$ and $y$, respectively, we have $K=10.01\,C_\phi$. A common scale changes the units of time. Scaling the two features differently changes which term we learn first.

**Try a change of units.** Replace $0.1y$ by $y$, reset both weights to zero and keep the step size. Which of the three errors changes its learning curve? What is the smallest attainable loss?

<details>
<summary><strong>Compare the new rates and the limiting loss</strong></summary>

Only the rate for $y$ changes, from $0.01$ to $1$. The new residual coefficient after 1,000 steps is $0.999^{1000}\approx0.368$. Either feature scale lets the reader fit $x+y$ exactly. The residual $xy$ still has mean square one, so the minimum loss stays at $1/2$. Adding a third feature $xy$ would remove that last error.

</details>

With trainable features, write $J_t$ for the Jacobian of predictions with respect to all trainable weights. The chain rule still gives $\dot r=-J_t J_t^*r$ for squared loss. Now the eigendirections themselves may move. To see how a new direction starts to grow, we can study a single gate.

<a id="section-a-multiplier-for-a-slow-gate"></a>

#### A multiplier for a slow gate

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

The linear multiplier can be differentiated at most once. Choosing which of the three derivatives hits it gives the factor of three. The integration rule is the Gaussian case of [Janzamin, Sedghi and Anandkumar’s Theorem 6](https://arxiv.org/pdf/1412.2863#page=23).

$$\partial_*^3 B_{u,v}=3\alpha z^2\sigma''(v^\top X)+(u^\top X)z^3\sigma'''(v^\top X).$$

For the second term, integrate by parts once in the direction $u$. Differentiating $\sigma'''(v^\top X)$ contributes $h\sigma^{(4)}(v^\top X)$. Taking expectations gives the formula.

</details>

> **Badges:** `[PROVED]`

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

<a id="section-how-long-until-the-gate-reaches-0-1"></a>

#### How long until the gate reaches 0.1?

Take $\alpha=0.7$. The curvature is about $-1.473551$. The linearized flow from $z_0=0.001$ to $z_1=0.1$ takes

$$T_{\mathrm{lin}}=\frac{\log(z_1/z_0)}{6c_2\alpha}\approx3.125.$$

For fixed positive $\alpha$ and a sufficiently small fixed $z_1$, the true time differs by $O(1)$ as $z_0\downarrow0$. Indeed, the reciprocal speed differs from $1/(6c_2\alpha z)$ by a bounded function over that interval.

> **Badges:** `[NUMERICALLY CHECKED]`

In `PARITY-DYN-02` we took 600 projected gradient steps of size 0.01 in dimension 64, renormalizing after each step. Every gate started at $z_0=0.001$. The experiment used the population formula above, so randomness came from the starting vectors. A separate finite difference check gave curvature $-1.47355086$, within $7.6\times10^{-9}$ of the formula.

| Parent | Reached $z=0.1$ by time 6 | Median first crossing |
|---|---:|---:|
| Fixed, $\alpha=0.7$ | 128 of 128 | 3.16 |
| Fixed, $\alpha=0$ | 0 of 128 | None |
| Random, trained with the gate | 0 of 128 | None |

The last row changes what we train. The short run tells us how often a positive crossing occurred within this budget. It leaves open what a longer run or another loss would do.

<a id="section-a-chain-of-gates"></a>

#### A chain of gates

Suppose each stage can pass along only a fraction $\alpha_j$ of the incoming signal. Then $k-1$ transitions retain $\alpha_{\mathrm{eff}}=\prod_{j=1}^{k-1}\alpha_j$. This accumulated loss is called *fidelity debt*. Nine transitions at $1/2$ leave one part in 512.

For example, try to recover $xy$ from two noisy signs $xN_1,yN_2$. Suppose $N_1,N_2$ are independent signs, independent of the inputs, and each flips its input with probability $1/4$. Each has mean $1/2$. The product agrees with $xy$ when neither sign flips or when both flip, with probability $(3/4)^2+(1/4)^2=5/8$. Its correlation with $xy$ is $2(5/8)-1=1/4$, the product of the two mean signs. Shared noise would change this calculation. If the same sign flips both inputs, their product is always right.

For a mean estimated from $n$ independent samples of fixed variance $s^2$, the standard error is $s/\sqrt n$. To compensate for a signal 512 times smaller requires $512^2=262{,}144$ times as many samples. A second route carrying the original feature would invalidate the scalar model. A change in noise variance would change the sample calculation.

A different question is how many noisy statistical queries it takes to find an unknown Boolean parity. Lower bounds for the family of **all** parities need not apply at fixed degree $k$, where there are only $\binom{d}{k}$ candidate supports, polynomial in $d$.

In the sign example, learning $x$ quickly did nothing to slow down $y$. Their updates were independent. How could we tell if early success on one feature actually suppressed another?

<a id="section-sources-and-contributions-for-chapter-12"></a>

#### Sources and contributions for Chapter 12

**What we contribute.** The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Fixed features | [Jacot, Gabriel and Hongler, §5](https://arxiv.org/pdf/1806.07572#page=6) | Compare a slow mode with an absent one |
| One gate | [Higher-order score identity](https://arxiv.org/pdf/1412.2863#page=23) and [SwiGLU](https://arxiv.org/pdf/2002.05202#page=2) | Keep the term involving the overlap of parent and gate |
| A chain of gates | [Leap complexity](https://proceedings.mlr.press/v195/abbe23a/abbe23a.pdf#page=3) and [statistical queries](https://homepages.math.uic.edu/~lreyzin/papers/kearns98.pdf#page=17) | Separate a small signal in one statistic from a lower bound for learning a class |

[Derivations and checks for Chapter 12](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/12.md)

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

<a id="section-chapter-13-when-learning-one-pattern-prevents-learning-anoth"></a>

## Chapter 13 · When Learning One Pattern Prevents Learning Another
<a id="section-delayed-growth-regularization-and-shortcuts-across-environme"></a>

### *Delayed growth, regularization and shortcuts across environments*

[Sources and contributions](#section-sources-and-contributions-for-chapter-13)

<a id="section-did-the-first-feature-hold-the-second-one-back"></a>

#### Did the first feature hold the second one back?

At time $2.30$ a network has learned half of one pattern and only about $12\%$ of another. Remove the stronger pattern from the task and start over. When will the weaker one reach the same point?

In our first model it gets there at precisely the same time. In the second, an easy predictor can slow the other feature down. To tell the two cases apart, we need to see where the gradient comes from.

<a id="section-two-quadratic-features-that-learn-independently"></a>

#### Two quadratic features that learn independently

Let $X_1,X_2$ be independent standard normal variables. The features $U_j=(X_j^2-1)/\sqrt2$ have mean zero and variance one. A teacher gives the answer $U_1+0.2U_2$. Our student predicts $c_1U_1+c_2U_2$, where $c_j=w_j^2$. Here $w_j$ is what we train. We will write $\alpha_j$ for the target coefficient, so $\alpha_1=1$ and $\alpha_2=0.2$.

Measure loss by one quarter of the mean squared error. This choice fixes the unit of time. Independence removes the cross term, giving

$$\mathcal L=\tfrac14\left[(w_1^2-\alpha_1)^2+(w_2^2-\alpha_2)^2\right].$$

> **Badges:** `[PROVED]`

Differentiating with respect to $w_j$ gives $\dot w_j=w_j(\alpha_j-w_j^2)$ under gradient flow. Applying the chain rule once more gives a scalar **Riccati equation** with a logistic solution. For $c_j(0)=c_0>0$ and $\alpha_j>0$,

$$\dot c_j=2c_j(\alpha_j-c_j),\qquad c_j(t)=\frac{\alpha_j c_0}{c_0+(\alpha_j-c_0)e^{-2\alpha_j t}}.$$

One way to solve it is to set $p=1/c_j$. Then $\dot p=2-2\alpha_jp$, the same linear decay as in Chapter 12 after subtracting $1/\alpha_j$. The other mode never enters the equation. Even a student trained on $0.2U_2$ alone follows exactly this curve for $c_2$.

It will help to write the weights as a matrix $W$. In this example $W=\operatorname{diag}(w_1,w_2)$, its Gram matrix is $C=W^\top W=\operatorname{diag}(c_1,c_2)$ and the teacher matrix is $D=\operatorname{diag}(1,0.2)$. A wider student with $C(0)=c_0I$ follows the same two curves.

<details>
<summary><strong>Why the same curves describe a wide quadratic network</strong></summary>

For $X\sim\mathcal N(0,I_d)$ and symmetric $M$, put $Y_M=(X^\top M X-\operatorname{tr}M)/\sqrt2$. Rotate into an eigenbasis of $M$. The coordinates are again independent standard normals. Each squared coordinate has variance $3-1=2$, so $\mathbb E[Y_M^2]=\sum_j\lambda_j(M)^2=\|M\|_F^2$.

Take a positive semidefinite teacher $D$ and a student $C=W^\top W$, where each row of $W$ is a hidden unit's weight vector. Then $\mathcal L=\tfrac14\mathbb E[(Y_C-Y_D)^2]=\tfrac14\|C-D\|_F^2$. Since $dC=(dW)^\top W+W^\top(dW)$, the gradient is $W(C-D)$. Differentiating $W^\top W$ gives the matrix Riccati equation

$$\dot W=W(D-C),\qquad \dot C=DC+CD-2C^2.$$

[Min and Vidal](https://arxiv.org/pdf/2508.20344#page=2) give the matrix flow and a more general solution. Here one initialization makes the timing easy to compute.

If $C(0)=c_0I$, the flow stays diagonal in a fixed eigenbasis of $D$. Each diagonal entry satisfies the equation above with the corresponding teacher eigenvalue. This initialization requires at least $d$ rows in $W$ and exactly orthogonal columns of equal length. Random columns with this Gram matrix only **in expectation** need not give the same independent curves.

</details>

<a id="section-two-halfway-times"></a>

#### Two halfway times

Start both modes at $c_0=0.01$. For $c_0<\alpha_j/2$, setting $c_j=\alpha_j/2$ gives

$$T_j=\frac{1}{2\alpha_j}\log\frac{\alpha_j-c_0}{c_0}.$$

> **Badges:** `[COUNTEREXAMPLE]`

The first mode gets halfway at $T_1=\log(99)/2\approx2.30$. At that time $c_2=0.02331$, only $11.66\%$ of $0.2$. The second mode reaches its own halfway point at $T_2=\log(19)/0.4\approx7.36$. A checkpoint between these times can make the learner look selective.

The gap grows as we reduce $c_0$. At $T_1$, the exponential in the second curve is $(c_0/(\alpha_1-c_0))^{\alpha_2/\alpha_1}$. For fixed $0<\alpha_2<\alpha_1$ this term tends to zero more slowly than $c_0$. Keeping the leading term in the denominator gives

$$c_2(T_1)\sim\alpha_1^{\alpha_2/\alpha_1}c_0^{1-\alpha_2/\alpha_1}\quad(c_0\downarrow0).$$

As we reduce the starting scale, the second mode is smaller at this checkpoint. Yet in every run with $0<c_0<0.1$ it eventually reaches half its own target.

<a id="section-the-final-answer"></a>

#### The final answer

Ordinary weight decay with $\lambda\ge0$ adds $\tfrac\lambda2\|W\|_F^2$ to the loss. It subtracts $\lambda W$ from $\dot W$. A coverage penalty with $\gamma\ge0$ adds $\tfrac\gamma4\|C-\tau I\|_F^2$ instead, pulling the squared strengths toward $\tau>0$. Its contribution to $\dot W$ is $\gamma W(\tau I-C)$. Each mode now follows $\dot c=2c(a-bc)$ with the following constants.

| Penalty | $a$ | $b$ | Limit from $c_0>0$ |
|---|---|---|---|
| None | $\alpha$ | $1$ | $\alpha$ |
| Weight decay | $\alpha-\lambda$ | $1$ | $\max(\alpha-\lambda,0)$ |
| Coverage | $\alpha+\gamma\tau$ | $1+\gamma$ | $(\alpha+\gamma\tau)/(1+\gamma)$ |

For the two features above, predict the limiting coefficients with decay $\lambda=0.3$ and with coverage $\gamma=1$, $\tau=0.2$. Does either choice recover the original teacher?

<a id="figure-slow_modes"></a>

**[Figure 13.1 · Which penalty changes the destination?](#figure-slow_modes)**

![Start both coefficients at 0.01. The limiting pairs are (1, 0.2) without a penalty, (0.7, 0) with decay 0.3 and (0.6, 0.2) with coverage γ = 1 and τ = 0.2.](figures/slow_modes.png)

The unpenalized and coverage runs approach the same weak coefficient, 0.2, at different speeds. Decay sends it toward zero. Coverage also shifts the strong target.

<details>
<summary><strong>Check the two limits and the boundary case</strong></summary>

Decay gives $(0.7,0)$ and coverage gives $(0.6,0.2)$. Both bias the stronger mode. Coverage preserves the weaker coefficient here because its target happens to equal $\tau$.

To check the limit, note the sign of $a-bc$. For $a>0$, a positive coefficient approaches $a/b$. For $a\le0$ it approaches zero. At $a=0$ the curve is $c_0/(1+2bc_0t)$, which decays more slowly than any exponential with positive rate.

</details>

In the aligned full-rank model, coverage with $\gamma,\tau>0$ yields $C_\infty=(D+\gamma\tau I)/(1+\gamma)$. Its smallest eigenvalue is at least $\gamma\tau/(1+\gamma)$. Even a direction absent from the teacher gets positive weight. This buys the ability to measure that direction at the cost of bias on the present task. A mode initialized at exactly zero in this diagonal model stays there under **all three** rules.

<a id="section-a-shortcut-that-shrinks-the-gradient"></a>

#### A shortcut that shrinks the gradient

Suppose a scanner leaves a mark $S$ on an image. The actual target $G$ can be learned from the tissue, but the mark already predicts much of it. In each hospital $e$ take $S,G$ to have mean zero, variance one and correlation $\rho_e$. Average hospitals with nonnegative weights $\omega_e$ summing to one, and write $\bar\rho=\sum_e\omega_e\rho_e$.

Consider a learner that predicts $aS+(1-b)G$. The coefficient $b$ measures how much of the target remains to be learned. This simple model lets us ask what would happen if the scanner coefficient were easy to fit. For each fixed $b$ the residual is $r=aS-bG$. Complete the square to get

$$\sum_e\omega_e\mathbb E_e[r^2]=(a-b\bar\rho)^2+b^2(1-\bar\rho^2).$$

At the best scanner coefficient $a=b\bar\rho$, the gradient of half the mean square with respect to $b$ is $b(1-\bar\rho^2)$. Without the scanner term it would be $b$. When $\bar\rho=0.99$, only $1.99\%$ of this gradient remains. If we refit $a$ continuously to its optimum, reducing $b$ by a given factor takes about 50 times as long. At $\bar\rho=1$ the observed data cannot distinguish the two routes. This time the competing predictor changes the learning signal itself.

<a id="section-can-the-hospitals-disagree-usefully"></a>

#### Can the hospitals disagree usefully?

For two equally weighted hospitals with correlations $+0.995$ and $+0.85$, even changing the weights cannot make the average zero. But look at the slope of the loss in each hospital separately. Set

$$g_e=\frac{\mathbb E_e[Sr]}{\mathbb E_e[S^2]}=a-b\rho_e.$$

When $b$ is large, those slopes disagree. This form of [gradient alignment](https://arxiv.org/pdf/2008.01883#page=2) compares a single mean slope from each hospital. Penalizing the variance of those slopes gives

$$\mathcal J=\tfrac12\sum_e\omega_e\mathbb E_e[r^2]+\tfrac\lambda2\operatorname{Var}_\omega(g_e).$$

> **Badges:** `[PROVED]`

The common $a$ drops out of the variance, so the best $a$ is unchanged. The minimum over $a$ becomes $b^2 C_{\mathrm{env}}/2$, with

$$C_{\mathrm{env}}=1-\bar\rho^2+\lambda\operatorname{Var}_\omega(\rho_e).$$

Here $\bar\rho=0.9225$ and the variance is $0.0725^2$. Choosing $\lambda=0.8/0.0725^2$ raises the coefficient from about $0.149$ to $0.949$. If all hospitals have the same correlation, the penalty adds nothing. With nearly equal correlations a large $\lambda$ can amplify estimation noise and require a smaller step size.

For samples, divide $S_i$ by the positive sample second moment of $S$ in its own environment to obtain $P_i$. Then $g_e=n_e^{-1}\sum_{i\in e}P_i r_i$ has derivative one with respect to $a$ in every environment. The penalty cannot favor one value of $a$ merely because sample scales differ. The correlation formula holds exactly for samples centered and standardized within each environment.

> **Badges:** `[EMPIRICAL]`

**A synthetic test.** In `SHORTCUT-CAP-03B` the learner had to find an unknown unit vector $w_*$ in 24 dimensions, up to sign. Take $X\sim\mathcal N(0,I_{24})$. The clean target is $G=((w_*^\top X)^2-1)/\sqrt2$. We added an independent baseline term and noise to $G$. On each fold we subtracted a baseline prediction fitted on other folds. We fitted the following predictor to the resulting residuals.

$$aS+\frac{(w^\top X)^2-\|w\|^2}{\sqrt2}.$$

We used 3,072 observations at each training correlation above. All three fits started at $a=0$ with the same random $w$ of length $0.04$. The step sizes were $0.8$ for $a$ and $0.10$ for $w$. After 80 updates we compared predictions with the clean $G$ on 12,000 fresh examples where the shortcut correlation was $-0.999$.

| Training objective | Fitted shortcut coefficient $a$ | Mean squared error after the shift |
|---|---:|---:|
| Pooled least squares | 0.9184 | 3.7704 |
| Equal weight per environment | 0.9184 | 3.7704 |
| Equal weight plus agreement | 0.0050 | 0.000132 |

The first two objectives coincide because the samples are already balanced. The agreement fit reached an absolute cosine of $0.99999$ with the true direction. Its error was about 28,500 times smaller in this run. The calculation of $C_{\mathrm{env}}$ explains the incentive in a scalar model. Predicting that error ratio would also require modeling the search for $w_*$ and the training budget.

<a id="section-a-test-with-the-same-shortcut"></a>

#### A test with the same shortcut

> **Badges:** `[EMPIRICAL]`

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

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Independent modes | [Min and Vidal, Proposition 1](https://arxiv.org/pdf/2508.20344#page=2) and [Ziyin and colleagues, Theorems 6–7](https://arxiv.org/pdf/2608.13335#page=10) | Evaluate the weak feature at the strong feature’s halfway time |
| Coverage | [Soft orthogonality](https://arxiv.org/pdf/1810.09102#page=3) | Compare the two limiting coefficients under three penalties |
| Hospital example | [Inter-environment gradient alignment](https://arxiv.org/pdf/2008.01883#page=2) and [Fishr](https://proceedings.mlr.press/v162/rame22a/rame22a.pdf#page=2) | Distinguish variance across mean gradients from variance within each hospital |

[Derivations and checks for Chapter 13](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/13.md)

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

<a id="section-chapter-14-how-to-know-whether-a-hidden-signal-is-real"></a>

## Chapter 14 · How to Know Whether a Hidden Signal Is Real
<a id="section-reading-changing-and-testing-a-model-s-answers"></a>

### *Reading, changing and testing a model's answers*

[Sources and contributions](#section-sources-and-contributions-for-chapter-14)

<a id="section-the-answer-disappeared-did-the-distinction"></a>

#### The answer disappeared. Did the distinction?

A student writes a 7. Yesterday the network answered **seven**. Today it answers **odd**. If we ask whether the mark was a 1 or a 7, can the network still tell us?

Read the answer the model volunteers. Then keep its hidden state and fit a different reader. Finally, change the input while holding everything else fixed and follow the distinction through every route to the answer. The first experiment measures behavior, the second measures access, and the third can locate a loss.

Try the cheapest test first. Save the old predictions and the hidden states on examples held out from training. After the new training run, score the old reader, then fit a new reader on separate data. A successful refit tells you which distinctions are available. To find out whether the network actually uses one, change it and check which answers move.

<a id="section-two-features-and-a-switch"></a>

#### Two features and a switch

Let $u,v$ be independent fair signs. The original log-odds are $1.2u+v$. Training now rewards $1.2u$. An encoder that sends $(u,v)$ to a reader with weights $(1.2,0)$ gives the same answer as an encoder that sends $(u,0)$ to a reader with weights $(1.2,1)$. Only the first can answer our old question about $v$.

**Why can training look like pruning?** For a positive target distribution $q$ and positive model probabilities $p$, the excess population log loss of supervised fine-tuning (SFT) is $D_{\mathrm{KL}}(q\Vert p)=\sum_iq_i\log(q_i/p_i)$. An idealized model of reinforcement learning from human feedback (RLHF) uses a positive reference policy $p_0$, reward $r$ and penalty $\beta>0$. Its objective and optimizer on the probability simplex are

$$J(p)=\sum_i p_i r_i-\beta D_{\mathrm{KL}}(p\Vert p_0),\qquad q_i=\frac{p_{0i}e^{r_i/\beta}}{\sum_j p_{0j}e^{r_j/\beta}}.$$

Substitute $\log q_i$ to obtain $J(q)-J(p)=\beta D_{\mathrm{KL}}(p\Vert q)$. Choosing $r_i=\beta\log(q_i/p_{0i})$ makes the unrestricted optima coincide. Notice the order of the arguments in the two divergences.

A relative penalty of $5\beta$ cuts one answer's odds against another by a factor of about 148. An answer can virtually vanish from ordinary samples without any requirement to delete a weight. A reward favoring a rare answer can increase diversity. The comparison holds for distributions over a specified outcome set. Real feedback pipelines add reward estimation, sampling and optimization effects. See [Rafailov et al., equations 4 and 5](https://arxiv.org/abs/2305.18290).

<a id="section-a-prediction-you-can-test-before-training"></a>

#### A prediction you can test before training

Make the encoder emit $av$ and the reader multiply by $b$. The new log-odds are $1.2u+abv$. Start two copies at $a=b=1$. In one, train the encoder four times more slowly than the reader. In the other, exchange the rates. **At which update will the predictions first differ?**

> **Badges:** `[PROVED]`

For simultaneous gradient descent in exact arithmetic, they never do. Write $g=ab$ and let $L$ be either excess loss above, with $\beta=1$. A step of size $h$ gives

$$a^+=a-h\eta_a bL'(g),\qquad b^+=b-h\eta_b aL'(g).$$

Swapping the factors and their rates swaps the next two factors. Induction preserves the product. This compares the two rate schedules within each objective.

The continuous-time limit explains where the signal goes. Both $a^2/\eta_a$ and $b^2/\eta_b$ have derivative $-2abL'(g)$. Their difference $D=a^2/\eta_a-b^2/\eta_b$ stays constant, even as the product changes.

$$\dot g=-(\eta_a b^2+\eta_b a^2)L'(g).$$

Write $\sigma$ for the logistic function. For the supervised loss, each example contributes $v[\sigma(1.2u+gv)-\sigma(1.2u)]$ to $L'(g)$. For the policy loss it contributes $g\sigma'(1.2u+gv)$. Both have the sign of $g$. Starting from 1, the product decreases to zero since a nonzero limit would keep the speed bounded away from zero.

With $(\eta_a,\eta_b)=(1/4,1)$, we have $4a^2-b^2=3$. This rules out $a\to0$. Thus $b\to0$ and the limiting encoder amplitude is $\sqrt{3}/2$. Reverse the rates and the encoder tends to zero. The prediction histories agree, yet the two hidden signals tolerate very different amounts of noise. The invariant describes gradient flow. Finite updates retain the swap symmetry but generally change $D$. This is a scalar application of [layer balance](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html).

<a id="figure-readers"></a>

**[Figure 14.1 · Where did the old answer go?](#figure-readers)**

![Where did the old answer go?](figures/readers.png)

Follow the two gradient flows to g = ab = 0. Both predict log-odds 1.2u. The slower encoder still sends ±√3/2, while the faster encoder sends zero for either sign. Even before the limit, a disturbance of size 0.1 can hide the sign in the second run once its encoder amplitude falls to 0.1.

**How much noise would hide the sign?** A new reader sees $av+\delta$ with $|\delta|\le0.1$. For what positive $a$ can it recover $v$ on every trial?

<details>
<summary><strong>Draw the two possible intervals</strong></summary>

The intervals are $[-a-0.1,-a+0.1]$ and $[a-0.1,a+0.1]$. They are disjoint exactly when $a>0.1$. Then the sign of the observation works. At or below that threshold the observation zero can arise from either input. A noiseless reader still succeeds for every $a>0$.

</details>

<a id="section-a-handwriting-experiment-with-a-failed-prediction"></a>

#### A handwriting experiment with a failed prediction

> **Badges:** `[EMPIRICAL]`

We trained a 64-input network with 32 tanh units and ten digit logits. Then we distributed 98% of each training target uniformly over the five digits of the correct parity and the rest over the other five. In the frozen condition we updated only the output layer. To ask what survived, we fitted a fresh linear reader with an intercept to reproduce the old training logits from the adapted hidden states. No test labels entered that fit.

| Method | Parity accuracy | Parity log loss in nats | Raw digit accuracy | Digit accuracy after refit |
|---|---:|---:|---:|---:|
| Original model, group probabilities by parity | 98.91% | 0.030 | 97.82% | No refit |
| Full SFT | 91.29% | 0.207 | 36.35% | 78.64% |
| SFT with frozen hidden layer (sanity check) | 92.46% | 0.199 | 27.05% | 97.82% |

> **Badges:** `[EMPIRICAL]` · `[FAILED GATE]`

**Did training damage the hidden states?** The full SFT row answers this. We predicted at least $80\%$ median digit recovery after full tuning. Only two of ten seeds reached it. The old head itself scored $17.76\%$ on the changed hidden states. Refitting recovered much of the gap, though not all of it. The drop from $97.82\%$ to $78.64\%$ measures what a linear reader can no longer find.

**The last row is a sanity check.** Its hidden layer never changed. The old logits were a linear function of that layer, so a refit had to return the original $97.82\%$. The match shows that the refitting code works. It is no evidence about hidden damage. The row does carry one warning. An intact hidden layer sat behind the *worst* visible digit score in the table, $27.05\%$. A low visible score alone does not show that a distinction is gone.

**What if we only need parity?** Add up the original probabilities of the odd digits. That costs no training. Even smoothing the grouped probabilities toward the prescribed target gave $98.91\%$ parity accuracy and $0.048$ nats. A requirement to hide within-parity preferences would call for a separate output rule, such as distributing each group mass uniformly.

These are medians over ten starts on one shared image split, 1,200 training and 597 test examples. No exact image occurred on both sides. Writer independence was not established. The experiment re-splits [scikit-learn's copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) of the [UCI handwritten digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak. It measures supervised adaptation in a small network. The RLHF discussion above is a mathematical comparison. [Run the experiment and inspect its controls](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

<a id="section-a-limit-of-linear-readers"></a>

#### A limit of linear readers

> **Badges:** `[COUNTEREXAMPLE]`

For $x\in\{-2,-1,1,2\}$, the state $(1,x^3)$ is invertible in $x$. Fit an affine function of $x^3$ to predict $x$ by least squares. Symmetry gives intercept zero. The slope is $\sum x^4/\sum x^6=34/130$. The minimum **total** squared error is $10-34^2/130=72/65$. A cube-root reader has zero error. Moving the linear reader to an earlier layer that stores $x$ would also solve the task.

To establish erasure of a bit on a finite deterministic domain, we can check that both values produce identical states for every fixed context at a **complete cut**. That means including every route to later computation, even skip connections, cached states and any input the model can read again.

<a id="section-a-second-explanation-for-a-good-score"></a>

### A second explanation for a good score

On a multiple-choice test, even a correct answer may tell us little about what the model read. A model that likes the first position can look quite capable if we keep putting the correct answer there. Before opening the network, move the answers.

<a id="section-does-the-model-prefer-the-answer-or-its-seat"></a>

#### Does the model prefer the answer or its seat?

Ask for $2+3$. The options are 4, 5 and 6. The first set of scores is $(6,-4,-2)$, so **4 wins**. Move the first option to the end. Now the scores for 5, 6 and 4 are $(8,-8,0)$, so **5 wins**. The first position won both times.

Put the second scores back in the original **answer** order before comparing anything. We get $x=(6,-4,-2)$ and $y=(0,8,-8)$. Their average $(3,2,-5)$ still selects 4. We have a second measurement. What exactly did it reveal?

The identification step is a [connected block design](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4). Remove the mean from each presentation and join every answer to each position it occupies. A cyclic shift makes one connected cycle. The question we pursue is how much error reaches a specified pair of answers.

The two volumes share one set of theorem numbers. [Theorem 14.1](RESEARCH_COMPANION.md#theorem-14-1) is in the research companion, so the next one here is 14.2.

> **Badges:** `[PROVED]`

<a id="theorem-14-2"></a>

> **Theorem 14.2 · Two orders and the price of noise.** Index $k\ge 2$ choices around a circle. Suppose the score is a content value $f_i$ plus a position effect $b_j$ plus a constant shared by that presentation. Score once in the original order and once with choice $i$ moved to position $i-1$ modulo $k$. Two such passes determine every difference $f_i-f_j$.
>
> If each of the $2k$ reported scores has an arbitrary error of magnitude at most $\varepsilon$, the reconstruction below has sharp worst-case error
>
> $$\left|\widehat{f_i-f_j}-(f_i-f_j)\right| \le \frac{4h(k-h)}{k}\,\varepsilon, \qquad h=(i-j)\bmod k.$$
>
> This is a bound for a specified pair. The errors attaining it may differ from pair to pair.
>
> [Lean · Partly verified](#section-activations-and-readers)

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

**Try to break the explanation.** The fitted content scores are $(0,2,-2)$ for the answers 4, 5 and 6. The centered seat effects are $(6,-6,0)$. Print the answers in the order 6, 4, 5. The model predicts centered scores $(4,-6,2)$ in that order. A measured row of $(4,-2,-2)$ would have the same winner but would disagree with the model. Recording only the winning letter would hide the failure.

**An answer in every seat.** The circle marks the first order, the triangle the second and the square the test.

| Answer | Seat 1 | Seat 2 | Seat 3 |
|---|---:|---:|---:|
| 4 | ● 6 | □ −2 | ▲ 0 |
| 5 | ▲ 8 | ● −4 | □ −2 |
| 6 | □ 4 | ▲ −8 | ● −2 |

Read the squares left to right. Two scores differ from the prediction by four points, and the winner stays the same.

<a id="section-one-change-with-two-consequences"></a>

### One change with two consequences

Suppose a prompt says that two boxes both contain A. A donor prompt puts B in both. We want the first box to report B and the second to keep A. If both changes took effect as intended, the answer to “Are the letters the same?” should become *no*.

> **Badges:** `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

We tried all 128 subsets of seven positions in this example. In 32 edits the model gave the desired individual letters. **In all 128 it still said the boxes matched.** Checking the two letters alone would have made a failed intervention look successful. [Try the edits](../docs/labs/two-boxes.html) and compare the [full set of prompts](RESEARCH_COMPANION.md#section-can-we-change-one-fact).

<a id="section-a-test-for-actual-loss"></a>

#### A test for actual loss

Return to the handwritten 7. A reader trained only to say *odd* can make a 1 and a 7 sound identical. With full fine-tuning, a new linear reader recovered only part of the old digit accuracy. With the hidden layer frozen it recovered all of it, as it had to.

Suppose one student says, “The missing digits are gone.” Another says, “A different reader might find them.” What observation would settle the argument for a particular pair of images?

<details>
<summary><strong>Compare the states at a complete cut</strong></summary>

Hold the outside context fixed. If the two images produce exactly the same state at a complete cut, every deterministic reader downstream gives the same answer. If the states differ, some reader on that pair can distinguish them. For example, project both onto the line through the two states and threshold halfway between them. This argument says nothing about unseen handwriting. To test a reader on new writers, fit it without their data and evaluate on their examples.

</details>

If the answers differ, check whether position or wording explains the difference. If the answers agree, check whether a new reader can still recover the old distinction. In Chapter 15 we will meet two networks that agree on every input, until we round the weights.

<a id="section-sources-and-contributions-for-chapter-14"></a>

#### Sources and contributions for Chapter 14

The two-order calculation uses a connected design. We reconstruct each content contrast and give its largest possible error for bounded score errors. The digit refit and box edits address different questions about the same distinction.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [14.2](#theorem-14-2) | [Connected designs](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4) and [PriDe](https://arxiv.org/pdf/2309.03882#page=1) | Compute the exact largest error for one pair and test a third order |

[Study 2](RESEARCH_COMPANION.md#study-2) examines sampling and changes of rank. [Study 3](RESEARCH_COMPANION.md#study-3) follows an intermediate letter through a decoder. [Study 4](RESEARCH_COMPANION.md#study-4) tests whether the neurons that explain an answer can change it.

[Source notes for Studies 2–4](RESEARCH_COMPANION.md#section-sources-and-contributions-for-chapter-14) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/14.md)

---

<a id="practice-iv"></a>

<a id="section-part-iv-practice-problems-worked-solutions"></a>

## Part IV Practice Problems & Worked Solutions
<a id="section-two-learning-curves-the-effect-of-a-gate-and-tests-of-a-disc"></a>

### *Two learning curves, the effect of a gate, and tests of a discovery*

The problems use the methods and sources in [Chapter 12](#section-sources-and-contributions-for-chapter-12), [Chapter 13](#section-sources-and-contributions-for-chapter-13) and [Chapter 14](#section-sources-and-contributions-for-chapter-14). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-4-1"></a>

<a id="section-problem-4-1-calculation-how-far-behind-is-the-second-mode"></a>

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

<a id="section-problem-4-2-proof-a-tilted-gate-and-a-noisy-chain"></a>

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

<a id="section-problem-4-3-data-analysis-which-observations-count"></a>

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

<a id="section-problem-4-4-study-design-does-a-shorter-formula-deserve-the-"></a>

#### Problem 4.4 (★★★★ Study design) · Does a shorter formula deserve the only test?

**(a)** Let $Z\sim\mathcal N(0,I_d)$ with $d=30$. The target is $Y=(\|Z\|^2-d)/\sqrt{2d}$. A team will only test candidates that can be written as $\widehat Y=Z^\top BZ-\operatorname{tr}B$ for a symmetric matrix $B$ of rank at most 3. Use the Eckart–Young theorem to find the smallest population mean squared error and the largest $R^2$ for this class. Give a matrix attaining both.

**(b)** A fraud study has 250,000 transactions from 10,000 customers across four regional banks. It will test five frozen candidates, including a dense neural network and several simpler models. Design the discovery, confirmation and shifted splits. Each candidate gets one valid one-sided test of concordance. It asks whether the predicted and observed differences between two customers have the same sign more than half the time. Give the Bonferroni threshold for a familywise error rate of $0.05$. If all comparisons succeed, how many independent comparisons from the same population would suffice for the adjusted one-sided binomial check? Why include the dense model?

<details>
<summary><strong>Worked solution to Problem 4.4</strong></summary>

**(a)** Write $A=I_d/\sqrt{2d}$. For symmetric $M$, the Gaussian identity in Chapter 13 gives $\operatorname{Var}(Z^\top MZ)=2\|M\|_F^2$. Hence $\operatorname{Var}(Y)=1$. Every singular value of $A$ is $1/\sqrt{2d}$. For a rank bound $r\le d$, Eckart–Young gives

$$\mathbb E[(Y-\widehat Y)^2]=2\|A-B\|_F^2\ge2\sum_{j>r}\sigma_j(A)^2=1-\frac rd.$$

Choose any rank-$r$ orthogonal projector $P$ and take $B=P/\sqrt{2d}$. The error attains the lower bound. At $d=30$, $r=3$ the smallest mean squared error is $0.90$ and the largest $R^2$ is $0.10$.

**(b)** Reserve Bank 4 before fitting anything. Exclude its customers from the other splits, resolving customer identities across banks. Among the remaining customers at Banks 1 through 3, assign about $60\%$ to discovery and $40\%$ to confirmation by a fixed random split of customer IDs. Keep every transaction for a given customer on the same side. Fit and choose candidates entirely within discovery. Check direction and agreement across the three confirmation environments, then evaluate shifted utility at Bank 4. [Study 2](RESEARCH_COMPANION.md#section-testing-a-feature-after-selecting-it) explains these checks.

Use $0.05/5=0.01$ per candidate. With independent, identically distributed Bernoulli comparisons, require a one-sided 99% Clopper–Pearson lower bound above $0.5$. Do not reuse customers across pairs in that binomial calculation. If tests or sampling units differ, revise the multiplicity and dependence analysis accordingly.

With $n$ wins in $n$ trials the one-sided lower limit $p_L$ solves $p_L^n=0.01$. For six wins it is about $0.464$. For seven it is about $0.518$, so seven successes in seven trials would suffice for that check at a fixed sample size. Repeatedly testing until the limit clears $0.5$ would require a different procedure.

The dense candidate gets one of the five tests. Part (a) shows why an unsuccessful short approximation could hide a useful predictor. The full model still has to pass the same checks as the others.

</details>


---

# Part V · How to Change a Neural Network Without Losing What Matters

Two networks agree on every input. Round their weights to the nearest available value and their predictions can diverge. Even before rounding, changing one stored fact may affect a different answer in each network. In this part we compare networks by what happens when we edit, compress or reuse them.

---

<a id="chapter-15"></a>

<a id="section-chapter-15-different-parameters-the-same-computation"></a>

## Chapter 15 · Different Parameters, the Same Computation
<a id="section-changing-coordinates-before-rounding-or-removing-a-channel"></a>

### *Changing coordinates before rounding or removing a channel*

[Sources and contributions](#section-sources-and-contributions-for-chapter-15)

<a id="section-which-weights-would-you-round"></a>

### Which weights would you round?

Two networks return the input $x$ by computing $w_2(w_1x)$. The first uses weights $1{,}000$ and $0.001$. The second uses $1$ and $1$. Suppose the equipment adds $0.05$ to each weight. Predict the larger error before working out the new outputs at $x=1$.

| Weights | New output at $x=1$ | Relative error |
|---|---:|---:|
| $1{,}000,\ 0.001$ | $51.00255$ | $5{,}000.255\%$ |
| $1,\ 1$ | $1.1025$ | $10.25\%$ |

In the first row $1{,}000.05(0.051)=51.00255$. The first weight multiplies the error in the second by a thousand. We specified an *absolute* error. If both weights instead grow by 5%, both networks return $1.1025$. For a third test, return to the original weights and round each to the nearest tenth. The first network now returns zero for every input because $0.001$ rounds to zero. The second still returns $x$. A preference for one coordinate system needs a model of the errors.

<a id="section-coordinate-changes-that-preserve-the-computation"></a>

#### Coordinate changes that preserve the computation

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

<a id="section-balancing-before-rounding-or-deletion"></a>

#### Balancing before rounding or deletion

Consider the vector $v$ entering a linear map $W_2$. Let $P=\mathbb E[vv^\top]$ be its second moment. Measure the cost of an output error $y$ by $y^\top\Gamma y$ for a fixed positive semidefinite $\Gamma$. Then a change $e$ at $v$ costs $e^\top Q e$, where $Q=W_2^\top\Gamma W_2$. In new coordinates,
$$\widetilde P=MPM^\top,\qquad \widetilde Q=M^{-\top}QM^{-1}.$$
A rescaling that makes a signal twice as large divides the cost of a unit error in that coordinate by four. The product $\widetilde P\widetilde Q=M(PQ)M^{-1}$ has unchanged eigenvalues. Order their square roots $\sigma_1\ge\cdots\ge\sigma_d$ from largest to smallest. These are the **Hankel singular values** of this pair of matrices. In a linear dynamical system the two matrices measure how easily one can reach a state and observe it. Here they measure how much a direction varies and how strongly it affects the output.

Two noise models give two costs. For uncorrelated, centered errors, let the variance in each coordinate equal its signal second moment, or give every coordinate the average variance instead. We omit a common scale factor. The respective costs are
$$J_{\rm chan}=\sum_j\widetilde P_{jj}\widetilde Q_{jj},\qquad J_{\rm row}=\frac{\operatorname{tr}(\widetilde P)\operatorname{tr}(\widetilde Q)}{d}.$$
These are continuous models. Chapter 16 will restrict the choice of stored numbers.

The construction combines [balancing in linear systems](https://doi.org/10.1109/TAC.1981.1102568) with [orthogonal equalization](https://proceedings.mlr.press/v80/mianjy18b/mianjy18b.pdf#page=3). We need to know which step to undo if we later decide to remove a channel.

> **Badges:** `[PROVED]`

<a id="theorem-15-1"></a>

> **Theorem 15.1 · Balancing and truncation.** Suppose $P,Q$ are positive definite and every invertible real change of coordinates is allowed. Both costs have the same minimum, attained simultaneously.
> $$\min_M J_{\rm chan}(M)=\min_M J_{\rm row}(M)=\frac{1}{d}\left(\sum_{j=1}^d\sigma_j\right)^2.$$
> First choose coordinates in which $\widetilde P=\widetilde Q=\Sigma=\operatorname{diag}(\sigma_j)$. Then mix the coordinates by an orthogonal matrix that makes the new diagonal entries equal. To reduce the width to $r$ instead, drop the last $d-r$ coordinates **before** mixing. The mean squared error in the specified output metric is $\sum_{j>r}\sigma_j^2$.
>
> [Lean · Partly verified](#section-coordinates-and-memory)

> **Badges:** `[NUMERICALLY CHECKED]`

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

**A rotation that makes deletion more expensive.** Both matrices have the same diagonal at every angle.

| Turn | First | Second | Channel cost | Row cost | Delete second |
|---|---:|---:|---:|---:|---:|
| 0° | 3 | 1 | 10 | 8 | 1 |
| 30° | 2.5 | 1.5 | 8.5 | 8 | 2.25 |
| 45° | 2 | 2 | 8 | 8 | 4 |

<details>
<summary><strong>Construct the coordinates and prove the bound</strong></summary>

Factor $Q^{1/2}P^{1/2}=(Q^{1/2}M^{-1})(MP^{1/2})$. Its singular values are the $\sigma_j$. Expand the product as a sum of outer products, one per coordinate. The sum of singular values is a norm, called the nuclear norm. For an outer product this norm is the product of the two vector lengths. The triangle inequality gives
$$\sum_j\sigma_j\le\sum_j\sqrt{\widetilde Q_{jj}\widetilde P_{jj}}.$$
Apply Cauchy–Schwarz first against the all-ones vector, then to the vectors of square roots of the two diagonals. The square of the right side is bounded by both $dJ_{\rm chan}$ and $dJ_{\rm row}$.

Diagonalize $P^{1/2}QP^{1/2}=U\Sigma^2U^\top$. Direct substitution shows that $M_{\rm bal}=\Sigma^{1/2}U^\top P^{-1/2}$ balances the pair. In that basis deleting coordinate $j$ incurs error $\sigma_j^2$, and the costs add because the sensitivity matrix is diagonal. This truncation is optimal among rank-$r$ linear reconstructions. Indeed, a map $B$ of rank at most $r$ leaves cost $\|Q^{1/2}(I-B)P^{1/2}\|_F^2$. The Eckart–Young theorem bounds this below by the same squared singular-value tail.

A normalized Hadamard matrix $H_d$ has entries of magnitude $1/\sqrt d$. When one exists, $M=H_d M_{\rm bal}$ sets every diagonal entry of both transformed matrices to the average singular value. At any width, one can instead rotate two coordinates whose diagonal entries bracket that average. By continuity one entry reaches the average. Leave it fixed and repeat on the remaining coordinates, which have the same average. Either construction attains both bounds.

</details>

An orthogonal change alone preserves both traces and hence $J_{\rm row}$. A diagonal scaling alone preserves each product in $J_{\rm chan}$. The example needs both steps. With singular data the inverses in the proof can fail. Check the supported directions and the output metric before reducing the problem.

Here is a way to use the table when you have a model to compress. Decide whether you will remove a channel or keep both and round their values. The last row is a good candidate for rounding both. The middle row is a good place to remove one. Write down the error you expect before you test the actual rounding rule.

<a id="section-a-check-on-the-answer-you-saved"></a>

### A check on the answer you saved

Return to the students who wrote 1, 7 and 9. A reader might need the difference between the scores for 1 and 7. A second reader needs 1 against 9. Make one row of each score difference across examples and scale each row to length one.

If the rows point in the same direction, keep a single number for each image. If they point in slightly different directions, one number can no longer reproduce both exactly. The angle tells us what we lose if we try.

<a id="figure-reader_angle"></a>

**[Figure 15.1 · What does the angle between two scores cost?](#figure-reader_angle)**

![For two unit rows at 0°, 30° and 90°, the minimum energies under unit gain are 1, 1.5 and 2. Projecting onto the bisector instead loses 0%, 6.7% and 50% respectively.](figures/reader_angle.png)

Two distinct lines require two channels for exact recovery. At 30°, a single line loses only about 6.7% of each row’s squared length.

Suppose we can tolerate losing 10% of each row’s squared length. How large an angle permits one shared line?

<details>
<summary><strong>Find the largest angle</strong></summary>

The line halfway between the two rows is within $\theta/2$ of each. Any other line is at least that far from one of them. Projecting onto the halfway line loses a fraction $\sin^2(\theta/2)$ of each squared length. The limit is therefore $\theta=2\arcsin\sqrt{0.1}\approx36.87^\circ$. At $30^\circ$ one coordinate suffices under this error allowance.

</details>

The diagram also gives a cost for storing both rows exactly when each reader has norm at most one. At $30^\circ$ the two coordinates together need energy 1.5, compared with 2 for saving the scores separately. [Study 5](RESEARCH_COMPANION.md#theorem-15-3) derives the curve.

> **Badges:** `[EMPIRICAL]`

In the handwriting test, sharing reduced the median cost from 2 to 1.807. At equal energy, the gain bound improved from 1 to 0.9505. Did that let us guarantee even one more decision against a disturbance of length 0.25? The median was **242 out of 242 for both methods**. We would keep the two direct scores.

<a id="section-before-and-after-rounding"></a>

### Before and after rounding

For a proposed coordinate change in a trained network, first compare logits *before* rounding on the same inputs. Record the largest absolute logit difference, the mean KL divergence and how often the winning token changes. A discrepancy here calls for checking normalization, position rotations and shared weights, especially whether the output matrix still shares the input embeddings. Passing these tests on a sample cannot establish an algebraic identity on all inputs.

Now round the two models. In the first example, undoing the scale of $1{,}000$ could never restore a weight rounded to zero. [Chapter 16](#chapter-16) asks when a rounding rule respects the same changes of coordinates as the network.

<a id="section-sources-and-contributions-for-chapter-15"></a>

#### Sources and contributions for Chapter 15

Balancing two matrices comes from linear systems. We apply it to the second moments of hidden activations and the sensitivity of the output. The example shows why deleting one coordinate and rounding both call for different choices.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [15.1](#theorem-15-1) | [Minimum roundoff](https://doi.org/10.1109/TCS.1976.1084254), [balancing](https://doi.org/10.1109/TAC.1981.1102568) and [equalization](https://proceedings.mlr.press/v80/mianjy18b/mianjy18b.pdf#page=3) | Choose coordinates for noise, then compare the deletion cost before and after mixing |

The companion follows a [shared reader](RESEARCH_COMPANION.md#study-5), an [edit to one fact](RESEARCH_COMPANION.md#study-6) and a [bit that must remain writable](RESEARCH_COMPANION.md#study-7). It then traces [noise through a network](RESEARCH_COMPANION.md#study-8) and asks what [a command](RESEARCH_COMPANION.md#study-9) or [a late sign](RESEARCH_COMPANION.md#study-10) forces the machine to store.

[Source notes for Studies 5–10](RESEARCH_COMPANION.md#section-sources-and-contributions-for-chapter-15) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/15.md)

---

<a id="chapter-16"></a>

<a id="section-chapter-16-quantization-is-a-discrete-decision-problem"></a>

## Chapter 16 · Quantization Is a Discrete Decision Problem
<a id="section-rounding-a-weight-compensating-for-the-error-and-deciding-wh"></a>

### *Rounding a weight, compensating for the error and deciding where to spend a bit*

[Sources and contributions](#section-sources-and-contributions-for-chapter-16)

<a id="section-what-moves-when-a-weight-doubles"></a>

#### What moves when a weight doubles?

A file format offers three values, $-1,0,1$. Round $0.4$ to the nearest one. Now multiply $0.4$ by two, round, then divide the result by two. The first calculation gives zero. The second gives $1/2$. Doubling the weight moved it past the boundary at $0.5$.

What would happen if we doubled the permitted values too?

<a id="figure-quantizer_grid"></a>

**[Figure 16.1 · What happens to the rounding boundaries?](#figure-quantizer_grid)**

![On the grid {−1, 0, 1}, 0.4 rounds to 0. Doubling the point gives 0.8, which rounds to 1 and returns to 0.5. Double the grid too and 0.8 rounds to 0 again.](figures/quantizer_grid.png)

Rescaling the point and the grid together preserves which codeword wins. Rescaling only the point can change the decision.

Try $w=0.25$ and then $w=0.26$. The figure sends ties to zero, so the first two rows agree at $0.25$. On the next step doubling only the weight crosses the boundary. For every $1/4<w\le1/2$, the original grid returns zero and the rescaled calculation returns $1/2$.

A **codebook** $\mathcal C$ lists the vectors a quantizer may store. For a finite nonempty codebook in $\mathbb R^n$ and positive definite matrix $M$, let
$$P_{\mathcal C,M}(w)=\arg\min_{c\in\mathcal C}(w-c)^\top M(w-c).$$
This is the set of all nearest codewords. For an invertible change of coordinates $G$, use $M'=G^{-\top}MG^{-1}$ so that corresponding displacements have equal cost.

[QuaRot](https://arxiv.org/pdf/2404.00456#page=3) exploits compensating rotations in a network. The question here concerns a single rounding operation. Include every tied minimizer in its answer.

> **Badges:** `[PROVED]`

<a id="theorem-16-1"></a>

> **Theorem 16.1 · When rounding respects a coordinate change.** The equality
> $$P_{\mathcal C',M'}(Gw)=G P_{\mathcal C,M}(w)$$
> holds for every $w$ if and only if $\mathcal C'=G\mathcal C$.
>
> [Lean · Partly verified](#section-addresses-and-approximation)

**Proof.** If every codeword moves with the input, the two lists of costs agree entry by entry because
$$(Gw-Gc)^\top M'(Gw-Gc)=(w-c)^\top M(w-c).$$
Conversely, take $w=c$ for any $c\in\mathcal C$. Its only nearest codeword is itself. The equality then forces $Gc\in\mathcal C'$. For any $c'\in\mathcal C'$ take $w=G^{-1}c'$ and reason in reverse. This gives both inclusions. $\square$

Even with equal sets, a program that returns one value must make corresponding choices at ties. On our three-level grid the reflection $G=-1$ maps the codebook onto itself. Would choosing the larger codeword at each tie respect reflection?

<details>
<summary><strong>Test the two midpoints</strong></summary>

> **Badges:** `[COUNTEREXAMPLE]`

The larger nearest codeword at $0.5$ is 1. At $-0.5$ it is 0. Reflecting the first answer gives $-1$, so this tie rule breaks the symmetry. Choosing the codeword closest to zero resolves both ties consistently on this grid.

</details>

<a id="section-stored-numbers-and-file-formats"></a>

#### Stored numbers and file formats

In the [llama.cpp block layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h), `IQ2_XS` stores 256 weights together using a shared half-precision scale, packed subscales and discrete vector codes. Permuting hidden units can change which weights share a scale. A rotation can also introduce correlations that diagonal `imatrix` statistics omit. A format with a fixed set of encodings need not contain the transformed codebook.

> **Badges:** `[EMPIRICAL]`

The following results come from the `Qwen/Qwen3-4B` study. Each column reports the change in WikiText-103 perplexity relative to the stock encoder for that format. Positive numbers mean higher perplexity. The unquantized BF16 model scored 14.0373. That score is a reference, separate from the controls used to compute the percentages.

| Change before native quantization | `IQ2_XS` | `IQ3_XXS` | Additional issue |
|---|---:|---:|---|
| SwiGLU permutation | +7.84% | +2.10% | Grouping can change |
| Weight RMS equalization (F1) | +0.43% | +0.038% | Small changes in both tests |
| AWQ-style scaling (F2) | Unreported | +2.62% | One format reported |
| Norm folding | +288.7% | +88.8% | Untying added 0.778 GB |
| Signed Paley | +283.3% | +66.4% | File grew by 0.778 GB |
| Block Hadamard | +1362.6% | +137.7% | File grew by 0.778 GB |

> **Badges:** `[EMPIRICAL]`

In a separate PyTorch comparison at 3.0 bits per weight, an orthogonal Hadamard transform with one-dimensional `PA-GPTQ` reduced perplexity from 13.569 to 13.030, a 3.97% decrease. This comparison has its own control. The three largest increases above also came with a larger file. The theorem gives a mechanism by which rounding can change. These measurements alone cannot isolate the effect of the rotation, and the native control perplexities are needed for comparisons across formats.

<a id="section-repairing-an-error-with-the-next-weight"></a>

#### Repairing an error with the next weight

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

<a id="section-compensation-across-a-matrix"></a>

#### Compensation across a matrix

GPTQ rounds one weight at a time, adjusting unrounded weights to reduce reconstruction error on calibration inputs. The two-sided version also compensates across output rows. [Chen, Hoefler and Alistarh](https://arxiv.org/abs/2607.27042) give a two-sided adaptive rounding algorithm. Here we calculate the loss for a specific order of updates.

Write $W$ for the original $m\times n$ weights and $Q$ for their rounded values. Let $H$ weight errors across input columns and $\Gamma$ across output rows, both positive definite. We measure
$$L(Q)=\operatorname{tr}\big(\Gamma(W-Q)H(W-Q)^\top\big).$$
Take upper triangular inverse Cholesky factors $U^\top U=H^{-1}$ and $V^\top V=\Gamma^{-1}$. Define $S_j=U_{jj}^{-2}$ and $\widetilde S_i=V_{ii}^{-2}$. The name Kronecker-GPTQ comes from the shape of this metric. If we stack the columns of $W-Q$ into a single vector, its quadratic cost uses the **Kronecker product** $H\otimes\Gamma$. Block $j,k$ equals $H_{jk}\Gamma$, so it couples columns $j$ and $k$. A pivot $S_j$ is the remaining cost after the later columns have done all they can to compensate for column $j$. The same interpretation applies to $\widetilde S_i$ for rows.

1. Begin with a working copy of $W$. When starting row $i$, save its current values as $b$. Copy $b$ into a separate working row $a$ and process columns from left to right.
2. At column $j$ round the current $a_j$ to $Q_{ij}$. Set $\delta_{ij}=a_j-Q_{ij}$ and subtract $\delta_{ij} U_{jk}/U_{jj}$ from each later $a_k$.
3. After completing the row, subtract $(V_{i\ell}/V_{ii})(b-Q_{i,:})$ from each later working row $\ell$. Move on to the next row.

> **Badges:** `[PROVED]`

The $\delta_{ij}$ measure errors against *updated* entries. For any choices of rounded values under this feedback rule,
$$L(Q)=\sum_{i,j}\widetilde S_i S_j\,\delta_{ij}^2.$$

<details>
<summary><strong>Why the row and column pivots multiply</strong></summary>

Set $E_{ij}=\delta_{ij}/(V_{ii}U_{jj})$. Each earlier column $j$ contributed $\delta_{ij}U_{jk}/U_{jj}$ to the difference between $b_k$ and the value at rounding. Including the final error at $k$ gives $b-Q_{i,:}=V_{ii}E_{i,:}U$. Each earlier row $a$ contributed $V_{ai}E_{a,:}U$ to the difference between the original row and $b$. Summing gives $W-Q=V^\top E U$. Now $UHU^\top=I$ and $V\Gamma V^\top=I$, so
$$L(Q)=\operatorname{tr}\big((V\Gamma V^\top)E(UHU^\top)E^\top\big)=\|E\|_F^2.$$
The two sets of pivots follow by substituting for $E_{ij}$.

</details>

> **Badges:** `[NUMERICALLY CHECKED]`

On 15 synthetic problems with $24\times32$ weight matrices at 3 bits, we measured a maximum relative discrepancy of $1.26\times10^{-14}$ in double precision. Our quadratic loss was 56% lower than for one-dimensional GPTQ and 84% lower than for rounding to nearest. The identity accounts for the loss of a given sequence of choices. A different sequence could do better.

<a id="section-which-layer-gets-the-extra-bit"></a>

#### Which layer gets the extra bit?

Every pivot satisfies $0<S_j\le H_{jj}$. Two matrices can have identical diagonal entries and quite different pivots, as the correlation example shows. The product $\prod_j S_j=\det H$ does not determine the sum. A diagonal matrix can have arbitrarily small determinant and still satisfy $\sum_j S_j=\operatorname{tr}H$.

> **Badges:** `[NUMERICALLY CHECKED]`

In one example two layers with identical weights both had trace 64. Their pivot sums were 2.95 and 64. The two allocations below used the same average of 2.5 bits per weight.

| How the layers were priced | Bits for the correlated layer | Bits for the isotropic layer | Measured GPTQ loss |
|---|---:|---:|---:|
| Errors before compensation | 3 | 2 | 4.6586 |
| Errors after compensation | 2 | 3 | 1.0354 |

Reversing the allocation cut the loss by a factor of 4.50 in this example. Equal traces alone would give no reason to choose either allocation.

<a id="section-a-rotation-and-a-new-pivot-order"></a>

#### A rotation and a new pivot order

Return to $P=\operatorname{diag}(9,1)$ and $Q=I$ from Chapter 15. Here $Q$ again denotes the downstream metric. In the original basis the two pivots of $P$ sum to 10. A rotation can produce
$$\widetilde P=\begin{pmatrix}7&\sqrt{12}\\\sqrt{12}&3\end{pmatrix}.$$
Check its trace and determinant. The eigenvalues are still 9 and 1, but the pivots are now $7-12/3=3$ and $3$. Their sum is 6. With product 9 they cannot have a smaller sum.

<details>
<summary><strong>The minimum in any dimension</strong></summary>

For positive definite $P,Q$ under unrestricted invertible changes of coordinates, define
$$J_{\rm comp}=\frac{\operatorname{tr}(\widetilde Q)}{d}\sum_j S_j(\widetilde P).$$
Apply the arithmetic–geometric mean inequality to the eigenvalues of $\widetilde Q$ and the pivots of $\widetilde P$. Their respective products are the two determinants, so
$$J_{\rm comp}\ge d\det(\widetilde P\widetilde Q)^{1/d}=d\det(PQ)^{1/d}.$$
Take $M=RQ^{1/2}$. This makes $\widetilde Q=I$ for every orthogonal $R$. The geometric mean decomposition of Jiang, Hager and Li provides a rotation $R$ giving equal triangular diagonal magnitudes in the required elimination order, hence equal Schur pivots. Both inequalities are then equalities.

Chapter 15's minimum for $J_{\rm row}$ divided by this minimum equals $(\operatorname{AM}(\sigma)/\operatorname{GM}(\sigma))^2$, where the two means use the Hankel singular values. A rotation chosen to equalize pivots after balancing can leave $\widetilde Q$ nonscalar. In that case it misses the second equality condition.

</details>

In this example the lowest cost for the marginal noise models was 8. The compensated model reaches 6 because the second weight is allowed to respond to the first error. The two numbers refer to different procedures.

> **Badges:** `[EMPIRICAL]`

There is a further cost when a continuous repair must be rounded again. In the `PA-AM` test, projecting a ridge correction on the SwiGLU `down_proj` back onto the discrete two-bit GGML codebook raised validation KL from 0.35524 to 0.39048. A local quadratic loss by itself has no way to say how much the final token probabilities will change. In the next chapter an encoder improves reconstruction on every one of 252 tensors. What happens to the model’s predictions?

<a id="section-sources-and-contributions-for-chapter-16"></a>

#### Sources and contributions for Chapter 16

**What we contribute.** We test whether the new grid contains every transformed codeword and what happens at ties. We also check the rounding error in two directions and show how a file format can reverse an allocation decision.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [16.1](#theorem-16-1) | [Compensating rotations](https://arxiv.org/pdf/2404.00456#page=3) and [incoherence processing](https://arxiv.org/pdf/2307.13304#page=1) | Check the entire nearest set and test an implementation’s tie rule separately |
| Compensation | [GPTQ, Algorithm 1](https://arxiv.org/pdf/2210.17323#page=5) and [GPTQ-2D](https://arxiv.org/pdf/2607.27042#page=1) | Compare two bit allocations on the same two layers |
| Equal pivots | [Geometric mean decomposition](https://doi.org/10.1016/j.laa.2004.09.018) | Distinguish pivot equalization from the effect of a fixed grid |

[Derivations and checks for Chapter 16](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/16.md)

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

<a id="section-chapter-17-the-token-that-was-almost-invisible"></a>

## Chapter 17 · The Token That Was Almost Invisible
<a id="section-how-calibration-weights-affect-attention-token-probabilities"></a>

### *How calibration weights affect attention, token probabilities and answer choices*

[Sources and contributions](#section-sources-and-contributions-for-chapter-17)

<a id="section-a-failure-in-the-reconstruction-test"></a>

#### A failure in the reconstruction test

> **Badges:** `[EMPIRICAL]`

We compressed `Qwen/Qwen3-4B` twice in the `IQ2_XS` format. Both files used 1,348,143,104 bytes. Both encoders saw the same 32,768 calibration tokens from five domains. The stock encoder, `L`, used `llama-quantize --imatrix`. Our encoder, `encE`, adjusted later weights to compensate for earlier rounding errors, using blocks of 256, a rank-32 Woodbury correction and subgroup refinement.

For a matrix of weight errors $E$, the usual calibration test averages squared output errors over input vectors $x_t$. The second-moment matrix $H_0$ makes this calculation inexpensive.
$$\frac1N\sum_t\|Ex_t\|^2=\operatorname{tr}(EH_0 E^\top),\qquad H_0=\frac1N\sum_t x_t x_t^\top.$$

Which file would you use? First look only at the reconstruction tests.

| Test | Result for `encE` relative to stock |
|---|---|
| Calibration (`C`) | Error fell 52.7%. All 252 tensors improved. |
| Held-out reconstruction (`V_short`) | Error fell 46.9%. All seven tensor types improved. |

Now ask the model to predict words. On `V_short` the mean KL divergence from the teacher rose 18.4%, from 0.57246 to 0.67791. WikiText-103 test perplexity rose from 20.82 to 32.55. The reconstruction error fell on unseen examples even as both measures of word prediction got worse. Where did the extra errors occur?

> **Badges:** `[EMPIRICAL]`

We changed one family of tensors at a time. Key projections (`attn_k`) accounted for about 1.5% of the weights. Changing only those to `encE` increased `V_short` KL by 26.52%. In a separate test on the longer validation set `V`, we used `encE` everywhere except the keys. KL was 0.43787 against 0.55493 for the stock file, a drop of 21.09%. The two tests point to the key projections. `V_short` is only half of `V`, so their percentages cannot be subtracted to estimate the effect of a single change.

<a id="section-the-weight-of-the-first-token"></a>

#### The weight of the first token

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
<summary><strong>From a local weight change to token KL</strong></summary>

Let $e=\operatorname{vec}(E)$ and let $z_u$ denote the logits at position $u$. Write $p_u=\operatorname{softmax}(z_u(W))$ for the teacher probabilities. At the teacher logits the gradient of the forward KL vanishes and the Hessian is $F_u=\operatorname{diag}(p_u)-p_up_u^\top$. This follows by differentiating the log of the sum of exponentials. With locally bounded third derivatives and fixed nonnegative weights $w_u$, Taylor expansion gives
$$\sum_u w_u D_{\rm KL}\big(p_u\Vert\operatorname{softmax}(z_u(W+E))\big)=\tfrac12\sum_u w_u(J_u e)^\top F_u (J_u e)+O(\|e\|^3).$$
For a shared linear layer the logit Jacobian satisfies $J_u e=\sum_t B_{ut}Ex_t$, where $B_{ut}$ carries a local output change at $t$ to the logits at $u$ through the rest of the network. The quadratic metric on $e$ is therefore $\sum_u w_u J_u^\top F_u J_u$. Substitution produces cross terms between uses of the same weight. The reconstruction test adds separate squares and ignores those terms. The expansion is local, so at low precision the higher-order remainder also deserves attention.

</details>

<a id="section-giving-sequence-starts-more-weight"></a>

#### Giving sequence starts more weight

Collect three groups of input vectors from the calibration tokens. The first group is every position, as before. For the other two, cut the same tokens into 64 pieces of 512 and run each piece with no earlier context. Position 0 of every piece gives 64 starts. Positions 1 through 3 give 192 vectors from the early prefix. In group $g$, compute $H_g=N_g^{-1}\sum_{t\in g}x_t x_t^\top$. Assume each group has positive trace. Scale all three matrices to the trace $\tau$ of the first one, then choose positive weights $\omega_g$ summing to one.
$$H_\omega=\sum_g\omega_g\,\frac{\tau}{\operatorname{tr}H_g}H_g.$$
The mixture has trace $\tau$. Each group receives exactly its assigned share. In particular,
$$\operatorname{tr}(E H_\omega E^\top)=\sum_g\omega_g h_g(e),\qquad h_g(e)=\tau\frac{\sum_{t\in g}\|Ex_t\|^2}{\sum_{t\in g}\|x_t\|^2}.$$
This is trace normalization. How should we choose the shares?

Suppose we can bound the effect of each group on the output we care about. Write $A_g e$ for its contribution to the linearized response. The constant $L_g$ measures how large that response can be relative to the group's reconstruction error.

The choice that minimizes the first factor below has the same form as [Neyman allocation](https://doi.org/10.2307/2342192). The sensitivity constants play the role of stratum weights times standard deviations.

> **Badges:** `[PROVED]`

<a id="theorem-17-1"></a>

> **Theorem 17.1 · A bound for a weighted calibration loss.** Suppose $Ae=\sum_g A_g e$ and $\|A_g e\|\le L_g\sqrt{h_g(e)}$. Then
> $$\|Ae\|^2\le\left(\sum_g\frac{L_g^2}{\omega_g}\right)\left(\sum_g\omega_g h_g(e)\right).$$
> If every $L_g>0$, the first factor has unique minimum $(\sum_gL_g)^2$ at $\omega_g=L_g/\sum_j L_j$.
>
> [Lean · Partly verified](#section-addresses-and-approximation)

**Proof.** Bound $\|Ae\|$ by the sum of the group norms. Apply Cauchy–Schwarz to the vectors with entries $L_g/\sqrt{\omega_g}$ and $\sqrt{\omega_g h_g(e)}$. For the minimum, apply it again with second vector $\sqrt{\omega_g}$. Equality now requires $L_g/\omega_g$ to be constant. $\square$

Minimizing the first factor need not minimize the whole bound. The theorem also needs the constants $L_g$, and we never measured them. In the experiment we chose the weights $(0.65,0.25,0.10)$ for all positions, starts and early prefix **by hand**. They do not come from Theorem 17.1. The `Gnomon v2.1` encoder also shrank off-diagonal terms by 20%, using
$$H_{\rm reg}=0.80H_\omega+0.20\operatorname{diag}(H_\omega),$$
where $\operatorname{diag}$ keeps just the diagonal in a matrix of the same size. There was a third change. To keep the calculation stable, the encoder adds a fraction of the average diagonal entry to every diagonal entry. This is called **damping**. The fraction was 0.01 in the first encoder and 0.05 in `Gnomon v2.1`.

> **Badges:** `[EMPIRICAL]`

Next we took the stock file and replaced only its keys with keys from the revised encoder. Validation KL on `V` was 0.46996, which is 15.31% below the stock file. An earlier test of this kind had given 0.46670, with WikiText-103 perplexity down 6.46%. We could not recover the exact keys or the damping behind that one, so we use the later figure. Applied across all 36 layers, the block and rank-32 Nyström approximation with Woodbury updates gave KL 0.35524. The full matrix gave 0.32951. Thus the smaller method recovered $(0.55493-0.35524)/(0.55493-0.32951)\approx88.59\%$ of the full matrix's improvement. The reported ratio of full to approximate metric memory ranged from 8.9 to 33.8.

<a id="section-which-change-helped"></a>

#### Which change helped?

The revised encoder makes three changes. It uses the mixture of starts and early prefixes, it shrinks the off-diagonal terms and it adds damping. Any of them might account for the gain. Which would you bet on?

> **Badges:** `[EMPIRICAL]`

We tested them separately. Each row below puts one set of keys into the stock file and leaves every other tensor alone. All six files have the same size. We scored them on `V` and on 13 more texts, picked by a fixed rule before any of them was scored.

| Keys | Mixture | Shrinkage | Damping | KL on `V` | KL on 13 new texts | Key error at position zero |
|---|---|---|---:|---:|---:|---:|
| Stock | | | | 0.555 | 0.628 | 0.224 |
| First encoder | No | No | 0.01 | 0.688 | 0.800 | 0.375 |
| More damping | No | No | 0.05 | 0.664 | 0.786 | 0.370 |
| Mixture | Yes | No | 0.05 | 0.472 | 0.522 | 0.022 |
| Shrinkage | No | 20% | 0.05 | 0.544 | 0.622 | 0.281 |
| Mixture and shrinkage | Yes | 20% | 0.05 | 0.470 | 0.521 | 0.023 |

**The mixture is enough.** Compare the last four rows, which share one damping value. The mixture alone lowered KL on all nine sequences of `V` and on all 13 new texts. It brought about 99% of the improvement that the two changes bring together. It also beat the stock file on every text.

**Shrinkage repairs some of the same damage.** Alone it brought about 62% of that improvement. That left it roughly level with the stock file, which it beat on four of the nine sequences and eight of the 13 new texts. Once the mixture is in place, shrinkage adds almost nothing. The change in KL was −0.0025 [−0.0055, 0.0008] on `V` and −0.0012 [−0.0060, 0.0028] on the new texts. Both ranges include zero.

More damping helped a little by itself. KL fell on eight of the nine sequences and 11 of the 13 new texts. We did not test it together with the mixture at the lower value.

**So was it the first token?** The test supports that story without proving it. The mixture cut the key error at position zero from 0.370 to 0.022, far below the stock file. But it does more than add weight there. It also gives 10% to positions 1 through 3, and it takes its starts from 64 fresh contexts instead of 13. To single out position zero, keep those 64 contexts and change the two weights one at a time.

Position zero is also not the whole story. Shrinkage alone gave a lower overall KL than the stock file with a *larger* key error there.

How far can you trust these numbers? The ranges come from resampling whole texts. One paper supplies half the positions in `V`, and three papers supply 71% of the new ones. The new texts come from the same collections as `V`. The position-zero probe covers nine sequences that begin with only six different tokens. In layers 32 through 35 it gives cosines of 0.970 for the stock file and 0.881 for the first encoder, where the earlier log had 0.982 and 0.849. The direction agrees. We did not use the reserved text `T` or ask any test questions, so this explains the token loss and says nothing about answers.

[Recount the comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/evidence/2026-12-31-ch17-keys) from the KL of every text. The folder also has the selection rule and the file hashes.

<a id="section-the-answers-we-gained-and-lost"></a>

#### The answers we gained and lost

The study reserved 100,000 next-token positions (`T`) across code, math, multilingual text, prose and scientific writing. It also measured WikiText-103 test perplexity and answers to 500 MMLU-Pro questions. The first four comparisons match serialized bytes exactly. The three Unsloth files are larger than ours.

> **Badges:** `[EMPIRICAL]`

Start with the token losses. A positive KL reduction favors the new encoder. Brackets give the reported 95% intervals in percent. A negative perplexity change favors the new encoder.

| Row | Format | Comparator | Mean KL reduction | Perplexity change |
|---:|---|---|---:|---:|
| 1 | `IQ2_XXS` | Stock `L`, 1.241 GB | 37.96% [33.0, 42.9] | −20.55% |
| 2 | `IQ2_XS` | Stock `L`, 1.348 GB | 25.00% [23.4, 26.7] | −6.90% |
| 3 | `Q4_K_M` | Stock `L`, 2.491 GB | 21.47% [19.0, 23.9] | −4.00% |
| 4 | `IQ3_XXS` | Stock `L`, 1.664 GB | 25.10% [23.6, 26.6] | −3.71% |
| 5 | `IQ2_XXS` | Unsloth `U`, 8.7 MB larger | 40.11% [34.8, 45.3] | −25.92% |
| 6 | `IQ3_XXS` | Unsloth `U`, 4.2 MB larger | 30.83% [29.5, 32.2] | −8.96% |
| 7 | `Q4_K_M` | Unsloth `Q4_K_XL`, 49.1 MB larger | 16.01% [13.3, 18.7] | −1.83% |

> **Badges:** `[EMPIRICAL]`

All seven rows favor the new encoder. Now count the answers that changed. A gain is a question only the new encoder got right. A loss is a question only the comparator got right. The margin is the log probability of the correct letter minus that of the best wrong letter. Its column gives the mean change in nats.

| Row | Accuracy, ours and theirs | Gains / losses | Change, points | Two-sided $p$ | Margin | Recorded decision |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 14.6%, 10.2% | 43 / 21 | +4.4 [1.1, 7.3] | 0.0081 | +7.18 | Pass |
| 2 | 16.4%, 9.8% | 49 / 16 | +6.6 [3.4, 9.2] | 0.00005 | +5.30 | Pass |
| 3 | 26.0%, 22.2% | 25 / 6 | +3.8 [1.6, 5.3] | 0.0009 | +0.75 | Pass |
| 4 | 21.4%, 25.0% | 30 / 48 | −3.6 [−7.0, 0.1] | 0.054 | −1.17 | **Fail** |
| 5 | 14.6%, 11.4% | 55 / 39 | +3.2 [−0.8, 7.0] | 0.12 | +10.73 | Pass |
| 6 | 21.4%, 20.2% | 29 / 23 | +1.2 [−1.8, 4.1] | 0.49 | +0.71 | Pass |
| 7 | 26.0%, 25.0% | 18 / 13 | +1.0 [−1.4, 3.2] | 0.47 | +0.52 | Pass |

The $p$ values come from an exact sign test on the changed answers. The brackets are 95% intervals from the same test. We [added both](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) after the study, with no adjustment for making seven comparisons. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) give right or wrong for every question and model.

**Look at the accuracies before the gains.** MMLU-Pro offers up to ten answers, so guessing scores a little over 10%. The comparators in rows 1, 2 and 5 scored 10.2%, 9.8% and 11.4%. At that size they were no better than guessing. Our encoder lifted them to about 15%, which is still a poor score. In row 3 the stock file could already answer some questions, and ours answered more.

The gains in rows 1 to 3 are larger than chance would explain. Those in rows 5 to 7 are not. Their intervals include zero, and they allow losses of 0.8, 1.8 and 1.4 points. Against Unsloth we found lower token loss and **no clear change in accuracy**.

**How were the answers read?** The model returned its 64 likeliest next tokens, and the scorer looked for answer letters among them. A missing letter received −30 nats. Ties went to the earliest letter. In row 1 the stock file has a margin of exactly zero on 164 of the 500 questions. That is what we would see if none of its letters made the list, and its score on those questions is the score of always answering A. The other 336 questions still favor our encoder, by 24 gains to 9 losses. The floor also means that large margin changes depend partly on our choice of −30. The [scoring audit](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/mmlu-scoring-audit.md) has the details. These accuracies do not belong beside scores from an ordinary MMLU-Pro leaderboard.

**What does “Pass” mean?** The plan was written before scoring. A file could not do worse than its comparator by more than these amounts.

| Measure | Largest loss allowed |
|---|---:|
| WikiText-103 perplexity | 0.30% higher |
| MMLU-Pro accuracy | 0.50 points lower |
| Mean answer margin | 0.030 nats lower |
| KL in the worst of five domains | 5.0% higher |
| Generation speed | 3% slower |
| Prompt speed | 5% slower |
| Peak memory | 2% higher |

For two files of equal size it also asked for mean KL and the worst 5% of positions to improve by at least 5%, with both intervals above zero. We recomputed the decisions from the saved results. Rows 1 to 3 meet every test that was measured. Row 4 fails on accuracy and on margin.

The original scoring program left two things out. It did not test the KL improvements, which hold in all seven rows. It also never tested **peak memory**. The one reading we have was taken after the server started. It rose by less than 2% in every row, but it is not a peak.

A pass is weaker than it sounds. The accuracy test looks only at the observed change. With 500 questions the intervals above reach two to four points on either side, so a pass does not show that accuracy held.

<a id="section-when-can-a-lower-kl-hide-a-wrong-answer"></a>

#### When can a lower KL hide a wrong answer?

<a id="figure-fig06_attention_sink"></a>

**[Figure 17.1 · Did a better KL score protect the answer?](#figure-fig06_attention_sink)**

![Did a better KL score protect the answer?](figures/fig06_attention_sink.png)

All four formats reduced mean KL across five domains. IQ3_XXS cut it by 25.10% and still lost 3.6 percentage points on MMLU-Pro-500, missing the guardrail.

> **Badges:** `[EMPIRICAL]` · `[FAILED GATE]`

For `IQ3_XXS` against stock `L`, mean KL fell 25.10% and perplexity fell 3.71%. Yet 30 answers became correct and 48 became incorrect. The accuracy change was $(30-48)/500=-0.036$, a loss of 3.6 percentage points. The plan allowed a loss of at most 0.50 points, so the file failed. The two-sided sign test on the 78 changed answers gives $p=0.0535$. A study can reject a candidate for missing a performance target even when the test does not reach the 5% significance level.

The tie distribution below appears in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). We use it to check when a lower average KL can still hide a changed answer.

> **Badges:** `[PROVED]`

<a id="theorem-17-2"></a>

> **Theorem 17.2 · The first tie.** Let $p$ be a positive distribution with unique leader $p_1$ and runner-up $p_2$. The smallest forward KL that allows any competitor to tie or beat the leader is
>
> $$
> \min_{q:\,\exists j>1,\,q_j\ge q_1}D_{\mathrm{KL}}(p\Vert q)
> =p_1\log\frac{2p_1}{p_1+p_2}+p_2\log\frac{2p_2}{p_1+p_2}.
> $$
>
> [Lean · Partly verified](#section-addresses-and-approximation)

**Proof.** Suppose rival $j$ ties or beats the leader. Put $s=p_1+p_j$ and $t=q_1/(q_1+q_j)$, so $t\le1/2$. Grouping answers 1 and $j$, the chain rule for KL gives
$$D_{\mathrm{KL}}(p\Vert q)\ge p_1\log\frac{p_1}{st}+p_j\log\frac{p_j}{s(1-t)}.$$
The right side decreases in $t$ up to $p_1/s$, which exceeds $1/2$. The cheapest permitted value is therefore $t=1/2$, at a cost of $p_1\log(2p_1/s)+p_j\log(2p_j/s)$. Its derivative in $p_j$ is $\log(2p_j/s)<0$, so the runner-up is the cheapest rival. Replacing $p_1$ and $p_2$ by their average and leaving every other answer alone attains the bound. $\square$

[Theorem 14.1](RESEARCH_COMPANION.md#theorem-14-1) in the companion prices the loss of several ranks at once, in either direction of KL.

The **decision margin** is the winning score minus its nearest rival, whether or not the winner is correct. For $p=(0.52,0.45,0.03)$ the distribution $(0.485,0.485,0.03)$ reaches the tie at just 0.00253 nats. If the logits change by $\delta$, any pairwise margin changes by at most $\max_j\delta_j-\min_j\delta_j\le2\|\delta\|_\infty$. These are tests for one distribution or one decision. The mean token KL in the table was measured on a separate set of texts.

<a id="section-a-choice-under-a-byte-budget"></a>

#### A choice under a byte budget

> **Badges:** `[EMPIRICAL]` · `[FAILED GATE]`

The `Gnomon-RD` allocator used a mixed-integer linear program to distribute bits across tensors. We compared it with the uniform `Gnomon v2.1` encoder at exactly the `L_IQ2_XS` byte count. The result was mixed.

| Measure | Change with the allocator | Favors |
|---|---:|---|
| Mean KL on `T` | 0.45781 to 0.49972, up 9.16% [7.6, 10.7] | Uniform |
| Mean KL over the worst 5% of positions | 3.714 to 3.932, up 5.88% [4.1, 7.7] | Uniform |
| WikiText-103 perplexity | 19.38 to 18.40, down 5.09% | Allocator |
| MMLU-Pro, 500 questions | 16.4% to 15.2%, 41 gains, 47 losses, −1.2 points [−5.0, 2.7] | Neither clearly |
| Mean answer margin | −4.15 nats | Uniform |

The study recorded this as a failure of the allocator. The perplexity figure points the other way, and the saved results confirm it.

How can both be right? KL compares every token probability with the original model. Perplexity looks only at the token that came next. The texts differ too. KL rose in all five domains of `T`, by 5.8% for multilingual text and by 13.4% for code. WikiText is one kind of prose. A file can predict that text better while drifting further from the original model.

The allocator did beat the **stock** file of the same size. Mean KL fell 18.13% [16.4, 20.0]. Accuracy was 15.2% against 9.8%, with 57 gains and 30 losses. Giving every tensor the same format was simpler and did better still.

On the 27B model, two three-tier reallocations also increased KL, by 12.9% and 16.9%. The extra true loss incurred by following an approximate objective is called **surrogate regret**. We can bound it when we know how far the approximation can err on every feasible allocation.

> **Badges:** `[PROVED]`

<a id="theorem-17-3"></a>

> **Theorem 17.3 · Choosing an allocation using a surrogate.** Let $a^*$ minimize the true loss $L$ and let $\widehat a$ minimize the surrogate $\widehat L$ over the same nonempty feasible set $\mathcal A_B$. If $\sup_{a\in\mathcal A_B}|L(a)-\widehat L(a)|\le\epsilon$, then $L(\widehat a)\le L(a^*)+2\epsilon$.
>
> [Lean · Partly verified](#section-addresses-and-approximation)

**Proof.** Pay for prediction error once at the selected allocation and once at the true optimum. The same two comparisons appear in [uniform convergence arguments](https://doi.org/10.1017/CBO9781107298019) for empirical risk minimization.

$$
L(\widehat a)\le\widehat L(\widehat a)+\epsilon
\le\widehat L(a^*)+\epsilon\le L(a^*)+2\epsilon.
$$

One possible source of error is the interaction between tensors. Let $v_i$ be the first-order response to the error $e_i$ in tensor $i$, measured in the output metric. For the local KL approximation above, let $J_{u,i}$ map a change in tensor $i$ to the corresponding first-order change in the logits at position $u$. Stack the vectors $\sqrt{w_u/2}\,F_u^{1/2}J_{u,i}e_i$ over positions to form $v_i$. The quadratic part of the loss is
$$\left\|\sum_i v_i\right\|^2=\sum_i\|v_i\|^2+2\sum_{i<j}\langle v_i,v_j\rangle.$$
Pricing the tensors separately omits the last sum. If no uniform error bound is available, the theorem gives no numerical guarantee. A regression by itself does not identify which term caused it.

> **Badges:** `[EMPIRICAL]`

The speed comparison needs its own measurement too. On the 35B MoE suite, `Gnomon-KL-IQ1M-10.82 GB` ran 20.98% faster at prefill and 5.85% faster at decode than the smaller 10.34 GB `IQ1_M`. In that test, ordering by size would have picked the slower model.

<a id="section-lab-f-protecting-the-first-position"></a>

#### Lab F · Protecting the first position

Take one input $(0.1,0)$ and 2,500 copies of $(0,1)$. The reference weight is $(1,-1)$. The first candidate $(-1,-1)$ reproduces every ordinary output but reverses the first one. The second candidate $(1,-1.1)$ preserves the first output but changes every ordinary one. The trace share of the first input is about 0.0004%, as in the estimate above. The lab uses two-dimensional inputs so we can follow the entire calculation.

Assign the first coordinate a fraction $\omega$ of the trace. How far must the slider move before rounding changes? Predict the threshold from the two squared errors.

<a id="figure-sink"></a>

**[Figure 17.2 · When does the quantizer change its mind?](#figure-sink)**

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

> **Badges:** `[NUMERICALLY CHECKED]`

With the first codeword all 2,501 positions have the same normalized first coordinate. The first position gets exactly $1/2501$ of the last token’s attention. With the second codeword, its share is within 0.005 of the reference. Here the group matrices are diagonal, so the shrinkage step does nothing. In this toy example the change comes entirely from reweighting. In the real model [the mixture also did most of the work](#section-which-change-helped).

In the original study, the revised encoder used the same calibration tokens and existing `llama.cpp` kernels. The reported `TG128` throughput ratios were close to one for the measured stock comparisons. Reusing this test set to choose another weighting would turn it into development data. A new comparison needs fresh texts and questions.

One key can affect many token predictions. A weight in a looped network can affect the same prediction at several depths. Chapter 18 follows those contributions to see when they add and when they cancel.

<a id="section-sources-and-contributions-for-chapter-17"></a>

#### Sources and contributions for Chapter 17

**What we contribute.** We traced one failure to the key projection and calibrated it separately on three groups of tokens, together with shrinkage of the off-diagonal terms and more damping. Separate tests show that the mixture of groups brings nearly all of the improvement. They do not separate position zero from the early prefix. At the same byte count, average KL fell while the model lost 18 correct answers. Our separate attempt to allocate bits by layer raised KL and lowered perplexity.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [17.1](#theorem-17-1) | [Neyman allocation](https://doi.org/10.2307/2342192) | Use group trace to define the actual reconstruction loss and isolate the part controlled by sensitivity |
| [17.2](#theorem-17-2) | [Jain and colleagues, Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25) | Relate a per-question threshold to the failures hidden by a better average KL |
| [17.3](#theorem-17-3) | [Uniform convergence](https://doi.org/10.1017/CBO9781107298019) | State what a bit allocator needs from its surrogate on the feasible set |
| Calibration | [Attention sinks](https://arxiv.org/pdf/2309.17453#page=1), [RSQ](https://arxiv.org/pdf/2503.01820#page=1) and [sink rounding](https://arxiv.org/pdf/2612.21533#page=1) | Report gains and losses separately for the same 500 questions |

[Derivations and checks for Chapter 17](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/17.md)

##### Earlier and related work

- [Shlezinger and Eldar (2021), Deep Task-Based Quantization](https://doi.org/10.3390/e23010104). They design a quantized measurement system for a downstream task. In this chapter we quantize model weights and check which individual decisions change at the same storage cost.
- [Guangxuan Xiao et al. (2024), Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453). The initial tokens attracting substantial attention are the attention-sink phenomenon. The paper studies streaming inference. How much leverage a particular key has depends on the head and the input.
- [Yi-Lin Sung, Prateek Yadav, Jialu Li, Jaehong Yoon and Mohit Bansal (2025), RSQ: Learning from Important Tokens Leads to Better Quantized LLMs](https://arxiv.org/abs/2503.01820). RSQ scales tokens by importance before forming second-order GPTQ statistics. Its attention-based rule is a direct predecessor to reweighting calibration curvature. Here the rule uses three position strata and normalizes each trace.
- [Yongkang Yang et al. (2026), Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization](https://arxiv.org/abs/2612.21533). The December 14 preprint describes learning rounding offsets for the attention sink. It addresses the same vulnerable position with a different intervention.
- [Jerzy Neyman (1934), On the Two Different Aspects of the Representative Method: The Method of Stratified Sampling and the Method of Purposive Selection](https://doi.org/10.2307/2342192). The proportional allocation in Theorem 17.1 has the same optimization form as optimal allocation in stratified sampling. Here the coefficients bound downstream responses and the variables are metric weights.
- [Shubham Anand Jain et al. (2022), PAC Mode Estimation using PPR Martingale Confidence Sequences](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). Appendix D opens with the exact alternative distribution for Theorem 17.2. Average the two leading masses and leave every other mass unchanged. The authors distinguish the tied boundary from a strict change of mode in the lower bound of Shah et al. (2020).
- [Shai Shalev-Shwartz and Shai Ben-David (2014), Understanding Machine Learning: From Theory to Algorithms](https://doi.org/10.1017/CBO9781107298019). Lemma 4.2 gives the standard uniform-error argument for an empirical minimizer. Theorem 17.3 uses the same two error terms for a surrogate on a byte-constrained set.
- [Yubo Wang et al. (2024), MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark](https://arxiv.org/abs/2406.01574). This is the benchmark source. The sampled questions, win and loss counts, decision margins and pass criteria belong to our evaluation. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) hold the accuracies, the plan and the scoring program’s rule.

##### Project records

- [LocalSymmetry / Gnomon Research Series (2026), Hidden Information, public evidence register](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/docs/evidence.json). Claims Q-SINK-IQ2XXS-001 through Q-SINK-IQ3XXS-004-FAIL document the four stock comparisons. Q-RD-MILP-005-FAIL records the 4B allocation test. These entries are project summaries of the historical evaluation.
- [LocalSymmetry (2026), Review evidence for Chapters 17 and 18](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md). Values copied from the original result files, each with its hash. They include right or wrong for 12 models on 500 questions. They are a record of the old runs. Nothing was run again.

---

<a id="chapter-18"></a>

<a id="section-chapter-18-when-a-transformer-thinks-twice"></a>

## Chapter 18 · When a Transformer Thinks Twice
<a id="section-the-value-and-cost-of-a-second-reading"></a>

### *The value and cost of a second reading*

[Sources and contributions](#section-sources-and-contributions-for-chapter-18)

Your model can run the same block again before giving its answer. That saves the space for a second set of weights. It also gives a small rounding error a second chance to reach the output.

Try the three updates below. Each stores the same wrong number. Predict which one will give the **right** answer after two passes.

<a id="section-one-rounding-error-two-passes"></a>

### One rounding error, two passes

Run the same update twice, starting at $h_0=0$.
$$h_{s+1}=a h_s+b.$$
Suppose the stored value of $b$ is too large by $\epsilon$. On the first pass the state is too large by $\epsilon$. On the second pass the old error is multiplied by $a$ and the new error adds another $\epsilon$.

| Update | Error after two passes | Squared error |
|---|---:|---:|
| $h\mapsto h+b$ | $2\epsilon$ | $4\epsilon^2$ |
| $h\mapsto -h+b$ | $0$ | $0$ |
| $h\mapsto 2h+b$ | $3\epsilon$ | $9\epsilon^2$ |

The stored error is identical in all three rows. The effect depends on what the next pass does to the previous state.

<a id="section-errors-from-the-same-weights"></a>

#### Errors from the same weights

Let $e$ be a shared weight perturbation. The Jacobian $J_s$ describes the effect at the final output of changing just the copy used at pass $s$. The chain rule includes all later passes in $J_s$. To first order, the total change is $\sum_{s=1}^T J_s e$. Write $v_s=J_s e$ and assume at least one $v_s$ is nonzero.

When the contributions consistently reinforce one another, we see **coherent error**. The **coherence ratio** compares the actual squared length of this sum with the sum of squares.
$$\mathcal R_T=\frac{\|\sum_s v_s\|^2}{\sum_s\|v_s\|^2}=1+\frac{2\sum_{s<t}\langle v_s,v_t\rangle}{\sum_s\|v_s\|^2}.$$

> **Badges:** `[PROVED]`

The ratio lies in $[0,T]$ by Cauchy–Schwarz. The lower endpoint means complete cancellation. At the upper endpoint every $v_s$ is the same vector. A value of one means the cross terms sum to zero, even if individual terms are large. This is the shared-use calculation of Chapter 17 with a pass index in place of a tensor index.

The ratio is a local prediction. We can check it by rounding the shared weights, running the actual model and comparing the two outputs. [Study 11](RESEARCH_COMPANION.md#study-11) works through that calculation for 17 weights and 16 indices in Lab G. Here we will price a different error, one that enters afresh at every step.

<a id="section-how-many-passes-should-we-run"></a>

### How many passes should we run?

We can answer this for a toy model. It takes an error that shrinks with every pass, takes another that grows, and adds them. A best stopping point is therefore built in. The model shows how to find it. It does not tell you how many passes a transformer should run.

Suppose each pass gives another noisy reading of an initial state. If we can discard a reading for free, collecting one more can never increase the best possible estimation error. A required update to a drifting state has a different cost. We will keep the two errors separate.

**Observability** asks whether clean readings determine the starting state. For the linear system $x_{s+1}=Ax_s$ and $y_s=Cx_s$, stack the observations.
$$\mathcal O_T=\begin{pmatrix} C\\CA\\\vdots\\ CA^{T-1}\end{pmatrix},\qquad \ker\mathcal O_{T+1}\subseteq\ker\mathcal O_T.$$
Each extra reading can only remove ambiguities. Once an entire new block of rows adds no direction, the row space is closed under multiplication by $A$. Every future block stays in that space. This is the Krylov plateau. Repeating a reading can still reduce variance.

Take $A=\operatorname{diag}(\rho,1)$ with $\rho>1$, $C=I$, and observations with centered noise of identity covariance across coordinates and times. Write $S_T=\sum_{s=0}^{T-1}\rho^{2s}$. Separately, suppose a drift variable starts at $d_0=0$ and obeys $d_{s+1}=\rho d_s+\sigma\xi_s$ with independent centered unit-variance innovations independent of the observations. Every additional pass requires another drift update. The drift never touches the readings or the estimate. That independence is an assumption, and it is what lets us add the two errors.

The two ingredients are standard. More readings shrink the [error of the initial estimate](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=20). Running the drift update again [propagates its variance](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4). When does the second cost exceed the first saving?

The next theorem is numbered 18.2 because [Theorem 18.1](RESEARCH_COMPANION.md#theorem-18-1) is in the research companion.

> **Badges:** `[PROVED]`

<a id="theorem-18-2"></a>

> **Theorem 18.2 · A stopping rule for a toy drift model.** Define risk as the expected squared error of the least-squares estimate of $x_0$ from $T$ observations plus $\mathbb E[d_T^2]$. Then
> $$R_T(\sigma)=\frac1T+\frac1{S_T}+\sigma^2 S_T.$$
> For $\sigma>0$ the earliest minimizing depth $T^\star(\sigma)$ is the first integer $T\ge1$ for which
> $$\sigma^2\ge h_T,\qquad h_T=\frac{1}{S_T S_{T+1}}+\frac{1}{T(T+1)\rho^{2T}}.$$
> Such a depth always exists.
>
> [Lean · Partly verified](#section-repeated-computation)

**Proof.** The two observation columns are orthogonal, with squared lengths $S_T$ and $T$. Least squares divides each column's dot product with the observations by its squared length. This gives error variances $1/S_T$ and $1/T$. Expanding the recurrence gives $d_T=\sigma\sum_{s=0}^{T-1}\rho^{T-1-s}\xi_s$. By independence the variances add to $\sigma^2 S_T$.

Now subtract the risk at $T$ from the risk at $T+1$. Using $S_{T+1}-S_T=\rho^{2T}$ gives
$$R_{T+1}-R_T=\rho^{2T}(\sigma^2-h_T).$$
The threshold for $\sigma^2$ decreases strictly to zero. The first nonnegative difference therefore gives the earliest minimum. At equality $T$ and $T+1$ tie. With $\sigma=0$ every difference is negative, so there is no finite minimum. Meanwhile the smallest singular value of $\mathcal O_T$ is $\sqrt T$, which keeps growing. $\square$

<a id="figure-fig07_loops_horizon"></a>

**[Figure 18.1 · Does the eighth observation help?](#figure-fig07_loops_horizon)**

![Does the eighth observation help?](figures/fig07_loops_horizon.png)

The green part falls at every step. Stop as soon as the added drift would cost as much as the next observation saves. This rule holds for the stated drift model.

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

> **Badges:** `[NUMERICALLY CHECKED]`

At zero drift, 20 is the last grid point. Risk keeps decreasing beyond it. With $\sigma=0.01$ the eighth pass improves the estimate, yet the increase in drift costs more than the gain. The theorem prices that compulsory cost in this model.

In a real looped network the same activations carry both the estimate and its errors. A later pass can correct an earlier mistake or build on it, so the two costs need not be independent or add. Before using a rule like this one, measure the loss after each pass on held-out inputs. The best depth is then whatever those measurements show.

<a id="section-a-test-on-five-registers"></a>

### A test on five registers

Suppose a later pass can read a message written by an earlier one. If we erase the message, which answers get worse? We tried this with a task in which each instruction swaps two registers. The final answer depends on their order.

After the position shortcut in Chapter 13, we revised the task. Five registers hold five different digits. Each instruction swaps two registers. At the end the model names the digit in one of them. We compared two versions of layers `[15:17]` of `Qwen/Qwen3-4B` with almost the same number of parameters. `G3` had a recurrent path. `B3` was the control.

**First work out what guessing scores.** The answer is chosen from nine digits. The questions never ask about a register that ended with its starting value. How well can you do without following a single swap in order?

| What the guesser has noticed | Expected score |
|---|---:|
| The answer is one of nine digits | 11.1% |
| It is one of the five digits in the question | 20% |
| It is not the register’s starting value | 25% |
| It started in a register linked to this one by swaps | 28.6%, 25.9%, 28.4% |

The last row covers the three tests in the order used below. That guesser sees which registers are swapped and [ignores the order](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/order-blind-baseline.md). Following the order is the skill we wanted to test. We worked out these four scores after the study.

> **Badges:** `[EMPIRICAL]` · `[FAILED GATE]`

Now compare the models with those scores. Each test has 256 questions.

| Register questions | `G3` | `B3` | Only `G3` right / only `B3` right | Two-sided $p$ |
|---|---:|---:|---:|---:|
| Same distribution | 21.1% (54) | 15.2% (39) | 36 / 21 | 0.063 |
| New depth (`ShiftDepth`) | 23.4% (60) | 12.1% (31) | 43 / 14 | 0.00015 |
| New format (`ShiftFmt`) | 21.1% (54) | 9.8% (25) | 39 / 10 | 0.000038 |

The study reported one-sided values of 0.0314, $7.69\times10^{-5}$ and $1.92\times10^{-5}$. The table gives the [two-sided values](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) used elsewhere in this book. The first comparison then misses the 5% level.

**The control behaved like a guess among all nine digits.** An even guess among nine costs $\ln9\approx2.197$ nats. The mean loss of `B3` was 2.185, 2.206 and 2.198. Its scores on the last two tests also fit 11.1%. It seems never to have learned to stay with the five digits on the page.

**`G3` learned more than that, but we see no sign that it followed the swaps.** It stays below the order-blind guesser on all three tests. So does every other model in the [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/chapter18-extract.json). Its mean loss was 1.710, 1.658 and 1.676. An even guess among the five digits would cost $\ln5\approx1.609$. The small $p$ values show that `G3` beat a weak control. They are no evidence that it follows swaps.

The study also failed two of its own checks on the first test. Four passes should have beaten two. They scored 21.1% against 22.7%. The side channel should have helped. Turning it off at test time gave 23.4%. We could transmit a signal through this path, but found no evidence it improved the answers.

**What would a better test look like?** Registers 0, 1 and 2 hold A, B and C. Swap 0 with 1, then 1 with 2. Register 0 ends with B. Now do the same two swaps in the other order. Register 0 ends with C. A model that ignores order gives both questions the same answer, so it must miss one. Ask the questions in such pairs and count a pair only when both answers are right. Save every answer too. The original run kept only totals.

[Study 12](RESEARCH_COMPANION.md#study-12) follows the signal in a calculation with a late plus or minus sign. We tried another way to test a loop. This time we gave the simplest comparison method every piece of information our intervention used.

<a id="section-eight-ways-to-ask-the-same-question"></a>

### Eight ways to ask the same question

Which is larger, 16 or 25? Put 16 beside A and 25 beside B. Now exchange the numbers. Ask for the smaller one. Change which letter appears first on the page. Those three changes give eight views of one pair.

We ran Ouro-1.4B for four passes. A small change to a weight matrix could write into the state on selected passes. The most elaborate method tried two plans. One wrote only on the last pass. The other could also write on the first and third. A switch used all eight versions of a question to choose between plans. It used the early writes on 43 of the 64 number pairs.

> **Badges:** `[EMPIRICAL]`

The switch got **453 of 512** choices right. Before deciding what those writes bought us, give the unedited model the same eight views.

| Method | Correct A/B choices in 512 views |
|---|---:|
| Unedited | 297 |
| Last write only | 434 |
| Early writes fitted against the unedited model | 444 |
| Switch after fitting against the last-only plan | 453 |
| Average the eight aligned unedited margins | **512** |

Write down the score of A minus the score of B. Reverse its sign whenever we exchange the numbers or swap *larger* for *smaller*. Changing which letter appears first needs no correction. Now all eight scores point the same way. Average them, then undo each sign change to answer each view.

For example, suppose the first view gives a margin of $-0.2$ and the view with the numbers exchanged gives $+0.6$. Their raw average would favor A. Once aligned, their average is $(-0.2-0.6)/2=-0.4$. It favors B in the first view and A in the second.

**The average got all 64 pairs right.** The 512 views are related. They give 64 tests of the sign of the average. The method needs the related views and the rule for aligning them. It offers no such guarantee for one prompt in isolation.

[Inspect the 64 comparisons](../docs/labs/loop-returns.html#switchTest). [Study 13](RESEARCH_COMPANION.md#study-13) follows all 72 writes through one question. [Study 14](RESEARCH_COMPANION.md#study-14) proves what averaging guarantees for log loss and shows why accuracy can still fall.

<a id="section-a-state-can-remember-more-than-its-answer"></a>

### A state can remember more than its answer

On one nearly tied question we changed an early state and then restored both displayed answer probabilities on the next two passes. On the fourth pass the winner changed. Matching the display had left something else available to the computation.

[Chapter 19](#chapter-19) asks what the next query can still find in a transformer’s memory. We will start with the same two numbers the river gauge saw at noon and at dusk.

<a id="section-sources-and-contributions-for-chapter-18"></a>

#### Sources and contributions for Chapter 18

We combine the variance of an initial estimate with a separate cost for accumulated drift. The tradeoff is assumed, and the theorem locates its minimum. The register and number tests show why measuring a path and measuring its value require different comparisons. We also recount the register test and show that its control fell below guessing.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [18.2](#theorem-18-2) | [Least squares](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=20) and [variance propagation](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4) | In a toy model with independent drift, the first depth at which another reading costs at least as much as it saves |

[The research companion](RESEARCH_COMPANION.md#study-11) contains the alternating tables, the two-reader calculations and the full loop experiments. The numbering here and in the companion follows the original seven results.

[Source notes for Studies 11–14](RESEARCH_COMPANION.md#section-sources-and-contributions-for-chapter-18) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18)

---

<a id="practice-v"></a>

<a id="section-part-v-practice-problems-worked-solutions"></a>

## Part V Practice Problems & Worked Solutions
<a id="section-rounding-allocation-decisions-and-repeated-use-of-the-same-w"></a>

### *Rounding, allocation decisions and repeated use of the same weights*

In each problem state what stays fixed. Is it a coordinate system, the number of stored bits, the table of indices or the number of passes? The choice affects which comparison answers the question.

These problems draw on [Chapter 15](#section-sources-and-contributions-for-chapter-15), [Chapter 16](#section-sources-and-contributions-for-chapter-16), [Chapter 17](#section-sources-and-contributions-for-chapter-17) and [Chapter 18](#section-sources-and-contributions-for-chapter-18). The examples and solutions are Gnomon teaching materials.

<a id="problem-5-1"></a>

<a id="section-problem-5-1-computation-which-layer-needs-more-bits"></a>

#### Problem 5.1 (★ Computation) · Which layer needs more bits?

**(a)** A layer takes two centered inputs with covariance
$$H_A=\begin{pmatrix}1&0.98\\0.98&1\end{pmatrix}.$$
We round the first weight, leaving $\delta_1=w_1-q_1$. Find the mean squared output error if we leave the second weight alone. Then find the increment $\Delta_2$ to the second weight that minimizes the error. By what factor does this reduce the error when $\delta_1\ne0$?

**(b)** A second layer of the same size has $H_B=I_2$. Compare the traces, the two Schur pivots and their geometric means. What can a rule based on the trace alone tell us about the relative cost of compensated rounding?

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

<a id="section-problem-5-2-proof-when-can-a-local-improvement-be-trusted"></a>

#### Problem 5.2 (★★ Proof) · When can a local improvement be trusted?

**(a)** Let $Q$ round to the nearest point in $\mathcal C=\{-1,0,1\}$. At $w=0.35$ compare $Q(w)$ with $Q(3w)/3$. How would you change the codebook so the two calculations agree for every weight, assuming corresponding tie rules?

**(b)** Two groups have response bounds $L_1=1$ and $L_2=3$. Choose positive weights summing to one. Use Cauchy–Schwarz to minimize $L_1^2/\omega_1+L_2^2/\omega_2$ and prove uniqueness. Compare the minimum with the value for equal shares.

**(c)** Let an allocation $\widehat a$ minimize $\widehat L$ over a finite nonempty set of files under a common byte budget. Suppose $|L(a)-\widehat L(a)|\le\epsilon$ for every feasible file. Prove $L(\widehat a)\le\min_a L(a)+2\epsilon$. Can equality occur?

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

<a id="section-problem-5-3-diagnosis-a-tied-decision-and-a-table-swap"></a>

#### Problem 5.3 (★★★ Diagnosis) · A tied decision and a table swap

**(a)** A teacher assigns probabilities $p=(0.55,0.43,0.02)$ to three answers. Find the nearest distribution in forward KL at which answer 2 ties or beats answer 1. Compute the original log-probability margin and the smallest possible $\ell_\infty$ logit change that closes the margin.

**(b)** A two-pass model reads the same index $q_i$ from two tables, $c^A=\mu+v$ and $c^B=\mu-v$. Give a concrete example in which both passes contribute equally and the second table cannot reduce the best loss. Explain why.

**(c)** In a different linearized fit, keep $\mu$ fixed and write $L(t)=\|r_0+tDv\|^2$. You measure $L(1)=1.40$, $L(-1)=1.00$ and $L(0)=1.15$. Which table order is better? Is that order at unit magnitude the best possible choice if we can scale $v$ freely?

<details>
<summary><strong>Worked solution to Problem 5.3</strong></summary>

**(a)** Average the two leading probabilities and leave the third alone. Theorem 17.2 gives $q^\star=(0.49,0.49,0.02)$ and
$$D_{\rm KL}(p\Vert q^\star)=0.55\ln(0.55/0.49)+0.43\ln(0.43/0.49)\approx0.0073654\text{ nats}.$$
This is a tie. Transferring an arbitrarily small additional mass from answer 1 to answer 2 gives a strict reversal.

The log-probability margin is $m=\ln(0.55/0.43)\approx0.24613$. Since the difference of two logit changes is at most $2\|\delta\|_\infty$ in magnitude, we need $\|\delta\|_\infty\ge m/2$. Taking $\delta=(-m/2,m/2,0)$ attains the bound, about 0.12307.

**(b)** Let the model return the average of the two table values for each weight. Each output is $(\mu_{q_i}+v_{q_i}+\mu_{q_i}-v_{q_i})/2=\mu_{q_i}$. The offsets cancel, so every choice of $v$ gives the same loss as the tied table $v=0$. No gain is possible. [Theorem 18.1](RESEARCH_COMPANION.md#theorem-18-1) in the companion computes the gain for any fixed list of indices.

**(c)** Subtract the two orders. Their difference $0.40=4\langle r_0,Dv\rangle$ is positive, so swapping the tables reduces the loss from 1.40 to 1.00. Averaging the two losses removes the cross term. This gives $\|Dv\|^2=(1.40+1.00)/2-1.15=0.05$. Thus
$$L(t)=1.15+0.20t+0.05t^2=0.95+0.05(t+2)^2.$$
The best setting is $t=-2$. It predicts a loss of 0.95 if that scaling is permitted and the linearized calculation remains applicable.

</details>


<a id="problem-5-4"></a>

<a id="section-problem-5-4-design-which-errors-cancel-and-when-should-the-l"></a>

#### Problem 5.4 (★★★★ Design) · Which errors cancel, and when should the loop stop?

**(a)** Compute the coherence ratio $\mathcal R_4$ for each sequence of scalar contributions $(1,1,1,1)$, $(1,-1,1,-1)$ and $(1,1,-1,1)$. Does a ratio of one require independent errors?

**(b)** Three targets $w=(0,1,5)$ must use the one-bit indices $q=(0,0,1)$. The odd-pass shares are $a=(0.75,0.25,0.50)$, giving effective weights $\widehat w_i=a_i c^A_{q_i}+(1-a_i)c^B_{q_i}$. Minimize the sum of squared errors first for a tied table $c^A=c^B$, then for separate tables. Which storage costs are equal?

**(c)** In Theorem 18.2 take $\rho=2$ and $\sigma=0.05$. Evaluate the risk for $T=1,\ldots,5$. Use the threshold inequality to prove which depth is best over *all* positive integers.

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

# Part VI · What a Smaller Transformer Cache Can Lose

The river gauge kept the mean of two readings. That was enough until someone asked which reading was higher. A transformer faces a similar choice when it frees up memory before the next question arrives.

In our QuALITY test, full attention answered **121 of 179** questions correctly. The best compressed result in the table was **106 of 179**. That is a net loss of 15 correct answers. The next three chapters ask which queries expose a loss, when a smaller memory gives exactly the same answer and what has to be measured before we accept the trade.

---

<a id="chapter-19"></a>

<a id="section-chapter-19-attention-is-a-reverse-measurement-system"></a>

## Chapter 19 · Attention Is a Reverse Measurement System
<a id="section-exact-merges-local-approximations-and-the-cost-of-deleting-a"></a>

### *Exact merges, local approximations and the cost of deleting a slot*

[Sources and contributions](#section-sources-and-contributions-for-chapter-19)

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

<a id="section-exact-merges"></a>

#### Exact merges

Suppose all queries lie in a linear subspace $S$. Only the orthogonal projection $P_S k_i$ affects the score. For example, a query $(t,0)$ gives the same score to $(1,2)$ and $(1,-3)$. If two keys have equal projections, the ratio of their weights is fixed. We can replace both by their total mass and their mass-weighted mean value.

<a id="figure-fig08_kv_axes"></a>

**[Figure 19.1 · When can two cache slots answer as one?](#figure-fig08_kv_axes)**

![When can two cache slots answer as one?](figures/fig08_kv_axes.png)

With equal projected keys, a mass of 2 at value 10 and a mass of 3 at value 20 can be replaced by mass 5 at value 16. Every query in the subspace gets the same answer, even with other slots present.

Why keep the mass? In Figure 19.1, a slot of value 16 gives the correct answer by itself at any positive mass. Add a third slot of value 0 and mass 5 with the same projected key. What answer does the original cache give? What if we gave the merged slot mass 1?

<details>
<summary><strong>Check both denominators</strong></summary>

The common exponential cancels. The original answer is $(2\cdot10+3\cdot20)/(2+3+5)=8$. A slot of mass 5 at value 16 preserves it. Using mass 1 gives $16/(1+5)=8/3$. Agreement on a group in isolation can fail as soon as another group competes for attention.

</details>

In Chapter 7, turning the axis made two triangles agree in projection. Here we can turn it to tell two keys apart. Keep the original keys $(1,2)$ and $(1,-3)$. A tiny upward tilt raises the first score and lowers the second. Which value should get more weight than before?

<a id="figure-key_projection"></a>

**[Figure 19.2 · When do the two keys part company?](#figure-key_projection)**

![Take keys (1, 2) and (1, −3), masses 2 and 3, and values 10 and 20. For horizontal queries both projected keys equal 1. With a positive tilt and t = 1, the weight shifts toward the first value.](figures/key_projection.png)

The score difference is 5t sin θ. A horizontal line gives zero at every t. Tilt the line and reversing the query reverses the score difference.

Take $q=t(\cos\theta,\sin\theta)$. Subtracting the scores cancels their common term $t\cos\theta$. The ratio of the first weight to the second is $(2/3)e^{5t\sin\theta}$. At $t=1$ and $\theta=30^\circ$ this is about $8.12$. The answer moves from 16 toward 10 even though the stored values are unchanged.

For whole caches, even the denominators can differ. Shifting every key by the same vector multiplies both numerator and denominator by a common exponential. The following test covers that case too.

[Usami and colleagues](https://arxiv.org/pdf/2611.02943#page=1) study how many entries are needed to fuse separately normalized heads. We can use the same exponential algebra to test two given caches for equality on a prescribed set of queries.

> **Badges:** `[PROVED]`

<a id="theorem-19-1"></a>

> **Theorem 19.1 (Equality of attention responses).** Let two finite, nonempty caches have positive masses. Their responses agree on a nonempty relatively open subset of $S$ if and only if, for every distinct projected sum $b$,
> $$\sum_{i,j:\,P_S(k_i+\widehat k_j)=b}a_i\widehat a_j(v_i-\widehat v_j)=0.$$
> In that case they agree throughout $S$.
>
> [Lean · Partly verified](#section-cache-limits)

**Proof.** Cross-multiply the two positive denominators. The difference is
$$N\widehat D-\widehat N D=\sum_{i,j}a_i\widehat a_j e^{q^\top(k_i+\widehat k_j)}(v_i-\widehat v_j).$$
Grouping equal exponents gives the displayed coefficients. If they vanish, the responses agree. For necessity, take a line $q=q_*+tu$ through an interior point of the query set in $S$. Choose $u\in S$ so the numbers $u^\top b$ are distinct. Each pair rules out just one hyperplane of directions. For $m$ distinct sums, take derivatives of orders $0,\ldots,m-1$ at $t=0$. The resulting Vandermonde matrix is invertible, so every coefficient times $e^{q_*^\top b}$ is zero. Each exponential is positive. With just one sum we can read off the coefficient directly. $\square$

If keys and masses stay fixed, the denominators already agree. Applying the same argument to the numerators identifies $\sum_{i:P_Sk_i=u}a_i v_i$ for each projected key $u$. Distinct projected keys then identify individual values. A good fit on a finite sample of queries alone gives no such conclusion.

For queries in an affine set $q_*+S$, absorb $e^{q_*^\top k_i}$ into each mass first. For causal attention use the visible slots for each mask. Problem 6.3 asks how rotations, shared heads and query normalization change the test.

<a id="section-a-small-change-of-query"></a>

#### A small change of query

Choose a group $g$ of slots and an anchor query $q_0$. Write $Z_g$ for its denominator, $A_g=\log Z_g$ and $F_g$ for its answer, using weights normalized **within the group**. At $q_0$ let $\mu_k,\mu_v$ be the weighted means. For $q=q_0+\delta$, the change in score of slot $i$ is $x_i=\delta^\top k_i$. Only differences among these changes matter for the weights within $g$. Their **logit span** is
$$R_g(\delta)=\max_{i\in g}x_i-\min_{i\in g}x_i.$$
Changes of $(100,100,100)$ leave the within-group weights alone but increase the group's log mass by 100. Changes of $(-1,0,1)$ have span 2. Along $q_0+t\delta$, differentiating a normalized weight gives $p_i'=p_i(x_i-\sum_j p_j x_j)$. Hence at the anchor,
$$\nabla A_g=\mu_k,\qquad \nabla^2 A_g=H=\operatorname{Cov}(k,k),$$
$$DF_g=C_g=\operatorname{Cov}(v,k)=\sum_i p_i(v_i-\mu_v)(k_i-\mu_k)^\top.$$

> **Badges:** `[PROVED]`

In the two-slot example at zero, $\mu_k=0$, $\mu_v=4$ and $C_g=2$. The linear prediction at $q=0.1$ is $4.2$. The exact answer is about $4.19934$. If $D_g=\max_{i,j\in g}\|v_i-v_j\|_2$, the following bound gives an error at most $4(0.2)^2/8=0.02$.

$$\|F_g(q_0+\delta)-\mu_v-C_g\delta\|_2\le D_g R_g(\delta)^2/8.$$

<details>
<summary><strong>Where the factor 1/8 comes from</strong></summary>

Along the line let $\bar x=\sum_i p_i x_i$ and $F=\sum_i p_i v_i$. Differentiate once more to get
$$F''(t)=\sum_i p_i(v_i-F)(x_i-\bar x)^2.$$
Every $v_i$ is within $D_g$ of the convex combination $F$. The variance of $x$ is at most $R_g^2/4$ because the mean minimizes expected squared distance and the midpoint of the range is at distance at most $R_g/2$ from every $x_i$. Integrating $F''(t)$ against $1-t$ from 0 to 1 gives the extra factor $1/2$.

</details>

<a id="section-preserving-the-slope"></a>

#### Preserving the slope

> **Badges:** `[PROVED]`

Suppose we want the same group mass $Z_g(q_0)$, means $\mu_k,\mu_v$ and full derivative $C_g$. With unrestricted virtual keys, values and positive masses, the smallest possible count is
$$b=1+\operatorname{rank}(C_g).$$
For the example $C_g=2$ is a one-by-one matrix of rank 1. The two slots are necessary even to match the slope at zero. With 120 slots in three key dimensions, the same test calls for at most four.

<details>
<summary><strong>Construct the slots from a simplex</strong></summary>

For $b$ slots the centered keys satisfy $\sum_j p_j(k_j-\mu_k)=0$ with every $p_j>0$. This linear dependence limits their span to at most $b-1$ dimensions. The cross-covariance can have no larger rank.

Conversely, write $C_g=AB^\top$ with $r=\operatorname{rank}(C_g)$ columns in each factor, for example by splitting the singular values evenly between the two factors. Choose $b=r+1$ points $s_j$ in $\mathbb R^r$ with mean zero and $b^{-1}\sum_j s_js_j^\top=I_r$. Take the rows of a matrix whose columns form an orthonormal basis of $\mathbf1^\perp$ in $\mathbb R^b$ and multiply them by $\sqrt b$. These points form a regular simplex. For $r=1$ they are $-1$ and $1$.

Set $\widehat k_j=\mu_k+Bs_j$, $\widehat v_j=\mu_v+As_j$ and
$$\widehat a_j=\frac{Z_g(q_0)}{b}\exp(-q_0^\top\widehat k_j).$$
Every slot has equal weight at the anchor. Averaging recovers the two means and the cross-covariance $AB^\top=C_g$. For $r=0$ use a single slot at the two means.

</details>

When both groups agree to first order, subtract their linear predictions and apply the preceding error bound twice. The resulting bound is $(D_gR_g^2+\widehat D_g\widehat R_g^2)/8$. Check the **new** span and diameter too. Rescaling a factorization can make one of them large.

<a id="section-a-second-cache-joins-the-first"></a>

#### A second cache joins the first

In the opening example replace the keys by $\pm 2$ and the corresponding values by $3,5$. The new response $4+\tanh(2q)$ has the same value and slope at zero as the original $4+2\tanh q$. At $q=\tfrac12\log 3$ it gives $4.8$ instead of $5$. The mass has also changed from $2\cosh q$ to $2\cosh(2q)$. That affects how much attention the other groups receive.

> **Badges:** `[PROVED]`

To preserve the curvature of the log mass as well, match the key covariance $H$. The minimum count for all these targets is $1+\operatorname{rank}(H)$, which can exceed the count for $C_g$ alone. When the anchor mass, key mean and $H$ agree, the log masses satisfy the cubic bound
$$|A_g(q)-\widehat A_g(q)|\le \frac{R_g(\delta)^3+\widehat R_g(\delta)^3}{36\sqrt3}.$$

<details>
<summary><strong>Match the key covariance or fit one direction</strong></summary>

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

**[Figure 19.3 · Which pair keeps the answer when another slot joins?](#figure-cache_corners)**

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

<a id="section-deleting-a-row"></a>

#### Deleting a row

A large span can mean a single winning key. It can also mean a tie. In the **tropical limit**, scaling scores $(2,1,0)$ by a large positive number sends the first probability to 1. Scaling $(2,2,0)$ leaves the top two tied. Both spans grow at the same rate.

> **Badges:** `[PROVED]`

For a proposed nonempty retained set $S$, measure the missing mass $\tau=\sum_{i\notin S}p_i(q)$. If anything is deleted, the original response is $(1-\tau)F_S+\tau F_{S^c}$, where each term uses the conditional weights on its own set. With $D_V$ the diameter of all the values, the deletion error is
$$\|F-F_S\|_2=\tau\|F_{S^c}-F_S\|_2\le D_V\tau.$$
The Lean declaration `support_deletion_bound` checks the norm step given the mixture and the diameter bound. At our three-to-one query, dropping the first slot loses mass $1/4$ and changes $5$ to $6$. The bound $4/4=1$ is attained.

For a change of logits $e_i$ on a fixed set of slots, let $R_e=\max_i e_i-\min_i e_i$. Cohen and Fausti's sharp total variation bound gives
$$\operatorname{TV}(p,\widehat p)=\tfrac12\sum_i|p_i-\widehat p_i|\le\tanh(R_e/4).$$
Multiply by $D_V$ to bound the change of answer at fixed values. The lost and gained probabilities each sum to TV, so the difference is TV times a difference of two value averages.

<details>
<summary><strong>Why the span is divided by four</strong></summary>

Set $w_i=\exp(e_i)$, $m=\sum_i p_i w_i$, and let $a^2,b^2$ be the smallest and largest multipliers with $a,b>0$. If $a=b$, nothing changes. Otherwise $\widehat p_i=p_i w_i/m$. The graph of $|w-m|$ lies below the chord through the two endpoints. Taking its weighted average and dividing by $2m$ gives
$$\operatorname{TV}\le\frac{(b^2-m)(m-a^2)}{m(b^2-a^2)}\le\frac{b-a}{b+a}=\tanh(R_e/4).$$
The second inequality follows by expanding $(m-ab)^2\ge0$, the step checked by `tv_chord_bound`. Putting all mass at the two endpoints with mean $ab$ attains equality.

</details>

<a id="section-a-limit-of-the-span-test"></a>

#### A limit of the span test

Gnomon's `LLM-GAUGE-12` study used the median span across prefix blocks and reference queries. Above 8, it kept selected tokens. At or below 8, it also used virtual slots to summarize the remainder. The cutoff was an experimental choice. For a single change of logits with span 8, TV can be as high as 0.964. A median over queries and blocks gives no error guarantee for a particular query.

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]`

The study reports that all six preregistered checks passed on 18 validation articles. The span-based selection procedure was 6.81 times as fast as two-fold chronological validation on GPT-2 and 10.99 times as fast on Pythia-160M. These timings cover compaction. They do not give generation speed.

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

A separate all-layer test compressed the middle 640 slots of a GPT-2 prefix to 40. Perplexity was 23.205 with the full cache, 29.739 when retaining the slots with the highest root mean square attention (`TopK-RMS`), and 27.706 for the method combining selection, virtual slots and the next chapter's calibration (`RG-PA-NBAC`). The reported 31.1% reduction compares **excess** perplexity, from 6.534 to 4.501. The same rule gave worse perplexity than TopK-RMS on Qwen3-4B at all three tested ratios. The study plan had predicted a win at 16×, so that prediction failed. One difference between the models is that several Qwen readers share the same memory.

<a id="section-sources-and-contributions-for-chapter-19"></a>

#### Sources and contributions for Chapter 19

**What we contribute.** The chapter characterizes equality by projected sums of key pairs and separates two matching targets. The Gnomon analysis gives the minimum slot count for the complete first-order response via cross-covariance rank, then fits curvature within a rank-one factorization.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [19.1](#theorem-19-1) | [Exact fusion](https://arxiv.org/pdf/2611.02943#page=1) and [dynamic identifiability](https://arxiv.org/pdf/2611.38381v2#page=3) | Compare two fixed caches on a query subspace by collecting projected sums of keys |
| Response and slope | [MomentKV](https://arxiv.org/pdf/2606.01563#page=1) and [sigma points](https://doi.org/10.1109/ACC.2002.1023128) | Count the slots from the value–key cross-covariance |
| A group inside a cache | [MoMA, Proposition 3](https://arxiv.org/pdf/2612.24377v1#page=8) and [He and Yu, Theorem 1](https://arxiv.org/pdf/2611.38381v2#page=3) | Keep the denominator and distinguish the two rank tests |
| Query range | [Cohen and Fausti, Theorem 5.1](https://arxiv.org/pdf/2309.02413#page=24) | Translate log-mass range into an attention error |

[Derivations and checks for Chapter 19](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/19.md)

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

<a id="section-chapter-20-what-a-transformer-actually-needs-to-remember"></a>

## Chapter 20 · What a Transformer Actually Needs to Remember
<a id="section-calibration-shared-keys-shorter-values-and-recurrent-state"></a>

### *Calibration, shared keys, shorter values and recurrent state*

[Sources and contributions](#section-sources-and-contributions-for-chapter-20)

<a id="section-which-query-exposes-a-bad-fit"></a>

#### Which query exposes a bad fit?

Take the noon and dusk readings from the [river gauge](#figure-river_table). Give noon the key $-1$ and dusk the key $+1$. Memory A holds Monday’s readings $(2,6)$. Memory B holds Tuesday’s $(6,2)$. A third memory holds just the number $4$. Suppose we test them only on $q=0$.

All three answers agree. Before looking at the other rows, predict which memory will give the largest answer when the **first** slot gets three quarters of the weight.

<a id="figure-cache_swap"></a>

**[Figure 20.1 · Which query notices the swap?](#figure-cache_swap)**

![Take keys −1 and +1 with equal masses. At queries −(log 3)/2, 0 and (log 3)/2, values (2, 6) return 3, 4, 5. Swapping the values gives 5, 4, 3. One slot with value 4 always returns 4.](figures/cache_swap.png)

A calibration set containing only the middle query cannot distinguish these memories. One more query with unequal key weights can.

At three to one in favor of the first slot, B answers $5$ and A answers $3$. Reverse the query and we get the weighted mean from Chapter 1. The weight ratio is $e^{2q}$ in favor of dusk, so $q=(\log 3)/2$ gives dusk three quarters of the weight. Now give the favored slot 90% of the weight. The gap grows to $3.2$. Testing the middle row a thousand times would leave this difference undetected.

In **attention matching** we choose a smaller set of slots, then adjust them to reproduce the answers of the original cache on some calibration queries. Rows like that middle one tell us what the fit can learn. Can the original slot values tell us what the calibration rows leave out?

<a id="section-the-part-of-a-value-that-survives-the-fit"></a>

#### The part of a value that survives the fit

Let $X$ contain one row of attention weights per calibration query. With the weights fixed, fitting new values $\Theta$ to a matrix of target answers $Y$ is a linear least-squares problem. In our example $X=(1/2,1/2)$ and $Y=(4)$. Every pair with sum 8 fits exactly. The shortest pair is $(4,4)$, which loses the order.

> **Badges:** `[PROVED]`

To make small changes to an existing memory, measure the distance to its original values $\Theta_{\rm prior}$. With $\lambda>0$, minimize
$$\|X\Theta-Y\|_F^2+\lambda\|\Theta-\Theta_{\rm prior}\|_F^2.$$
The centered ridge solution in dual form is
$$\widehat\Theta=\Theta_{\rm prior}+X^\top(XX^\top+\lambda I)^{-1}(Y-X\Theta_{\rm prior}).$$
Every correction is in the row space of $X$. Its projection onto the **calibration nullspace** is zero, giving the identity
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

<a id="section-fitting-the-missing-contribution"></a>

#### Fitting the missing contribution

The fit has two jobs. The retained group must compete with the rest of the cache for the right share of attention. It must also return the right conditional average. Following Zweiger and colleagues, fit the mass first and the values second.

1. **Mass.** Normalize over the original group. Keep just the columns for the selected slots in a matrix $M$. A row summing to $0.6$ means that 40% of the group's mass went to deleted slots. Fit multipliers $B$ so $MB\approx\mathbf1$. Each entry of $MB$ is the proposed group mass divided by the original group mass for that query.
2. **Values.** For each $B_j>0$ add $\beta_j=\log B_j$ to the retained score. Omit any slot with multiplier zero. Normalize within the smaller group to obtain $X$. Fit $X\Theta\approx Y$ to the original group responses.

[The original attention matching recipe](https://arxiv.org/pdf/2602.16284#page=3) uses nonnegative least squares for the multipliers and least squares for the values. Our prior-anchored version (`PA-AM`) applies centered ridge to both fits. The priors are $\mathbf1$ and the selected values $V_{\rm sel}$. The projection identity holds for each **unconstrained** fit with its own fixed matrix. The implementation clips the mass multipliers to $[0.1,20]$ before taking logarithms. Clipping can change the projection, and the second fit uses weights computed after clipping.

<a id="section-a-bias-for-each-query-head"></a>

#### A bias for each query head

In grouped-query attention (GQA), several query heads read the same keys and values. Suppose one reader gave a retained slot half of a group's original mass and another gave it a quarter. If this is the only slot we keep in that group, the two readers need multipliers 2 and 4 to restore group mass. Sharing a single multiplier forces a compromise.

There is a useful check from [Chapter 2](#section-can-one-bias-per-key-work-for-every-query). On a full table of queries and visible keys, one bias per key can reproduce all the requested attention weights exactly when each desired score change splits into a row constant and a key bias. Two readers who need different changes in the score gap between the same two keys fail this test. Separate biases can resolve that conflict across readers. They still have to serve every query within a reader.

On Qwen3-4B, 32 query heads share 8 KV heads, four readers per bank. Storing a bias for each reader costs four 16-bit numbers per slot. Against 128 key and 128 value coordinates at the same precision, that adds $4/256=1.5625\%$. The fraction rises when the keys and values use fewer bits.

Gnomon's coupled empirical Bayes fit estimates a shared center $B_0$ together with a vector $B_g$ for each reader. A reader with little evidence stays close to the group. For the combined experiment, the selected values stayed fixed. The experiment also changed the way the slots were selected.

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

<a id="section-what-we-lost-on-the-test-questions"></a>

#### What we lost on the test questions

> **Badges:** `[EMPIRICAL]` · `[FAILED GATE]`

**WikiText-103.** Start with a run that went wrong. `PG2` is our attempt to reproduce published attention matching, using settings meant for Qwen3-4B. On Pythia-160M we reduced 640 middle slots to 160 and scored 32 documents. Lower perplexity is better.

| Method at 4× on Pythia-160M | Perplexity |
|---|---:|
| Full cache | 24.18 |
| TopK-RMS | 27.78 |
| PA-AM | 27.91 |
| Keep the most recent slots, fit nothing | 29.00 |
| Zero-centered ridge | 29.01 |
| `PG2`, our reproduction | 228.9 million |

Keeping recent slots needs no fitting, and it beat `PG2` by a factor of about eight million. A published method should not do that badly. We read this row as **a failed reproduction**. It says little about attention matching, and beating it earns no credit.

The row above it is a clue. Zero-centered ridge runs the same code with a small penalty on the size of the fitted values. That one change removes the blowup, so the trouble starts in the unpenalized value fit. With 124 reference queries, a 160-column value fit has at least 36 unconstrained directions. This explains why many fits can agree on calibration. It cannot by itself explain the size of that perplexity. We have not checked our code against the authors’ own results.

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

So compare PA-AM with the methods that worked. Across GPT-2, Pythia-160M and Qwen3-4B at three compression ratios, it had lower aggregate perplexity than zero-centered ridge in all nine comparisons. It beat `PG2` in all nine as well. On GPT-2 at 16×, where `PG2` gave a reasonable 29.00, PA-AM reached 28.03 but won on just 15 of 32 documents. On Qwen3-4B at 16× it won on 16 of 24. The study plan had asked for at least 75% in every comparison with `PG2`, so two of the nine fell short.

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

TopK-RMS is the harder test. It keeps the slots with the highest root mean square attention and leaves them unchanged. On the two small models the ranking depends on the ratio. On Qwen3-4B it beat PA-AM at all three ratios. The study plan had predicted the opposite at 8× and 16×, so that prediction failed. The table adds the later experiment with coupled biases, deletion scores and frozen values (`exp_b2_del_vfreeze`). The ratio applies to the middle of the prefix. The three methods are scored by perplexity, where lower is better. Full attention gave 10.9291.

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

> **Badges:** `[EMPIRICAL]`

**QuALITY.** Which queries are available when the cache is compressed? For context prefill, the fit can use queries sampled across the passage. For the recent condition, it uses queries near the end. The counts below are correct answers out of the same 179 multiple-choice questions. Full attention answered 121 correctly.

| Queries and ratio | Ridge | TopK-RMS | PA-AM | Combined |
|---|---:|---:|---:|---:|
| Passage 10× | 95 | 100 | 103 | 106 |
| Passage 20× | 88 | 95 | 93 | 101 |
| Recent 10× | 75 | 94 | 96 | 91 |
| Recent 20× | 77 | 81 | 81 | 84 |

Ridge is the zero-centered fit from the first table. Our `PG2` run got 63, 76, 75 and 57 right. We leave it out of the comparison because we do not trust it.

Our best compressed result in this table came from the combined method with passage queries at 10×. It answered **106 of 179** correctly (59.22%), against **121 of 179** with full attention (67.60%). We gave up 15 correct answers on balance, or 8.38 percentage points. With recent queries at the same ratio it trailed both TopK-RMS and PA-AM. TopK-RMS compacted 2.34 times as fast as PA-AM in the first row.

> **Badges:** `[OPEN]`

**Is the combined method better than TopK-RMS?** These counts cannot tell us. The table below gives the difference in correct answers with a 95% interval.

| Queries and ratio | Combined minus TopK-RMS | Combined minus frozen RMS |
|---|---:|---:|
| Passage 10× | +6 [−12, 24] | +6 [0, 12] |
| Passage 20× | +6 [−12, 24] | 0 [−11, 9] |
| Recent 10× | −3 [−22, 16] | −1 [−5, 2] |
| Recent 20× | +3 [−15, 21] | +1 [−4, 6] |

Every interval in the first column includes a sizable loss and a sizable gain. They are rough. The archive has only totals for TopK-RMS, so we had to treat the two scores as separate samples. A paired test would be sharper, but six answers would still be thin evidence. A net gain of six reaches the 5% level only if no question at all went the other way. One loss against seven gains already gives $p=0.070$. For PA-AM against TopK-RMS the archive does have gains and losses. They are 10/7, 9/11, 4/2 and 4/4. None comes close to the 5% level.

The second column isolates the new selection rule. Frozen RMS shares the coupled biases and frozen values and chooses slots by attention. Here we have every answer, so we resampled the 12 articles with all their questions. If the rule helped anywhere, it was in the first row. [Recompute both columns](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount).

These are historical comparisons. The combined method was a follow-up on the same panels. The 20 QuALITY records draw from only 12 distinct articles. The study plan made one prediction about QuALITY, that PA-AM would do at least as well as `PG2` in all four rows. It did. We've seen why beating `PG2` says little.

There is also a numerical control to repeat. Running the original Qwen baseline through the cache injection code without changing the cache shifted negative log likelihood by 0.002723 nats. This passed the runner's 0.01 check but missed the planned 0.001 tolerance. The follow-up reused baseline results and used a different injection path. Replay both paths at the same precision before attributing small differences to compression. Subtracting the control discrepancy from each comparison would assume the discrepancy is constant across methods.

<a id="section-shorter-values"></a>

#### Shorter values

We have changed the number of rows. Now hold attention weights fixed and ask how many coordinates we need per row. Let $h=\sum_i p_i v_i$ and let $O$ map this head's answer to its contribution $Oh$. A rank-$r_v$ replacement $O'=LR$ lets us store only $Rv_i$ because
$$O'h=L\sum_i p_i(Rv_i).$$

> **Badges:** `[PROVED]`

The best such map in mean squared error depends on how the head is used. With $\Sigma_h=\mathbb E[hh^\top]$ the uncentered second moment, the value–output calculation gives
$$\min_{\operatorname{rank}(O')\le r_v}\mathbb E\|(O-O')h\|_2^2=\sum_{j>r_v}\sigma_j(O\Sigma_h^{1/2})^2.$$
For example, if $O=\operatorname{diag}(3,1)$ and $\Sigma_h=\operatorname{diag}(1,16)$, the weighted gains are 3 and 4. Keeping only the second coordinate costs 9 in mean squared error. Keeping the first costs 16.

<details>
<summary><strong>Why the weighted singular values set the cost</strong></summary>

Expand the expectation as $\|(O-O')\Sigma_h^{1/2}\|_F^2$. The best unrestricted rank-$r_v$ approximation to $O\Sigma_h^{1/2}$ keeps its leading singular directions. Let $P$ project onto the leading left singular vectors. Then $O'=PO$ has rank at most $r_v$ and produces exactly that approximation, even if $\Sigma_h$ is singular. If several heads read the same stored values, their reductions must share an encoder or pay for separate copies.

</details>

Quantizing the keys can also change the weights. On a fixed set of slots let $e_i=q^\top\Delta k_i+\Delta\log a_i$. By inserting the intermediate answer $\sum_i\widehat p_i v_i$ and using Chapter 19's TV bound, we get
$$\|F-\widehat F\|_2\le D_V\tanh\!\left(\frac{\max_i e_i-\min_i e_i}{4}\right)+\sum_i\widehat p_i\|\Delta v_i\|_2.$$
A common score error vanishes here. A common value error shifts the entire answer. If quantization also changes which slots we keep, we must measure that change too. Compare key and value precision at the same total bytes.

<a id="section-can-a-running-sum-replace-a-cache"></a>

#### Can a running sum replace a cache?

With scalar keys, approximate $e^{q k}$ by its degree-$m$ Taylor polynomial. At each new token add $a_i k_i^j$ to $s_j$ and $a_i v_i k_i^j$ to $t_j$ for $j=0,\ldots,m$. The approximate answer is
$$\widetilde F(q)=\frac{\sum_{j=0}^m q^j t_j/j!}{\sum_{j=0}^m q^j s_j/j!}.$$
At degree zero this is the mass-weighted average. At degree one we also keep how keys and values vary together. The state size, measured in real numbers, stays fixed as the sequence grows. Precision, the range of logits and the degree matter.

Try one slot with $qk=-1$. At degree one the polynomial $1+qk$ vanishes and the answer is undefined. We need a positive denominator. The following choice of degree keeps every approximate weight positive.

<details>
<summary><strong>A sufficient degree for bounded logits</strong></summary>

Suppose $|q k_i|\le L$ for all slots and all permitted queries. Taylor's theorem bounds the absolute error by $e^L L^{m+1}/(m+1)!$. Divide by the smallest possible exponential $e^{-L}$ to get the relative bound $\eta=e^{2L}L^{m+1}/(m+1)!$.

If $\eta<1$, every approximate weight before normalization is positive. Its ratio to the original lies between $1-\eta$ and $1+\eta$. Apply the chord bound in Chapter 19 to get
$$\|F-\widetilde F\|_2\le D_V\frac{\eta}{1+\sqrt{1-\eta^2}}.$$
With $L=0.7$ and $m=6$, $\eta$ is about $0.0000663$. For scalar values the state holds 14 numbers. In $d$ key dimensions the analogous construction uses all monomials of total degree at most $m$, or $\binom{d+m}{m}$ terms per sum. That count can exceed the number of original slots.

</details>

<a id="section-what-a-recurrent-layer-kept"></a>

#### What a recurrent layer kept

A trained hybrid model poses a different question. In Qwen3.8-27B, each group of four layers has three GatedDeltaNet layers with recurrent state and one layer with full attention. At a cut in the sequence we varied which states could carry a change from the prefix to the suffix. [Study 2](RESEARCH_COMPANION.md#section-counting-the-cases-the-software-checked) describes the precision control for this measurement, called `Gate 3`.

> **Badges:** `[EMPIRICAL]`

The [experiment record](#measurements) (`KV-HYBRID-CUT-008`) reports 24 WikiText-103 blocks, a cut at 24 and a measured core in FP32. On suffix positions 64 through 127 in a single pass, the recurrent matrices received 83.9% of the measured attribution in block `M_9` and 78.3% in `M_8`. The full-attention cache received 16.1% and 21.5%, respectively.

With the full-attention cache frozen at pass 2 in `M_9`, the shares were 99.99% for the recurrent matrices, 0.00% for the KV path and 0.01% for the third component, labeled `C`. Over three passes, freezing the cache added 0.00247 nats to the loss, about 0.25% in perplexity. The [earlier account of the frozen run](https://github.com/LocalSymmetry/hidden-information-book/blob/d81928ffd05d4227e63eddef6238c370702af100/book/PART_6_KV_CACHE_REDUCTION.md#L131-L133) also reports a `Gate 3` maximum of 0.0027 and an interaction of $1.9\times10^{-5}$. The ledger gives only a summary of the run.

Those percentages describe the effect of one intervention on these blocks. A reader who has to retrieve an arbitrary list of independent values imposes a different memory requirement. How many bits would **any** recurrent state need for that job?

<a id="section-sources-and-contributions-for-chapter-20"></a>

#### Sources and contributions for Chapter 20

**What we contribute.** We fit two corrections around the retained masses and values. We then freeze the values, choose slots by deletion cost and fit a bias for each query head. The comparison shows when a simpler selection rule does just as well.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Fitting the cache | [Attention matching](https://arxiv.org/pdf/2602.16284#page=3) and [nonzero-mean prediction](https://gaussianprocess.org/gpml/chapters/RW2.pdf#page=21) | Shrink the correction toward a retained row instead of shrinking that row toward zero |
| Shared values | [KVSlimmer](https://arxiv.org/pdf/2603.00907#page=1) and [KVSculpt](https://arxiv.org/pdf/2603.27819#page=1) | Fit one bank of values while allowing head-specific biases |
| Reading comprehension | [QuALITY](https://aclanthology.org/2022.naacl-main.391/) and [evaluation pitfalls](https://aclanthology.org/2026.acl-long.1926.pdf#page=1) | Compare passage and recent queries on the same 179 questions |
| State updates | [Linear attention](https://arxiv.org/pdf/2006.16236#page=1) and [gated delta networks](https://arxiv.org/pdf/2412.06464#page=1) | Test what a recurrent layer contributes after other layers have run |

[Derivations and checks for Chapter 20](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/20.md)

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

<a id="section-chapter-21-the-limit-what-no-compression-method-can-remove"></a>

## Chapter 21 · The Limit: What No Compression Method Can Remove
<a id="section-memory-in-bytes-error-in-answers-and-lower-bounds-for-retrie"></a>

### *Memory in bytes, error in answers and lower bounds for retrieval*

[Sources and contributions](#section-sources-and-contributions-for-chapter-21)

<a id="section-accounting-for-an-85-fold-reduction"></a>

#### Accounting for an 85-fold reduction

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

<a id="section-errors-that-add"></a>

#### Errors that add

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

Apply the triangle inequality to include the four remaining changes,
$$\|F_0(q)-F_6(q)\|_2\le E_{\rm groups}+E_{\rm fit}+E_{\rm channel}+E_{\rm quant}+E_{\rm arch}.$$
Every term must bound a change at the **same input in the same output norm**. For a head, use a fixed query. For a whole model, compare the six changes at its output on the same prompt, or bound how downstream layers amplify each local change. Adding head errors to a change in perplexity would mix units. The Lean result `four_axis_error_composition` checks the four-step triangle inequality. The same argument gives six steps. The individual estimates require their own hypotheses.

For instance, deleting a slot in our two-slot example changed $5$ to $6$. If the closest value in the chosen codebook is $5.75$, the second change costs $0.25$. The sum of the bounds is $1.25$, while the actual error is $0.75$. No independence assumption is needed, and cancellation can make the bound loose.

<a id="section-counting-distinguishable-answers"></a>

#### Counting distinguishable answers

Fix a set of possible caches and a set $Q$ of future queries. Each cache specifies a function $F:Q\to\mathbb R^{d_v}$. Denote the family of functions by $\mathcal F_Q$. Measure the distance between two of them by their largest possible disagreement,
$$d_Q(F,G)=\sup_{q\in Q}\|F(q)-G(q)\|_2.$$

A **cover** supplies a list of possible reconstructions. Every function must lie within $\epsilon$ of an entry. The smallest possible list length is the **covering number**. A **packing** supplies a list of functions so far apart that no reconstruction can serve two of them. A cover gives a way to store answers. A packing rules out small memories.

A bit limit constrains how many different functions a decoder can choose. A limit on shared value rows constrains the rank even if their entries have infinite precision. [Attention memory lower bounds](https://proceedings.mlr.press/v291/haris25a.html) also depend on the allowed queries and accuracy.

> **Badges:** `[PROVED]`

<a id="theorem-21-1"></a>

> **Theorem 21.1 (Limits on cache compression).** The following limits concern different resources.
>
> **Bits for a response family.** For deterministic fixed-length codes with arbitrary reconstruction functions, the minimum number of bits for uniform error at most $\epsilon$ is
> $$\left\lceil\log_2 N_{\rm ext}(\epsilon,\mathcal F_Q)\right\rceil.$$
> Here $N_{\rm ext}$ is the smallest cover size with centers allowed outside $\mathcal F_Q$. If there is no finite cover, no finite bit count suffices.
>
> **Independent symbols.** Let $K$ unit-mass keys be $k_i=e_i$ with queries $q_i=s e_i$, $s>0$. At every key allow any of $A\ge2$ values with minimum separation $\Delta$ and diameter $D_V$. Put $\tau=(K-1)/(e^s+K-1)$. If $2\epsilon<\Delta-2D_V\tau$, a deterministic fixed-length code must retain at least $\lceil K\log_2 A\rceil$ bits for uniform error at most $\epsilon$. Count all input-dependent state.
>
> **Shared value rows.** Stack the answers at the test queries into the rows of $Y$. If $\widehat Y=\widehat A\widehat V$ uses the same $b$ value rows for every query, then
> $$\|Y-\widehat Y\|_F^2\ge\sum_{j>b}\sigma_j(Y)^2.$$
> For the keys and queries above with orthonormal value rows, put $\lambda=(e^s-1)/(e^s+K-1)$. For $1\le b\le K$ the root mean squared Euclidean error per query is at least
> $$\lambda\sqrt{\frac{K-b}{K}}.$$
>
> **Queries missing from calibration.** Suppose $XU=0$ and both $\Theta+U$ and $\Theta-U$ are admissible. Any estimator using only their common calibration data has worst-case error at least $\|x^\top U\|_2$ on a new row $x^\top$.
>
> [Lean · Partly verified](#section-cache-limits)

**Proof.** Each codeword specifies a reconstruction function, so $B$ bits permit at most $2^B$ centers. Conversely, send the index of a covering center. This counts the message alone. It allows a fixed decoder of arbitrary complexity.

For the independent symbols, query $q_i$ puts mass $1-\tau$ on key $i$. Its answer is within $D_V\tau$ of the value at that key. Any two distinct assignments differ at some key. On its query their answers differ by at least $\Delta-2D_V\tau>2\epsilon$. Thus all $A^K$ assignments need distinct messages. This argument applies to recurrent memory as well as to attention.

For the row count, $\widehat Y$ has rank at most $b$. The Eckart–Young theorem gives the singular-value tail. To evaluate it for the orthogonal needles, write $J=\mathbf1\mathbf1^\top/K$, the matrix that replaces every coordinate by the mean. The attention matrix is
$$P=\operatorname{softmax}(sI_K)=J+\lambda(I_K-J),$$
where softmax acts row by row. The mean direction has eigenvalue 1. Each of the $K-1$ directions perpendicular to it has eigenvalue $\lambda$. With $VV^\top=I_K$ we have $YY^\top=PVV^\top P^\top=PP^\top$, so $Y$ has the same singular values as $P$. The tail contains $K-b$ copies of $\lambda$. Divide its squared norm by $K$ and take the square root.

Finally the same calibration data must produce the same prediction under either choice of $\Theta\pm U$. The two true answers differ by $2x^\top U$. By the triangle inequality at least one error is at least half that distance. This last step is `calibration_nullspace_minimax`. $\square$

The rank statement concerns a single fixed bank of values. A decoder that generates new value vectors from each query need not obey this row bound.

For the [recurrent path in Chapter 18](#section-a-test-on-five-registers) we can ask how many independent changes can cross the cut. Hold the suffix fixed. Suppose *all* dependence on a continuous prefix input $x$ passes through a state $h(x)\in\mathbb R^r$ and the suffix response is $G(h(x))$. At points of differentiability the chain rule gives
$$D_x(G\circ h)=DG(h(x))\,Dh(x).$$
The product has rank at most $r$. A separate cache carrying information around that state would invalidate the factorization. Counting real coordinates alone does not specify their precision in bits.

<a id="section-the-closest-pair-of-caches"></a>

#### The closest pair of caches

Store four signs. Each query gives its own slot ten times the weight of any other slot. If two caches differ, how close can their four answers be?

Try swapping a plus and a minus. The total stays the same. Each query returns nine times its own sign plus that total, all divided by 13.

| Query | Signs before and after | Answer before | Answer after |
|---|---|---:|---:|
| 1 | $-1\to +1$ | $-11/13$ | $7/13$ |
| 2 | $+1\to -1$ | $7/13$ | $-11/13$ |
| 3 | $-1\to -1$ | $-11/13$ | $-11/13$ |
| 4 | $-1\to -1$ | $-11/13$ | $-11/13$ |

The largest change is $18/13$. The triangle inequality in the proof guaranteed only $14/13$. Could a more elaborate change bring the two caches closer?

> **Badges:** `[PROVED]`

**The swap is best.** Keep exactly the $K\ge2$ queries in the independent-symbol example. Use the same finite alphabet of Euclidean vectors in every slot. The smallest possible distance between two different assignments is
$$\lambda\Delta=\frac{e^s-1}{e^s+K-1}\,\Delta.$$
Here $\Delta$ is the distance between the two closest letters. At any error below half this gap, each assignment still needs its own message. At equality, the midpoint of the two response functions can serve the swapped pair.

<details>
<summary><strong>A change that the mean cannot cancel</strong></summary>

Let $d_i$ be the change at slot $i$ and $u=\sum_i d_i$. The change in answer $i$ is
$$\lambda d_i+\frac{u}{e^s+K-1}.$$
If $u=0$, every changed slot gives a change of at least $\lambda\Delta$. Otherwise, $\sum_i d_i^\top u=\|u\|^2>0$. Pick a slot with positive dot product. Adding the term along $u$ can only increase the length there. Swapping two closest letters makes $u=0$ and attains the bound at both changed slots.

</details>

<a id="section-the-size-of-the-score-gap"></a>

#### The size of the score gap

Take $K=32$ and keep eight shared values. Predict which will happen first as the score gap $s$ shrinks. Will the rank fall, or will the error bound drop below 0.1?

<a id="figure-needles"></a>

**[Figure 21.1 · What does a smaller value bank rule out?](#figure-needles)**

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

**[Figure 21.2 · Who pays for replacing four values by two means?](#figure-grouped_queries)**

![Use four orthonormal values. Each query puts weight 9/12 on its own value and 1/12 on each other. Averaging within the pairs produces rows (5, 5, 1, 1)/12 and (1, 1, 5, 5)/12, each repeated twice.](figures/grouped_queries.png)

Grouping one value alone makes one query exact and the other three less accurate. The root mean squared error stays at √2/3 for every partition into two nonempty groups.

With pairs, the first row changes from $(9,1,1,1)/12$ to $(5,5,1,1)/12$. The error vector has coordinates $1/3,-1/3,0,0$ in the original value basis, so its length is $\sqrt{2}/3$. Every row has that error.

With a singleton and a triple, the singleton is exact. Each query in the triple gets equal weights $11/36$ on those three values. Its error is $\sqrt{(4/9)^2+2(2/9)^2}=\sqrt{8/27}$. The mean **squared** error is still $(0+3\cdot8/27)/4=2/9$. The two pairs do better on the worst query.

<a id="section-lab-i-four-slots-for-a-smooth-group-eight-for-retrieval"></a>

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

> **Badges:** `[NUMERICALLY CHECKED]`

The output error drops by about four each time. The log-mass error drops by about eight. These are the quadratic and cubic orders we expected for this example. A bound alone would also allow faster decay. The second calculation gives RMS error 0.8648, equal to the lower bound to the displayed precision.

<a id="section-a-passage-and-a-slot-budget"></a>

#### A passage and a slot budget

One possible design keeps $K_{\rm needle}$ selected tokens and divides the remaining tokens into $G$ groups. Matching the first-order response of each group separately uses
$$K_{\rm needle}+G+\sum_{g=1}^G\operatorname{rank}(C_g)$$
slots in all. The count can rise if we also preserve key covariance. A low rank at one anchor says little about distant queries.

> **Badges:** `[OPEN]`

For which models, texts and error tolerances can we find such a partition with far fewer slots than tokens? Test the natural-context hypothesis by choosing the partition on the prefix alone. Hold out the questions. At the same packed memory, compare ordinary passages with passages containing many independent names and codes to retrieve. Record average loss, mean loss on the worst 5% of cases, retrieval accuracy and changes of answer at small decision margins. A model can predict most words well and still lose the one code the reader asks for.

<a id="section-the-price-of-preserving-order"></a>

#### The price of preserving order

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

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [21.1](#theorem-21-1) · Bits | [Covering numbers](https://www.mathnet.ru/eng/rm7289) and [attention memory barriers](https://proceedings.mlr.press/v291/haris25a.html) | Allow arbitrary decoder functions, then count independently recoverable symbols |
| [21.1](#theorem-21-1) · Rows | [Eckart and Young](https://doi.org/10.1007/BF02288367) | Read the tail from the two eigenvalues of a softmax matrix |
| [21.1](#theorem-21-1) · Calibration | [Radius of information](https://arxiv.org/pdf/math/9201269v1#page=8) | Give two indistinguishable parameter choices opposite effects on a new query |
| Whole system | [Linear attention](https://arxiv.org/pdf/2006.16236#page=1) and [streaming approximation](https://arxiv.org/pdf/2606.07205#page=1) | Charge for persistent state and compare error in a common output metric |

[Derivations and checks for Chapter 21](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/21.md)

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

<a id="section-part-vi-practice-problems-worked-solutions"></a>

## Part VI Practice Problems & Worked Solutions
<a id="section-query-changes-calibration-retrieval-and-packed-memory"></a>

### *Query changes, calibration, retrieval and packed memory*

The four problems use the methods of [Chapter 19](#section-sources-and-contributions-for-chapter-19), [Chapter 20](#section-sources-and-contributions-for-chapter-20) and [Chapter 21](#section-sources-and-contributions-for-chapter-21). The numerical examples and worked solutions are Gnomon teaching materials.

<a id="problem-6-1"></a>

<a id="section-problem-6-1-computation-a-large-span-and-a-small-one"></a>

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

<a id="section-problem-6-2-proof-a-slot-that-the-calibration-never-reads"></a>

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

<a id="section-problem-6-3-counterexamples-which-claim-does-a-retrieval-tes"></a>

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

<a id="section-problem-6-4-design-the-missing-21-mib"></a>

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

<a id="section-which-answers-survive-a-sum"></a>

### Which answers survive a sum?

Suppose a device reports $y=x_1+x_2$. Adding $h$ to the first input and subtracting $h$ from the second leaves the reading unchanged. It changes the target $u x_1+v x_2$ by $(u-v)h$. The reading determines this target for every pair of real inputs exactly when $u=v$.

In matrix form the invisible changes satisfy $Ah=0$. The condition for a linear target $Bx$ is $\ker A\subseteq\ker B$. When the readings are consistent, the pseudoinverse $A^\dagger$ gives the solution of least norm. Applying $B$ gives the same answer for every solution. [Chapter 6](#theorem-6-1) asks how far this answer can move when the reading changes.

<a id="section-how-much-does-a-small-step-change"></a>

### How much does a small step change?

For a twice continuously differentiable function, integrate its derivative over a step of length $h>0$ to get
$$f(x+h)-f(x)-hf'(x)=\int_0^h (h-t)f''(x+t)\,dt.$$
If the absolute second derivative is at most $M$ on the interval, the error of the tangent line is at most $Mh^2/2$. The factor $h^2/2$ is the area of a right triangle. Try $f(x)=x^2$ to see equality. [Chapter 11](#figure-hinge_sweep) uses a triangle again to weigh the curvature of an activation.

<a id="section-what-does-an-average-miss"></a>

### What does an average miss?

Take a fair sign $X$ with values $-1,1$. Its mean is zero and its second moment is one. The constant zero has the same mean and second moment zero. The identity $\operatorname{Var}(X)=\mathbb E[X^2]-(\mathbb E X)^2$ tells them apart.

Another way to compare two distributions is to find the event on which their probabilities differ most. For probability vectors $p,q$, collect all the indices with $p_i>q_i$. Their excess equals the shortfall on the remaining indices, so the greatest discrepancy is $\tfrac12\sum_i|p_i-q_i|$. For $(0.6,0.4)$ and $(0.5,0.5)$ this total variation distance is $0.1$.

<a id="section-what-should-count-as-one-observation"></a>

### What should count as one observation?

Two models answer the same 100 questions. The first alone is right on 12 and the second alone on 8. Their accuracy gap is four percentage points. The paired sign test concerns the 20 disagreements. Under independent fair signs, its two-sided probability of a split at least this uneven is
$$2\sum_{j=0}^{8}\binom{20}{j}2^{-20}\approx 0.503.$$
If several questions depend on the same article, the signs can be correlated. Keep the article together when resampling. The number of articles matters alongside the number of questions.

<a id="section-notation-by-context"></a>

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

<a id="section-appendix-b-a-guide-to-the-vocabulary"></a>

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
| 5 | [Syndrome](../docs/guide05.html#syndrome) | Compute every check on the received word. A single error produces the same pattern whatever message was sent. |
| 5 | [Erasure](../docs/guide05.html#erasure) | Mark the missing positions first. Each one costs one unit of distance, while an unknown error costs two. |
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
| [G · Ch. 18](RESEARCH_COMPANION.md#lab-g) | Pair two tables while keeping the 17 four-bit indices. | Both index streams take nine bytes. The paired construction reduces the example’s repeated error from 3.2 to zero. |
| [H · Ch. 18](#lab-h) | Increase the drift scale through 0, 0.001, 0.01 and 0.1. | Over the first 20 observations, the minimizing depths are 20, 12, 7 and 4. |
| [I · Ch. 21](#lab-i) | Halve the step in a 120-to-4 fit. Then try 32 orthogonal retrieval queries with eight shared value rows. | The output error falls from 0.001762 to 0.000442 in the first calculation. The second attains an RMS error of 0.8648, the row bound for those queries. |

<a id="section-appendix-d-how-to-read-a-claim"></a>

## Appendix D · How to read a claim

A label describes the theorem, table or paragraph **right below it**. If that paragraph introduces a table, the label covers the table too. Two labels together mean that both apply. For example, `EMPIRICAL` with `FAILED GATE` marks a measurement that missed its target. Text without a label explains, defines or works through an example.

| Label | Evidence to look for |
|---|---|
| `PROVED` | A derivation under explicit assumptions. |
| `NUMERICALLY CHECKED` | A calculation on specified inputs, with a tolerance when rounding matters. |
| `PREREGISTERED` | A protocol or threshold recorded before scoring. We use this label only where the written plan is public. |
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

The [proof index](#section-what-lean-checks) records Lean checks for all 45 numbered theorems and the Gaussian family rule U.5. The author is comparing the formal statements with the book. A proof about a particular code, for instance, would leave a claim about all codes open.

The public files cover steps for 15 numbered theorems and U.5. The [wider checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#recorded-checks) used separate runs on Lean 4.33.0. The combined build on Lean 4.37.1 is pending.

The [local audit](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#reproduce-the-local-checks) compiles the public book and lab files with Lean and Mathlib 4.37.1. It checks the axioms of every declaration, including private helpers. The [older log](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure_lean.log) lists 22 checks from an earlier version of one file. The external project files below have their own build histories.

<a id="section-recovery-and-measurement-design"></a>

### Recovery and measurement design

- **Chapters 1 and 3.** [Practitioner.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) gives a decoder on all readings, the metric lower bound, the first merge and the nuisance criterion. The author still needs to compare the formal statements with the text. [`Filtered.lean` · `first_detection`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/invisible-tensors/Filtered.lean#L83) treats the related case of a tensor filtration.
- **Chapter 5.** [`Signs.lean` · `decode`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Signs.lean#L155) and `unique` concern a particular signed-query construction. Its check columns carry labels 1 through 14, then 16, 17, 18 and 28. Lab C uses 1 through 18. [`Recovery.lean` · `deletion_iff_unique`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Recovery.lean#L299) and `four_iff_two` relate injectivity after deletions to uniqueness of the underlying signal. The separate Lean check for 5.1 treats the general distance threshold in both directions. The text also gives the Hasse derivative identity.
- **Chapter 6.** [`Budget.lean` · `minimax`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Budget.lean#L425) and [`Price.lean` · `partition_price`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/legal-probes/Price.lean#L159) give combinatorial budget arguments. [`Superposition.lean` · `bank_erasure_cert_30`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/Superposition.lean#L626) and the 34- and 44-row certificates concern erasure constraints. [Study 1](RESEARCH_COMPANION.md#study-1) gives the Gaussian moment thresholds. The public check counts erasures on one cut. The wider check includes the moment criterion and the separate rank test at order zero. The five-seed measurements come from the project records.

<a id="section-activations-and-learning"></a>

### Activations and learning

- **Chapters 7–11.** [`Kernels.lean` · `silu_kernel`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/nonlinear-kernels/Kernels.lean#L119) and the sigmoid, tanh and gated results in the same file address particular families. The book file contains `silent_parity_decouple`, `origin_vanish_of_antipodal_sum`, `largest_dilation_eventually_nonzero`, `flat_dilation_contraction_zero`, `silent_gate_iff`, `pos_homog_ray_blind` and `three_point_identities`. The wider checks for 8.1 and 8.2 include the tensor conditions and dilation rigidity. The chapters also give the arguments in words and formulas.
- **Chapters 12–14.** The [pooling calculation](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/CorePool.lean) covers the multiplier step of Theorem 14.1. [Practitioner.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) checks the signed error and row costs for 14.2. The wider check derives the coefficient lists from the two presentations and treats sharpness for a specified pair.

<a id="section-quantization-recurrence-and-attention"></a>

### Quantization, recurrence and attention

- **Chapters 15–17.** [`OperatorQuotientV2.lean` · `asymmetric_pa_kronecker_gptq_2d_exact_loss`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L199) addresses the quadratic identity. The same file gives a compensated risk bound, a **two-dimensional** orthogonal GMD construction and a ridge balancing identity. [Rounding.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Rounding.lean) proves both directions of the nearest-set criterion using the cost on the inverse displacement. The wider check identifies the transported quadratic form. For 15.1 the public file gives the cost inequalities and the wider check includes simultaneous attainment and deletion. For 17.3 the public file gives the allocation comparison.
- **Chapter 18.** Chapter 18 and Studies 11–14 give the seven proofs. For 18.2 the local proof starts with the risk formula and checks the earliest minimum, including ties. A separate Lean check derives the formula from the noise model. Labs G and H and the [worked checks](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18) test examples. The [Ouro Lean files](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition/proofs) verify individual algebraic steps. The curvature argument uses calculus and the recorded bounds use interval arithmetic. The [22 December proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) checks the 17-weight example over an ordered field. The wider check for 18.1 treats the general projection identity and the test for positive gain.
- **Chapters 19–21.** [`MomentMatchedAttention.lean` · `mma_virtual_slot_lower_bound`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/gauge-calibrated-kv-compaction/lean/MomentMatchedAttention.lean#L142) bounds the slot count. The subsequent simplex identities assume specified moment conditions. [`OperatorQuotientV2.lean` · `coupled_eb_gqa_elimination`](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/lean/OperatorQuotientV2.lean#L917) treats a calibration step. The book file includes `tv_chord_bound`, `cubic_peak`, `calibration_nullspace_minimax` and `four_axis_error_composition`. The last of these is a four-step triangle inequality in a pseudometric. Applying it to a cache requires a bound for each step in that same distance. [ResponseGap.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ResponseGap.lean) checks the change in a response and a swap attaining the bound in [the four-slot example](#section-the-closest-pair-of-caches).

---

<a id="sources"></a>

# Sources & Contributions

*Hidden Information · LocalSymmetry / Gnomon Research Series · December 2026*

Who established the result, what did we do with it, and how much can we claim? Each chapter links a claim to its antecedents, identifies our work and separates project records from independent sources. Follow a chapter title below for its sources. The [research companion](RESEARCH_COMPANION.md#companion) expands the proofs and controls from Chapters 6, 14, 15 and 18. The [comparison notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/attribution) link each result to the earlier text and to the checks you can run.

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

<a id="section-where-the-distinction-matters-most"></a>

## Where the distinction matters most

Our contribution begins with a way to carry a test from one field into another. Pick two cases that need different answers. Follow them until the system loses the distinction. Then try the smallest repair you can justify.

In [Figure 8.3](#figure-activation_atlas) twelve rows give nine different answer patterns. Four of the five tests suffice to tell all nine patterns apart. Three binary tests can separate at most eight patterns. In [Figure 19.3](#figure-cache_corners) two slots preserve the slope of an answer at the origin. A third is needed to preserve the curvature of the log mass as well. Both counts depend on the question.

- **Measurement budgets.** [Chapter 6](#section-sources-and-contributions-for-chapter-6) gives the Gaussian family result with its positive-cut condition and an example where charging an empty private dimension overprices the bank. The structured moment threshold comes from Gnomon working notes. The chapter now includes the volume and projection argument, the partition proof and the reduction to a fixed target. Independent review of the result and its priority remains open.
- **Neural activations.** [Chapter 8](#section-sources-and-contributions-for-chapter-8) credits ridge uniqueness to Buhmann and Pinkus. Theorem 8.2 addresses a different issue. Can a single identity between dilations force a profile with a full one-sided expansion to be polynomial even away from zero? [Chapter 10](#section-sources-and-contributions-for-chapter-10) gives a second concrete calculation comparing a continuum of probes with a grid.
- **Rank and order.** [Chapter 14](#section-sources-and-contributions-for-chapter-14) starts from established pooling and connected-design arguments. Our derivations address prescribed rank losses in disjoint groups and give a sharp contrast error of $4h(k-h)\varepsilon/k$ for two cyclic orders. Binary swap cancellation and the one-rival forward KL calculation have direct precedents.
- **Two readers.** The trace optimum in [Chapter 15](#section-sources-and-contributions-for-chapter-15) recovers the binary state-discrimination dual. Two-reader fair PCA in [Chapter 18](#section-sources-and-contributions-for-chapter-18) also has a published solution. Our focus is the construction of feature banks and the joint feasibility test with width, gain, energy and error constraints.
- **Attention.** [Chapter 19](#section-sources-and-contributions-for-chapter-19) credits MoMA for the anchored simplex. To match a full first-order response with unrestricted slots and positive anchor masses, we count the rank of the cross-covariance. This objective leaves the key covariance free. [Chapter 20](#section-sources-and-contributions-for-chapter-20) records how the calibration choices performed on the stated samples.

These are statements of contribution. Priority for the narrower mathematical formulations remains open. A project’s own preprint documents provenance, and an independent result may use different notation or appear in another field.

<a id="section-chapter-guide"></a>

## Chapter guide

<a id="section-i-data-models"></a>

### I · Data models

<a id="section-1-where-information-first-disappears-https-localsymmetry-git"></a>

#### [1. Where Information First Disappears](#section-sources-and-contributions-for-chapter-1)

The chapter turns view determinacy into a debugging procedure. It traces conflicting customer summaries back to a specific rollup and demonstrates a one-column repair on the two histories.

**Assessment.** Nash, Segoufin and Vianu give the determinacy condition in 1.1. The error bound follows from the triangle inequality. Theorem 1.2 uses the fact that a deterministic step cannot separate inputs already merged. The bank example shows how to find the responsible step and check a repair.

<a id="section-2-when-tables-lie-without-containing-a-single-wrong-number-h"></a>

#### [2. When Tables Lie Without Containing a Single Wrong Number](#section-sources-and-contributions-for-chapter-2)

The chapter connects a target query’s interaction matrix to a warehouse design choice. With unrestricted real variation and fixed rank-one measurements, the centered rank counts how many extra sums must survive the rollup. The cycle witness and NumPy example make that count testable.

**Assessment.** The count argument uses classical moves for fixed margins. The real-table formula follows by centering the interaction and counting rank-one terms. The warehouse interpretation asks how many fixed extra sums to retain. The answer can drop for bounded integers, even with exactly the same margins.

<a id="section-3-why-timing-is-information-https-localsymmetry-github-io-hi"></a>

#### [3. Why Timing Is Information](#section-sources-and-contributions-for-chapter-3)

The chapter pairs a one-pass order statistic with a test for information erased by pooling. It reports the project’s particular length-shift and classification experiments and gives a worked example in which a positively correlated feature raises deployed squared error.

**Assessment.** The Gaussian projection in 3.1 and the squared-loss identity in 3.2 are standard. The two inclusions let a practitioner test for leakage and lost distinctions separately. The classifier comparisons measure the entire edit on each test set. Inserting “please” also changes length and word counts.

<a id="section-ii-reliable-information"></a>

### II · Reliable information

<a id="section-4-bits-surprise-and-invisible-interactions-https-localsymmet"></a>

#### [4. Bits, Surprise, and Invisible Interactions](#section-sources-and-contributions-for-chapter-4)

The chapter tests two ways of measuring what a missing sensor costs on the same three states. Its four-source audit and the worked parity table give readers separate checks for lost information and interactions missed by linear screening.

**Assessment.** The switch calculation is Walsh expansion. Entropy submodularity explains the inequality for missing parts of a record. Two small examples show exactly where it breaks if we ask for a worst case or change the target. The four-bit study is a finite check.

<a id="section-5-can-you-trust-your-measurements-https-localsymmetry-github"></a>

#### [5. Can You Trust Your Measurements?](#section-sources-and-contributions-for-chapter-5)

The chapter translates function correction into a test for a sensor bank and pairs it with a check of how many records all sensors accept together. The project contributes the signed-query implementation and the worked tests for the short and doubled banks.

**Assessment.** Lenz and colleagues give the cross-target distance condition for substitution errors. Removing erased coordinates gives the mixed-error rule in 5.1. The two banks illustrate this calculation. The signed-query proof uses a different set of check labels, and doubling the short bank gives a sufficient length for two errors.

<a id="section-6-why-some-recoverable-answers-are-practically-unrecoverable"></a>

#### [6. Why Some Recoverable Answers Are Practically Unrecoverable](#section-sources-and-contributions-for-chapter-6)

The chapter connects a target-specific recovery bound to sensor allocation after erasures. Gnomon working notes state the Gaussian moment thresholds for overlapping families and individual targets. The chapter derives them for independent Gaussian rows with full support in each family’s subspace. The paired bank experiment and the orthogonal helper calculation illustrate how an extra row can stabilize a particular answer.

**Assessment.** Theorem 6.1 is an optimal recovery calculation. A standard inverse chi-square law gives the threshold for one unrestricted Gaussian family. The Gnomon argument for overlapping families uses only cuts of positive private dimension and recomputes the usable span for a fixed target after every erasure. Priority for that combination remains open.

<a id="section-iii-activation-geometry"></a>

### III · Activation geometry

<a id="section-7-relu-sigmoid-and-the-shapes-they-can-detect-https-localsym"></a>

#### [7. ReLU, Sigmoid, and the Shapes They Can Detect](#section-sources-and-contributions-for-chapter-7)

We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

**Assessment.** Reflection separates the linear and even parts of bias-free ReLU. The restriction was known. We put three signed point sets next to one another so that a reader can test a different failure on each.

<a id="section-8-a-general-theory-of-what-an-activation-can-see-https-local"></a>

#### [8. A General Theory of What an Activation Can See](#section-sources-and-contributions-for-chapter-8)

We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

**Assessment.** The degree bound in 8.1 comes from ridge-function uniqueness. The signed-mass formulation keeps the polynomial cancellations that survive across lines. For 8.2 the important case is a flat remainder. We located related independence results with other assumptions and leave priority for this exact formulation open.

<a id="section-9-what-biases-and-gates-change-https-localsymmetry-github-io"></a>

#### [9. What Biases and Gates Change](#section-sources-and-contributions-for-chapter-9)

We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers. A comparison of two handwritten digits shows the restriction at work in trained networks.

**Assessment.** The variable-bias result belongs to classical approximation theory. Our finite tests distinguish one fixed shift from a variable shift, and one gate from a family of gates. We also give an explicit two-layer construction on finitely many rays. The linear limit for bias-free ReLU networks on symmetric data belongs to [Zhang, Saxe and Latham](https://arxiv.org/abs/2406.12615).

<a id="section-10-why-a-weak-signal-is-easy-to-miss-https-localsymmetry-git"></a>

#### [10. Why a Weak Signal Is Easy to Miss](#section-sources-and-contributions-for-chapter-10)

We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

**Assessment.** The calculation separates existence of a useful weight from the chance of sampling it. The powers of the bias come from a particular seven-point design. The normalization example differentiates an existing architectural choice.

<a id="section-11-curvature-frequencies-and-hidden-interactions-https-local"></a>

#### [11. Curvature, Frequencies, and Hidden Interactions](#section-sources-and-contributions-for-chapter-11)

We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

**Assessment.** Peano’s kernel, the Hermite coefficients of ReLU and the Walsh derivative are earlier results. The Fourier calculation supplies a sign test for every odd sigmoid coefficient. The gate example compares two ways to measure the same three-way interaction.

<a id="section-iv-neural-learning"></a>

### IV · Neural learning

<a id="section-12-what-neural-networks-learn-first-https-localsymmetry-gith"></a>

#### [12. What Neural Networks Learn First](#section-sources-and-contributions-for-chapter-12)

The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

**Assessment.** The fixed-feature decay follows least-squares kernel flow. For a particular cubic target we work out the full correlation of one gated unit. That calculation predicts a crossing time under a specified initialization and loss. A finite training run tests the prediction.

<a id="section-13-when-learning-one-pattern-prevents-learning-another-https"></a>

#### [13. When Learning One Pattern Prevents Learning Another](#section-sources-and-contributions-for-chapter-13)

The chapter evaluates a weak quadratic mode at the strong mode’s halfway point and compares the equilibria under decay and a scaled Gram penalty. It also derives a normalized shortcut coefficient for a two-feature model and reports how a changed hop count exposed a flaw in the register generator.

**Assessment.** The factorization flow and its logistic solutions are prior work. Evaluating one feature when the other is halfway learned distinguishes delay from suppression. In a second example a variance penalty has an explicit effect that depends on how much the environments disagree.

<a id="section-14-how-to-know-whether-a-hidden-signal-is-real-https-localsy"></a>

#### [14. How to Know Whether a Hidden Signal Is Real](#section-sources-and-contributions-for-chapter-14)

Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. The book also contributes the four-gate workflow, the swapped-rate example and the digit and ink experiments, including failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

**Assessment.** A connected design identifies the content differences in 14.2. We give the sharp error of the stated two-order calculation. The companion treats both KL directions in 14.1, the sharp row bound in 14.3 and the threshold for a shared code in 14.4. Earlier results cover several of the exact and single-rival cases.

<a id="section-v-hidden-symmetries"></a>

### V · Hidden symmetries

<a id="section-15-different-parameters-the-same-computation-https-localsymm"></a>

#### [15. Different Parameters, the Same Computation](#section-sources-and-contributions-for-chapter-15)

The chapter translates balancing into a test for choosing coordinates at a transformer bridge. It pairs a placement rule for nested feature spaces with a minimum-energy construction for two readers, then shows how to lift the solution back to constrained raw features. The handwriting example reports when the tighter gain bound buys no additional certified decisions. Theorem 15.4 computes the minimum dimension of the error span for a fixed linear edit. The supporting notes derive the tree block test and integer width example. Theorems 15.5 and 15.6 give an exterior test on loops and a width separation for a normalized readout under repeated writes. Theorem 15.7 specializes set generation to write-invariant codes. Theorem 15.8 credits the head count to Rajaraman, Sundaram and Tesfaye. Our further calculations concern the extremal coefficient, gain, optimal settings and routed error budgets. Theorems 15.9 and 15.10 apply classical estimation and reachability to the compatibility of readers across layers and the order of residual updates. Theorems 15.11–15.13 concern optimal wiring, a local test for unwanted responses and the cost of sharing keys under explicitly stated noise models. The companion gives proofs and synthetic checks. Theorems 15.14–15.16 concern the necessity of a shared identity function, an additive update in a tied register and the minimax error of bounded attention mixtures. Their proofs use explicit resource assumptions. Theorems 15.17–15.19 derive the common cell, the accuracy cost of avoiding it and a repeated update from observation budgets. The formal checks cover future equivalence, distinguishing words, the combinatorial covering bound and the finite star count after the topological step. Priority for the specific formulations is unsettled.

**Assessment.** Classical balancing, factorization and rank approximation explain 15.1. The companion compares the restrictions imposed by edits, shared readers and repeated commands. We distinguish existing formulas from our reductions and test the sharp examples. In 15.8 the unconstrained head count belongs to earlier work.

<a id="section-16-quantization-is-a-discrete-decision-problem-https-localsy"></a>

#### [16. Quantization Is a Discrete Decision Problem](#section-sources-and-contributions-for-chapter-16)

The chapter uses a codebook transport test to diagnose why an exact real change of coordinates can alter discrete rounding. It connects the project’s two-sided residual calculation and allocation reversal to concrete tests of the encoder and file format.

**Assessment.** Transporting the nearest-codeword set is an elementary fact about a change of coordinates. Earlier methods already use rotations, compensation and two-sided curvature. Our examples expose failures when a tie rule, grid, bit budget or byte layout changes what the encoder can do.

<a id="section-17-the-token-that-was-almost-invisible-https-localsymmetry-g"></a>

#### [17. The Token That Was Almost Invisible](#section-sources-and-contributions-for-chapter-17)

The project isolates a key-projection failure and tests a three-stratum, trace-normalized calibration rule together with diagonal shrinkage and more damping. [Separate tests](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/evidence/2026-12-31-ch17-keys) show that the calibration rule brings nearly all of the improvement in token loss. They do not isolate position zero. The three weights were chosen by hand. The chapter reports matched-byte comparisons alongside a decision guardrail that failed despite lower KL. In a separate allocation experiment KL rose while perplexity fell.

**Assessment.** The allocation inequality is weighted Cauchy–Schwarz, the first tie is a known KL boundary, and the surrogate comparison is a standard uniform-error argument. Our contribution here is the calibration design and its paired evaluation, including the result that lost 18 correct answers on balance. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) hold the accuracies and the pass rule. We added the [sign tests and intervals](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) afterward.

<a id="section-18-when-a-transformer-thinks-twice-https-localsymmetry-githu"></a>

#### [18. When a Transformer Thinks Twice](#section-sources-and-contributions-for-chapter-18)

The two-reader width formula is an application of published fair PCA. The alternating-table example uses partial regression. We work out a stopping rule for a toy model with independent drift and convert two readers' gain and energy limits into angular tolerances. For the four-pass experiment, we keep one answer key across runs, test whether the last write can be replaced by a mixture and calculate how much answer mass a new choice needs.

**Assessment.** We credit the [published two-group optimization](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=3) in 18.3 and the [known two-signal geometry](https://arxiv.org/pdf/2405.07281v2#page=3) in 18.4. The last three arguments use [logistic loss factorization](https://proceedings.mlr.press/v48/patrini16.pdf#page=3), [perspective](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=103), [logarithmic pooling](https://arxiv.org/pdf/1202.3710v1#page=5) and [interval dominance](https://arxiv.org/pdf/1807.01846v3#page=5). The [seven comparisons](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/chapter18) trace the reductions and the dated examples. We leave priority for the particular formulations open. The [Ouro record](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) checks the last write on stored inputs. The clean average won the eight-view test. In the register test the control scored below guessing, so that comparison is no evidence for the recurrent path.

<a id="section-vi-kv-cache-reduction"></a>

### VI · KV-cache reduction

<a id="section-19-attention-is-a-reverse-measurement-system-https-localsymm"></a>

#### [19. Attention Is a Reverse Measurement System](#section-sources-and-contributions-for-chapter-19)

The chapter characterizes equality by projected sums of key pairs and separates two matching targets. The Gnomon analysis gives the minimum slot count for the complete first-order response via cross-covariance rank, then fits curvature within a rank-one factorization.

**Assessment.** Cross-multiplication and independence of exponentials give the equality test in 19.1. Related work already treats exact fusion, appended slots, moment correction and simplex merging. We spell out which rank is necessary for the response alone and which rank is necessary when the key covariance must also match.

<a id="section-20-what-a-transformer-actually-needs-to-remember-https-local"></a>

#### [20. What a Transformer Actually Needs to Remember](#section-sources-and-contributions-for-chapter-20)

Gnomon uses retained masses and values as the center for two calibration fits, then tests a coupled per-query-head bias estimate with deletion-based selection and frozen values. The book connects these specific choices to a projection identity and records where a simple selector is competitive. Our run of the published attention matching recipe failed on Pythia-160M, where keeping recent slots beat it by a factor of about eight million. We do not use it as a baseline. On QuALITY the intervals do not separate the combined method from TopK-RMS.

**Assessment.** Nonnegative least squares for masses and least squares for values were published before our calibration studies. We compare fits centered on the retained cache, share value rows across query heads and report the full-attention baseline. The choice of calibration queries changes which compressed method wins.

<a id="section-21-the-limit-what-no-compression-method-can-remove-https-loc"></a>

#### [21. The Limit: What No Compression Method Can Remove](#section-sources-and-contributions-for-chapter-21)

The chapter puts the response-covering, bit-counting and rank tests side by side, with an explicit softmax spectrum for orthonormal values. It pairs these tests with a reproducible 120-to-4 example and a byte ledger for hypothetical hybrid caches. The grouping calculation gives a softmax construction that attains the row bound on the specified finite queries with unrestricted virtual keys and values.

**Assessment.** Theorem 21.1 combines metric entropy, a finite packing, best rank approximation and a two-point minimax argument. In the independent-symbol example we can compute the exact minimum distance between two response tables by swapping their closest symbols. This calculation uses only the specified retrieval queries. The 85-fold figure is hypothetical byte accounting.

<a id="section-method-and-limits"></a>

## Method and limits

Six reviews, all by the person described in [Who made this book](#section-who-made-this-book), covered the 21 chapters and six exercise sets in [the starting edition](https://github.com/LocalSymmetry/hidden-information-book/tree/870efa9c80b694ef38335d9cb574a9194f291002). We searched for the underlying mathematical statements, special cases and neighboring methods, then compared the hypotheses and outputs with the chapter claims. We checked the [companion archive](https://github.com/LocalSymmetry/gnomon-public/tree/fa26a770c4b25761c561d2c8bf87c1fa0592734d) separately for project records. Where only bibliographic records or abstracts were available, the comparison is limited to the information they support.

For this revision we compared all 45 numbered results, as well as the central examples in the eight chapters without a numbered theorem. Each number identifies a statement and its hypotheses. It carries no claim of priority. Dates on earlier drafts establish the history of this book. We cite papers separately for the mathematics. The [search log](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/search.csv) lists the queries and the number of records returned. [Chapter 18 has a separate log](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/search.csv).

The guide reports a targeted literature review. It cannot establish worldwide priority. The worked examples, laboratory scripts and model runs are different forms of evidence. The numerical checks cover selected examples. The review did not retrain the language models or independently reconstruct every historical run. [Appendix E](#section-appendix-e-what-the-lean-files-establish) maps the available formal evidence.

<a id="section-citing-this-edition"></a>

## Citing this edition

LocalSymmetry / Gnomon Research Series (2026). *Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See*. Second edition, chapter and result number. Include the [revision](https://github.com/LocalSymmetry/hidden-information-book/commits/main/) you used. For a result credited to earlier authors, cite their paper directly. Cite this book for its derivation, example, implementation or measured comparison when you use it.

---

<a id="theorems"></a>

# Theorems and proof checks

[Lean coverage by theorem](#section-what-lean-checks) · [How to run the checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#reproduce-the-local-checks)

Select a theorem number to read the statement and its assumptions. The short identifiers, such as `ACT.1`, come from the project notes. The chapters leave them out. If a paper or a lab file sends you here with a code, [look it up below](#section-codes-in-the-project-notes). The evidence column distinguishes a proof on the page, a numerical check and a named Lean declaration. The formal check applies to the declaration itself.

[Appendix E](#section-appendix-e-what-the-lean-files-establish) gives the scope of the files. The [chapter source notes](#sources) trace each result to its antecedents. The [comparison of guarantees](#section-which-guarantee-do-you-need) explains why noise bounds, error correction and random agreement tests call for different arguments.

<a id="section-i-when-a-summary-determines-an-answer"></a>

## I · When a summary determines an answer

| Result | Assumptions and evidence |
|---|---|
| [Theorem 1.1](#theorem-1-1) and [Theorem 1.2](#theorem-1-2) `U.1-R` | The target must be constant on each fiber. The first-loss test follows the fibers as successive operations merge inputs. Lab A exhibits a collision. |
| [Theorem 1.1](#theorem-1-1) `U.2-R` | Two indistinguishable states with target distance $d_Z$ force worst-case error at least $d_Z/2$. A whole fiber can require a larger radius in higher dimensions. |
| [Theorem 2.1](#theorem-2-1) `U.2` | Transportation cycles preserve the margins. Lab B computes the double-centered rank in the complete-table example. Fixed zeros, integrality and functional dependencies can change the feasible moves. |
| [Theorem 3.1](#theorem-3-1) and [Theorem 3.2](#theorem-3-2) `U.2` | The first calculation conditions on a pooled Gaussian sample. The second gives the two inclusions needed for invariance to a specified shift and recovery of the target. The experiments use particular features and data. |

<a id="section-ii-faults-and-noise"></a>

## II · Faults and noise

| Result | Assumptions and evidence |
|---|---|
| [Chapter 4](#section-two-ways-to-count-a-loss) `U.2` | Conditional Shannon entropy gives a supermodular loss of information when coordinates are removed. A largest-fiber count can violate this inequality. |
| [Theorem 5.1](#theorem-5-1) `CODE.U1` | With exact coordinate comparisons on any alphabet, $t$ substitutions and $s$ marked erasures require $d_T\ge2t+s+1$. Lab C tests two binary codes. `Signs.lean` and `Recovery.lean` concern related special cases. |
| [Chapter 5](#section-the-records-that-pass-every-check) `CODE.U2-A` | The union bound limits the chance that any tested constraint fails. A proximity guarantee needs additional structure for the family and the distribution of tests. |
| [Study 1](RESEARCH_COMPANION.md#section-polynomial-values-and-multiplicities) `CODE.U3-A` | The binomial expansion gives the Hasse coefficients without division by factorials. Over $\mathbb F_2$ the second coefficient of $X^2$ is one. |
| [Theorem 6.1](#theorem-6-1) `U.2-L` | For unrestricted real inputs and Euclidean noise of radius $\delta$, the minimax error is $\delta\lVert BA^\dagger\rVert_2$ if $\ker A\subseteq\ker B$. Otherwise it is infinite. |
| [Study 1](RESEARCH_COMPANION.md#section-sensors-with-different-fields-of-view) `U.5` | The study derives the all-target and fixed-target moment thresholds for independent Gaussian rows with full support in their subspaces. Only positive private cuts need protection. The partition formula assumes every family has private directions. Lab D samples the one-family case. |

<a id="section-iii-what-an-activation-can-measure"></a>

## III · What an activation can measure

| Result | Assumptions and evidence |
|---|---|
| [Theorem 8.1](#theorem-8-1) `ACT.1` | For a continuous activation on a finite set, vary the weights over the whole space. The proof separates the two parities and then the lines. `silent_parity_decouple` checks the parity step. |
| [Theorem 8.2](#theorem-8-2) `ACT.1g+` | A full one-sided power expansion at zero lets a finite dilation identity force a polynomial. `flat_dilation_contraction_zero` checks a contraction step. The log-periodic examples explain why any prescribed finite smoothness can fall short. |
| [Chapter 9](#chapter-9) `ACT.2` | Varying the bias separates a finite set for ReLU. A linear gate exchanges pair sums and differences. Bias-free ReLU networks are positively homogeneous. The file checks `silent_gate_iff` and `pos_homog_ray_blind`. |
| [Chapter 10](#section-the-width-of-the-useful-interval) `ACT.3` | For the seven points and continuous weights in this example, the smallest raw singular value scales as $b^{3/2}$. The least eigenvalue of the standardized Gram matrix on zero-sum contrasts scales as $b$. The finite grid is a separate calculation. |
| [Chapters 10](#chapter-10) and [11](#chapter-11) `ACT.3–4` | `three_point_identities` checks the three-point algebra behind the gain comparison. Lab E also measures parity on a sign cube. Hinge integration, Gaussian Hermite coefficients and Walsh differences use separate assumptions. |

<a id="section-iv-learning-and-tests-of-a-representation"></a>

## IV · Learning and tests of a representation

| Result | Assumptions and evidence |
|---|---|
| [Chapter 12](#chapter-12) and [13](#chapter-13) `U.6` | Fixed-feature flow gives exponential residuals. The scalar logistic equations require decoupled modes in a different model. The gate and shift experiments test predictions about particular training runs. |
| [Theorem 14.1](RESEARCH_COMPANION.md#theorem-14-1) `RANK.1` | **Exact KL cost of losing specified ranks in disjoint groups.** Positive finite distributions, ties count. Rival exchange and pooling. |
| [Theorem 14.2](#theorem-14-2) `ORDER.1` | **Two orders and the sharp error in a score difference.** Additive content and position, bounded errors. Integrate cyclic differences. |
| [Theorem 14.3](RESEARCH_COMPANION.md#theorem-14-3) `MESSAGE.1` | **Near-exact finite messages and a sharp encoder bound.** Fixed context, row-stochastic factors, no bypass. The rigidity conclusion requires equal alphabet sizes. Written proof and `message_bound.py`. |
| [Theorem 14.4](RESEARCH_COMPANION.md#theorem-14-4) `PROBE.1` | **A common codebook and transfer to new partners.** Fixed alphabet, no bypass, anonymous reader, uniform path triples. Proof and finite examples in `check_probes.py`. |
| [Study 3](RESEARCH_COMPANION.md#study-3) `PROBE.2` | **Identical cut responses with different routes.** Explicit graphs and a named internal clamp. Algebra and finite examples. |
| [Study 4](RESEARCH_COMPANION.md#study-4) `PROBE.3` | **Neuron communities, conditional reselection and transfer.** One Qwen checkpoint and a restricted layer range. Neither refinement cleared the improvement threshold. `labs/community/recount.py` checks four sets of records. |
| [Study 4](RESEARCH_COMPANION.md#study-4) `PROBE.4` | **Deletion responses can agree on every mask and disagree on a transplant.** Fixed group, reader has access to recipient context. `labs/community/Transfer.md` and `separation.py`. |

<a id="section-v-linear-readers-quantization-and-reuse"></a>

## V · Linear readers, quantization and reuse

| Result | Assumptions and evidence |
|---|---|
| [Theorem 15.1](#theorem-15-1) `Q.3 / Q.3b` | Balancing uses positive definite Gramians. The rank-$r$ truncation error is the sum of the discarded squared singular values. `OperatorQuotientV2.lean` gives a related ridge identity. |
| [Theorem 15.2](RESEARCH_COMPANION.md#theorem-15-2) `READ.1` | **Exact placement of nested feature banks and hard anchors.** Simultaneous linear access on fixed examples. Adapted row basis and allocation. |
| [Theorem 15.3](RESEARCH_COMPANION.md#theorem-15-3) `READ.2` | **Minimum energy under two bounded readouts.** Shared free space and charged raw bank. Positive spectral part and shortest lift. |
| [Theorem 15.4](RESEARCH_COMPANION.md#theorem-15-4) `EDIT.1` | **Minimum dimension of the error span for a fixed linear edit.** Full Cartesian grid, fixed linear reader and a possibly oblique projector. No norm guarantee. Written proof and exact rational examples in `boundary.py`. |
| [Theorem 15.5](RESEARCH_COMPANION.md#theorem-15-5) `RING.1` | **Count common orthogonal blocks from a connected graph of pairs.** At least three supported external legs. Linear arithmetic for bounded ring dimensions. Written proof and `ring.py`. |
| [Theorem 15.6](RESEARCH_COMPANION.md#theorem-15-6) `WRITE.1` | **Exact width of a normalized Boolean head.** Both bit writes, exact linear updates. Readout class specified. Written proof and `check_writes.py`. |
| [Theorem 15.7](RESEARCH_COMPANION.md#theorem-15-7) `WRITE.2` | **Minimum memory under a polynomial readout.** Both writes, total degree, a nonzero full interaction. Written proof, combinatorial lower bound in `Width.lean` and `check_depth.py`. |
| [Theorem 15.8](RESEARCH_COMPANION.md#theorem-15-8) `GAIN.1` | **Sharp gain and head count at minimum gain.** Fixed queries, one bit per slot, bounded values and weight changes, free output constant. Written proof, `check_gain.py` and `check_tied.py`. |
| [Theorem 15.9](RESEARCH_COMPANION.md#theorem-15-9) `STACK.1` | **Recovering a task through a stack.** Linear system or local derivatives, Euclidean disturbance budget. Written proof and `check_composition.py`. |
| [Theorem 15.10](RESEARCH_COMPANION.md#theorem-15-10) `STACK.2` | **Collision under reordered residual updates.** Closed shears, independent coordinate errors. Exact construction, lab and `check_composition.py`. |
| [Theorem 15.11](RESEARCH_COMPANION.md#theorem-15-11) `KEEP.1` | **When to finish a pair.** Bilinear trees, independent inputs, fixed clean power and isotropic noise. Written proof, lab and `check_selectivity.py`. |
| [Theorem 15.12](RESEARCH_COMPANION.md#theorem-15-12) `KEEP.2` | **The sibling test.** Exact task, full-support product inputs, independent isotropic perturbations. Written proof and `check_selectivity.py`. |
| [Theorem 15.13](RESEARCH_COMPANION.md#theorem-15-13) `KEEP.3` | **The cost of sharing keys.** Fixed width, common contrast grid and additive noise on queries and key differences. Factorization, lab and `check_selectivity.py`. |
| [Theorem 15.14](RESEARCH_COMPANION.md#theorem-15-14) `PATH.1` | **Three commands force the shared computation.** Continuous bottleneck, anchored common path, independent blocks. Written proof and lab. |
| [Theorem 15.15](RESEARCH_COMPANION.md#theorem-15-15) `PATH.2` | **Overlapping sequences force an update.** Tied exposed register, all words of fixed length, all real increments. Proof and finite walk optimizations. |
| [Theorem 15.16](RESEARCH_COMPANION.md#theorem-15-16) `PATH.3` | **The price of reading an address.** Adaptive convex mixtures, bounded ratios, worst-case disturbances after pooling. Proof, lab and `check_overlap.py`. |
| [Theorem 15.17](RESEARCH_COMPANION.md#theorem-15-17) `CELL.1` | **Two reads force a star.** Minimum continuous storage, late sign, two adaptive reads. Written proof and `Star.lean` for counting. |
| [Theorem 15.18](RESEARCH_COMPANION.md#theorem-15-18) `CELL.2` | **The cost of avoiding the center.** Fixed pairs, unit balls, uniform error and a gain bound. Proof, lab and `check_cells.py`. |
| [Theorem 15.19](RESEARCH_COMPANION.md#theorem-15-19) `CELL.3` | **One more command.** Full real domain, matching width, tied updates, common endpoints. Proof and one-length counterexample. |
| [Theorem 16.1](#theorem-16-1) `Q.DISC-A` | Transform the metric and carry the codebook along with the coordinates for exact nearest-codeword projection. The native encoder comparisons in Chapter 16 also change grouping or weight tying. |
| [Chapter 16](#chapter-16) `Q.2 / Q.2b / Q.8` | The Schur complement measures best linear residual variance. The compensation identity applies to the stated quadratic loss. The companion file checks the two-dimensional Kronecker loss and a two-dimensional geometric mean construction. |
| [Theorem 17.1](#theorem-17-1) `Q.2-PULLBACK / SINK` | Weights proportional to the group bounds minimize the derived upper bound. The calibration weights in the experiment were chosen by hand, without measuring these bounds. Lab F shows how changing a weight changes the codeword. |
| [Theorem 17.2](#theorem-17-2) `Q.MARGIN / Q.KL-FLIP` | Moving the winning probability to a tie with the closest rival has an exact KL cost. `verify_edition2_labs.py` checks the three-option example. |
| [Theorem 17.3](#theorem-17-3) `Q.RD` | Uniform loss error at most $\epsilon$ over the same feasible set bounds allocation regret by $2\epsilon$. The observed regressions alone do not identify their cause. |
| [Study 11](RESEARCH_COMPANION.md#study-11) `L.1 / L.2 / L.4 / Q.10` | The study gives a spherical step, a rank obstruction and a coherence ratio between 0 and $T$ for nonzero total step energy. A ratio above one indicates positive net cross terms. |
| [Theorem 18.1](RESEARCH_COMPANION.md#theorem-18-1) `U.L3` | **Partial regression for alternating tables.** The Frisch–Waugh–Lovell calculation holds the index stream fixed. Lab G packs 17 indices in nine bytes. [Collision.lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean) checks the example over all tied assignments. |
| [Theorem 18.2](#theorem-18-2) `U.L4` | **A stopping rule for a toy drift model.** Least-squares variance and compulsory drift are assumed independent, and their costs are added. The sum gives the threshold. This is not a rule for choosing the depth of a transformer. Lab H searches a finite grid. |
| [Theorem 18.3](RESEARCH_COMPANION.md#theorem-18-3) `READ.3` | **Two-group fair PCA.** Apply the published result of Tantipongpipat and colleagues to two normalized maps. The proof covers tied eigenvalues. No power cap is imposed. |
| [Theorem 18.4](RESEARCH_COMPANION.md#theorem-18-4) `READ.4` | **One channel under joint limits.** Convert each bounded fit to a required cosine, then use the two-signal geometry of multicast beamforming. The lab checks unequal gains and error budgets. |
| [Theorem 18.5](RESEARCH_COMPANION.md#theorem-18-5) `LOOP.5` | **One key across passes.** Use the logistic loss identity in Patrini and colleagues. Add the signed changes before maximizing over one fixed sign per group. Independent signs across groups make the bound exact. |
| [Theorem 18.6](RESEARCH_COMPANION.md#theorem-18-6) `LOOP.6` | **When the endpoint mixture wins.** The perspective construction gives a sufficient curvature test in the relative logits. The check covers each stored incoming state separately. A common mixing weight need not work. |
| [Theorem 18.7](RESEARCH_COMPANION.md#theorem-18-7) `LOOP.7` | **Room to change the winner.** Logarithmic pooling and interval dominance give the choice test. With fixed positive answer masses the proof also gives the exact cost of protecting full loss. Equality in the winner test allows only a tie. |

<a id="section-vi-what-a-cache-must-keep"></a>

## VI · What a cache must keep

| Result | Assumptions and evidence |
|---|---|
| [Theorem 19.1](#theorem-19-1) `KV.U1-E` | For finite nonempty caches with positive masses, cross-multiply the two attention ratios and group equal projected key sums. Restricting the queries changes the test. |
| [Chapter 19](#chapter-19) `KV.U1a+ / MOM.3` | `tv_chord_bound` and `cubic_peak` cover the total variation and scalar cubic bounds. The local moment fit uses the rank of a cross-covariance and unrestricted virtual slots. |
| [Chapter 20](#chapter-20) `U.L2 / S.5` | The measured shift between recurrent and cache paths concerns the stated freezing protocol and scoring positions. It cannot rule out other computations. |
| [Chapter 20](#figure-cache_swap) `PA-AM / GQA` | Prior-centered fitting depends on calibration queries. `coupled_eb_gqa_elimination` concerns one elimination step. The combined selector and frozen-value results are measurements. |
| [Theorem 21.1](#theorem-21-1) `KV.U2 / KV.U2-R` | For $K$ orthonormal values and $1\le b\le K$ shared value rows, the RMS lower bound is $\lambda\sqrt{(K-b)/K}$ on the specified retrieval queries. Lab I attains it. The bit and covering bounds have different hypotheses. |
| [Chapter 21](#chapter-21) `KV.U1 / KV.U2` | `four_axis_error_composition` joins four bounds by the triangle inequality. `calibration_nullspace_minimax` treats a target hidden from calibration. Neither determines the cost of natural contexts. |

<a id="section-codes-in-the-project-notes"></a>

## Codes in the project notes

Each code names one step of an argument. The table gives the place where the book explains it.

| Code | Where | Section |
|---|---|---|
| `U.1-R`, `U.2-R` | Chapter 1 | [Theorem 1.1](#theorem-1-1) |
| `CODE.U1` | Chapter 5 | [Theorem 5.1](#theorem-5-1) |
| `CODE.U2-A` | Chapter 5 | [The records that pass every check](#section-the-records-that-pass-every-check) |
| `U.2-L` | Chapter 6 | [Theorem 6.1](#theorem-6-1) |
| `ACT.1`, `ACT.MASTER` | Chapter 8 | [Theorem 8.1](#theorem-8-1) |
| `ACT.1a` | Chapter 8 | [Cancellation between lines](#section-cancellation-between-lines) |
| `ACT.1g+`, `ACT.1g++`, `ACT.ORDINARY` | Chapter 8 | [Theorem 8.2](#theorem-8-2) |
| `ACT.1d`, `ACT.1l`, `ACT.1c`, `ACT.1h`, `ACT.1i`, `ACT.1e` | Chapter 8 | [The smoothness assumption](#section-the-smoothness-assumption) |
| `ACT.2a` | Chapter 9 | [Moving a threshold between two projections](#section-moving-a-threshold-between-two-projections) |
| `ACT.2b`, `ACT.3g` | Chapter 9 | [Does a single fixed bias suffice?](#section-does-a-single-fixed-bias-suffice) |
| `ACT.2c`, `ACT.2d` | Chapter 9 | [The extra measurement supplied by a gate](#section-the-extra-measurement-supplied-by-a-gate) |
| `ACT.2f`, `ACT.2g` | Chapter 9 | [A second hidden layer](#section-a-second-hidden-layer) |
| `ACT.3a`, `ACT.3h–3j` | Chapter 10 | [Best fit with one probe](#section-best-fit-with-one-probe) |
| `ACT.4a` | Chapter 10 | [Three targets on the same three points](#section-three-targets-on-the-same-three-points) |
| `ACT.4` | Chapter 10 | [What can one percent of the inputs change?](#section-what-can-one-percent-of-the-inputs-change) |
| `ACT.3d` | Chapter 11 | [Area weighted by curvature](#section-area-weighted-by-curvature) |
| `ACT.3e` | Chapter 11 | [Degrees under a Gaussian input](#section-degrees-under-a-gaussian-input) |
| `ACT.3f` | Chapter 11 | [A gate and a three-way interaction](#section-a-gate-and-a-three-way-interaction) |
| `ACT.3b` | Chapter 12 | [The time scale of one mode](#section-the-time-scale-of-one-mode) |
| `Q.3`, `Q.3b` | Chapter 15 | [Theorem 15.1](#theorem-15-1) |
| `Q.DISC-A` | Chapter 16 | [Theorem 16.1](#theorem-16-1) |
| `Q.2` | Chapter 16 | [Compensation across a matrix](#section-compensation-across-a-matrix) |
| `Q.2b` | Chapter 16 | [Which layer gets the extra bit?](#section-which-layer-gets-the-extra-bit) |
| `Q.8` | Chapter 16 | [A rotation and a new pivot order](#section-a-rotation-and-a-new-pivot-order) |
| `Q.2-PULLBACK` | Chapter 17 | [The weight of the first token](#section-the-weight-of-the-first-token) |
| `Q.2-SINK-A` | Chapter 17 | [Giving sequence starts more weight](#section-giving-sequence-starts-more-weight) |
| `Q.2-SINK-B` | Chapter 17 | [Theorem 17.1](#theorem-17-1) |
| `Q.KL-FLIP` | Chapter 17 | [Theorem 17.2](#theorem-17-2) |
| `Q.MARGIN` | Chapter 17 | [When can a lower KL hide a wrong answer?](#section-when-can-a-lower-kl-hide-a-wrong-answer) |
| `Q.RD` | Chapter 17 | [Theorem 17.3](#theorem-17-3) |
| `Q.JOINT` | Chapter 17 | [A choice under a byte budget](#section-a-choice-under-a-byte-budget) |
| `L.4`, `Q.10` | Chapter 18 | [Errors from the same weights](#section-errors-from-the-same-weights) |
| `U.L4-A` | Chapter 18 | [How many passes should we run?](#section-how-many-passes-should-we-run) |
| `U.L4-B` | Chapter 18 | [Theorem 18.2](#theorem-18-2) |
| `KV.U1-E` | Chapter 19 | [Theorem 19.1](#theorem-19-1) |
| `MMA.2` | Chapter 19 | [Preserving the slope](#section-preserving-the-slope) |
| `MOM.3`, `KV.U1b+`, `MMA.4b`, `MMA.2c` | Chapter 19 | [A second cache joins the first](#section-a-second-cache-joins-the-first) |
| `KV.U1d`, `KV.U1a+` | Chapter 19 | [Deleting a row](#section-deleting-a-row) |
| `KV.U1e` | Chapter 20 | [The part of a value that survives the fit](#section-the-part-of-a-value-that-survives-the-fit) |
| `Q.5` | Chapter 20 | [A bias for each query head](#section-a-bias-for-each-query-head) |
| `KV.U1f`, `Q.6` | Chapter 20 | [Shorter values](#section-shorter-values) |
| `KV.U1g`, `KV.U1g++` | Chapter 20 | [Can a running sum replace a cache?](#section-can-a-running-sum-replace-a-cache) |
| `EXT-13/14B`, `S.5` | Chapter 20 | [What a recurrent layer kept](#section-what-a-recurrent-layer-kept) |
| `KV.U1` | Chapter 21 | [Errors that add](#section-errors-that-add) |
| `KV.U2`, `KV.U2-R`, `KV.U2a`, `KV.U2b`, `KV.U2c`, `KV.U2d` | Chapter 21 | [Theorem 21.1](#theorem-21-1) |
| `U.L2-A` | Chapter 21 | [Counting distinguishable answers](#section-counting-distinguishable-answers) |
| `CODE.U3-A` | Study 1 | [Polynomial values and multiplicities](RESEARCH_COMPANION.md#section-polynomial-values-and-multiplicities) |
| `U.5` | Study 1 | [Sensors with different fields of view](RESEARCH_COMPANION.md#section-sensors-with-different-fields-of-view) |
| `U.L3-A` | Study 11 | [Theorem 18.1](RESEARCH_COMPANION.md#theorem-18-1) |
| `L.2` | Study 11 | [Equal angles and different work](RESEARCH_COMPANION.md#section-equal-angles-and-different-work) |
| `U.L3-B` | Part V problems | [Problem 5.4](#problem-5-4) |

<a id="section-what-lean-checks"></a>

## What Lean checks

Lean has checked mathematical steps for **all 45 numbered theorems** and for **the Gaussian family rule U.5**. The author is still comparing the formal statements with the book.

**Partly verified** covers both a checked step and a complete candidate proof awaiting comparison. **Fully verified** requires a complete proof and a human check of the definitions, assumptions and conclusions. **On paper** means we have no matching Lean check on record.

The tables describe the results of separate Lean runs. A proof link in the last column identifies a step you can [rerun from this repository](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#reproduce-the-local-checks). Those files cover parts of 15 numbered results and U.5. The wider checks used Lean 4.33.0. A [combined build with Lean 4.37.1](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/NEON.md#recorded-checks) is still pending.

[Appendix E](#section-appendix-e-what-the-lean-files-establish) describes related proofs. The [axiom audit](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/check.py) checks dependencies. Experiments and questions of priority need separate evidence.

<a id="section-reports-and-measurements"></a>

### Reports and measurements

| Result | Lean status | Scope of the check |
|---|---|---|
| [1.1](#theorem-1-1) | Partly verified | [Decoder and error bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) cover unused readings and the half-distance bound. The extended check also treats unbounded worst-case error. |
| [1.2](#theorem-1-2) | Partly verified | [First loss](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) identifies the earliest failing stage and two reachable inputs that it merges. |
| [2.1](#theorem-2-1) | Partly verified | Feasible cycles characterize the query on bounded integer tables. A separate rank calculation gives the minimum number of additional measurements on real tables. |
| [3.1](#theorem-3-1) | Partly verified | For Gaussian rows and integrable, conditionally centered noise, the pooled mean leaves the conditional expectation unchanged given length. The minimum risk calculation allows random lengths. |
| [3.2](#theorem-3-2) | Partly verified | The [two inclusions](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) characterize nuisance removal and recovery. The finite-risk calculation gives the exact condition for a shift to increase squared error. |
| [5.1](#theorem-5-1) | Partly verified | The distance threshold works in both directions. Below it, two states with different targets can give the same damaged reading. |
| [6.1](#theorem-6-1) | Partly verified | The lower bound allows nonlinear decoders. The pseudoinverse attains the finite optimum. Failure of the kernel condition gives unbounded error. |
| [U.5](RESEARCH_COMPANION.md#section-sensors-with-different-fields-of-view) | Partly verified | The [count for one cut](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) extends to the Gaussian moment criterion after erasures. The checks distinguish divergence at the threshold from almost sure recovery at order zero. |

<a id="section-activations-and-readers"></a>

### Activations and readers

| Result | Lean status | Scope of the check |
|---|---|---|
| [8.1](#theorem-8-1) | Partly verified | The [parity and origin checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) extend to the line polynomials, tensor cancellations and converse for continuous activations. |
| [8.2](#theorem-8-2) | Partly verified | The [dilation lemmas](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) extend to the polynomial or dilation-independence alternative on the whole half-line, given the full expansion at zero. |
| [14.1](RESEARCH_COMPANION.md#theorem-14-1) | Partly verified | The [multiplier inequality](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/CorePool.lean) is one step. Separate checks cover the choice of rivals, the two pooling rules and both divergence minima. |
| [14.2](#theorem-14-2) | Partly verified | The [signed errors and row costs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) give the bound for specified coefficients. The cycle calculation derives the coefficients, reconstruction and sharp error for each chosen pair. |
| [14.3](RESEARCH_COMPANION.md#theorem-14-3) | Partly verified | The success bound, the permutation of symbols and the sharp encoder bound hold under the stated finite-message assumptions. |
| [14.4](RESEARCH_COMPANION.md#theorem-14-4) | Partly verified | Overlapping uniform triples force one permutation below the error threshold. A boundary example checks why the inequality is strict. |

<a id="section-coordinates-and-memory"></a>

### Coordinates and memory

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.1](#theorem-15-1) | Partly verified | The [cost bounds](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) extend to a single change of coordinates attaining both minima and to the expected error of deleting coordinates before mixing. |
| [15.2](RESEARCH_COMPANION.md#theorem-15-2) | Partly verified | The span condition and every suffix rank bound are necessary. A construction shows that together they suffice. |
| [15.3](RESEARCH_COMPANION.md#theorem-15-3) | Partly verified | The stacked rank gives the minimum width. At that width the checks give the least energy and the unique optimal Gram matrix. |
| [15.4](RESEARCH_COMPANION.md#theorem-15-4) | Partly verified | A dimension bound applies to any linear edit of the permitted rank. A projection attains it. |
| [15.5](RESEARCH_COMPANION.md#theorem-15-5) | Partly verified | After unused directions are removed, the pair equations on a connected graph count the finest simultaneous orthogonal blocks. |
| [15.6](RESEARCH_COMPANION.md#theorem-15-6) | Partly verified | The checks give both minimum widths under fixed linear writes. Even arbitrary readers need as many features as the construction with one division. |
| [15.7](RESEARCH_COMPANION.md#theorem-15-7) | Partly verified | The [finite cover count](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Width.lean) extends to the lower bound, construction and equality cases for linear writes. The checked result assumes at least one bit, as in 15.6. |
| [15.8](RESEARCH_COMPANION.md#theorem-15-8) | Partly verified | The checks give the minimum gain for exact parity and distinguish the head count at that gain from the count with unrestricted gain. |

<a id="section-noise-and-shared-computation"></a>

### Noise and shared computation

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.9](RESEARCH_COMPANION.md#theorem-15-9) | Partly verified | The stack bound allows nonlinear decoders. One linear reader attains the minimum and separates the signal cost from the extra cost of a common reader. |
| [15.10](RESEARCH_COMPANION.md#theorem-15-10) | Partly verified | The median formula gives the first collision. The checks exclude smaller budgets and construct a collision at equality. |
| [15.11](RESEARCH_COMPANION.md#theorem-15-11) | Partly verified | The comparison covers all 15 labeled trees, the error difference and the tie at the crossover. The check of the optimum leaves the exact cost of a mismatched pair for separate review. |
| [15.12](RESEARCH_COMPANION.md#theorem-15-12) | Partly verified | Under full support and positive variances, both directions of the sibling test hold. The checks connect independent disturbances on one space to the product integral. |
| [15.13](RESEARCH_COMPANION.md#theorem-15-13) | Partly verified | The stacked rank decides feasibility. Equality of the Gram matrices decides whether sharing is free. Noise laws may vary across the grid with the required moments fixed. |
| [15.14](RESEARCH_COMPANION.md#theorem-15-14) | Partly verified | The shared computation and the invertible recoding of each block follow on the full space and on products of open balls. |
| [15.15](RESEARCH_COMPANION.md#theorem-15-15) | Partly verified | The surjectivity argument gives the distinct bounds for length two and longer words. Examples attain both constants. |

<a id="section-addresses-and-approximation"></a>

### Addresses and approximation

| Result | Lean status | Scope of the check |
|---|---|---|
| [15.16](RESEARCH_COMPANION.md#theorem-15-16) | Partly verified | The one-head and multiple-head minimax bounds allow continuous weights that depend on packet contents. Two heads attain the multiple-head optimum. |
| [15.17](RESEARCH_COMPANION.md#theorem-15-17) | Partly verified | The [star count](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) is the graph step. The continuity argument now covers adaptive readers allowed to stop after fewer than two reads and forces fixed pairs. |
| [15.18](RESEARCH_COMPANION.md#theorem-15-18) | Partly verified | The [forest count](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) extends to the approximation criterion, the exact star condition and the Lipschitz error bound. The checks also treat repeated pairs. |
| [15.19](RESEARCH_COMPANION.md#theorem-15-19) | Partly verified | Surjectivity gives the uniform bound for one more command. At zero error the reader is a homeomorphism. |
| [16.1](#theorem-16-1) | Partly verified | The [nearest-set equivalence](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Rounding.lean) includes ties. The additional calculation identifies the transported quadratic cost. |
| [17.1](#theorem-17-1) | Partly verified | The weighted loss bound and the unique minimizing allocation hold with the stated positivity conditions. Zero sensitivity is a separate boundary case. |
| [17.2](#theorem-17-2) | Partly verified | The minimum forward divergence over the simplex occurs when the leader ties the runner-up. The checks include competitors on the boundary. |
| [17.3](#theorem-17-3) | Partly verified | The [regret bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) uses one feasible set. The extended check relates pointwise error to the supremum and includes an example attaining the bound. |

<a id="section-repeated-computation"></a>

### Repeated computation

| Result | Lean status | Scope of the check |
|---|---|---|
| [18.1](RESEARCH_COMPANION.md#theorem-18-1) | Partly verified | For fixed indices and unrestricted tables, projection gives the gain from alternating two tables and the exact test for positive gain. |
| [18.2](#theorem-18-2) | Partly verified | The [stopping rule](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/Practitioner.lean) starts from the risk formula. The probability calculation now derives that formula from the model and checks ties and zero drift. |
| [18.3](RESEARCH_COMPANION.md#theorem-18-3) | Partly verified | For two normalized reader losses, the top eigenvalue sum gives the optimum over orthogonal projectors of the required rank. |
| [18.4](RESEARCH_COMPANION.md#theorem-18-4) | Partly verified | The reach and angle constraints give a necessary and sufficient test for a single channel, including the boundary between the two reach formulas. |
| [18.5](RESEARCH_COMPANION.md#theorem-18-5) | Partly verified | Keeping one sign per group across all passes gives the largest loss change for both pair loss and full loss. |
| [18.6](RESEARCH_COMPANION.md#theorem-18-6) | Partly verified | The curvature condition implies an endpoint mixture that preserves the odds and strictly raises both probabilities. The check allows either sign of the margin derivative. |
| [18.7](RESEARCH_COMPANION.md#theorem-18-7) | Partly verified | With positive input probabilities, the checks cover zero proposed shares, the loss criterion and a strict change of winner. An example with a zero input lies outside this theorem. |

<a id="section-cache-limits"></a>

### Cache limits

| Result | Lean status | Scope of the check |
|---|---|---|
| [19.1](#theorem-19-1) | Partly verified | Grouping equal projected sums gives both directions of the test and extends equality from a relatively open set to the whole subspace. |
| [21.1](#theorem-21-1) | Partly verified | The checks treat external covers, independent symbols, shared value rank and the [calibration bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ActivationStructure.lean) separately. The [response gap and swap](https://github.com/LocalSymmetry/hidden-information-book/blob/main/formal/ResponseGap.lean) concern the worked example. |

---

<a id="failed-predictions"></a>

# Failed predictions and counterexamples

On one multiple-choice test, a change to the model lowered the average prediction loss and cost it 18 correct answers. Which result should decide whether to keep the change? It depends on what the test was meant to protect.

A failed gate is a missed acceptance condition. An exploratory comparison may also go against a prediction. Both depend on what was measured. A mathematical counterexample has a different force. A single admissible case settles the proposed universal statement.

<a id="section-what-changed-in-the-experiments"></a>

## What changed in the experiments?

<a id="section-n1-a-lower-loss-and-fewer-correct-answers"></a>

### N1 · A lower loss and fewer correct answers

The `IQ3_XXS` encoder for Qwen3-4B used the same number of bytes as the stock encoder. It reduced mean token KL by 25.10% and WikiText-103 perplexity by 3.71%. On 500 MMLU-Pro questions it gained 30 answers and lost 48, a drop of 3.6 percentage points. The mean margin fell by 1.17 nats. Accuracy went from 25.0% to 21.4%. The [plan](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) allowed a loss of at most 0.50 points, and a fall in the mean margin of at most 0.030 nats. The file failed both checks. The two-sided paired sign test gave $p=0.0535$.

[Chapter 17](#theorem-17-2) calculates exactly how little KL divergence can suffice to change a winner. For probabilities $(0.52,0.45,0.03)$, moving just the first two to a tie takes about 0.00253 nats.

<a id="section-n2-the-allocation-that-won-on-a-surrogate"></a>

### N2 · The allocation that won on a surrogate

At the same byte budget, `Gnomon-RD` raised held-out KL from 0.45781 to 0.49972 against uniform `Gnomon v2.1 IQ2_XS` on Qwen3-4B. The reported increase was 9.16%. On MMLU-Pro it gained 41 answers and lost 47, a drop of 1.2 points that a sign test cannot distinguish from no change ($p=0.59$). Its WikiText-103 perplexity was 5.09% **lower**, 18.40 against 19.38, which favors the allocator. We left that figure out of earlier versions of this page. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) confirm it, so read the result as mixed. The allocator also beat the stock file of the same size, with 18.13% lower KL and 76 correct answers against 49. The `RD_at_U_UD_IQ3_XXS` comparison lost 5.6 points. The two 27B three-tier reallocations raised validation KL by 16.87% and 12.92%.

[Theorem 17.3](#theorem-17-3) needs a uniform bound on the surrogate error. Two things to check are errors in the per-tensor estimates and interactions between tensors. A rise in KL alone cannot tell us how much each contributed.

<a id="section-n3-a-coordinate-change-before-rounding"></a>

### N3 · A coordinate change before rounding

On Qwen3-4B with the native `IQ2_XS` encoder, WikiText-103 perplexity rose 7.84% after a SwiGLU permutation and 0.43% after RMS equalization. The increases for norm folding, signed Paley and block Hadamard were 288.7%, 283.3% and 1,362.6%. In the last three cases the file also grew by 0.778 GB. [Chapter 16](#section-stored-numbers-and-file-formats) explains how grouping and weight tying affect the comparison. The separate PyTorch test used a different encoder.

<a id="section-n4-rounding-a-continuous-repair"></a>

### N4 · Rounding a continuous repair

A ridge correction to `down_proj` in the Qwen3-4B `PA-AM` test had to pass through a second discrete choice. After projection onto the `IQ2_XS` codebook, validation KL rose from 0.35524 to 0.39048. Measure the exported weights. [Figure 16.1](#figure-quantizer_grid) gives a one-weight example of a changed decision.

<a id="section-n5-a-three-bit-method-that-took-4-58-bits"></a>

### N5 · A three-bit method that took 4.58 bits

Alternating two stochastic three-bit approximations reduced excess negative log likelihood by 81.2% relative to the tied three-bit baseline in `EXT-14A`. Packing the two tables took 4.58 bits per weight. The resulting KL was about 4.5 times that of ordinary four-bit rounding at 4.00 bits per weight. [Chapter 18](RESEARCH_COMPANION.md#theorem-18-1) asks what two tables can do when they share one index.

<a id="section-n6-a-new-path-through-the-model"></a>

### N6 · A new path through the model

On the revised five-register problem, a DeltaNet side channel raised the suffix-transfer score from zero to 0.496 under the freezing protocol. The model outscored its matched control on three splits, with 21.1% to 23.4% against 9.8% to 15.2%. The control behaved like a guess among nine digits, which scores 11.1%. A guesser who sees which registers are swapped and ignores the order would expect 25.9% to 28.6%. No model in the saved results reached that level. The gap therefore shows a weak control and gives no evidence for the new path. Disabling that channel at test time caused no reported drop in accuracy. The two reported scores were 23.4% and 21.1%. Two passes reached 22.7%, compared with 21.1% at four. The loss stayed slightly above $\ln 5$, the cost of an even guess among the five digits.

[Chapter 18](#section-a-test-on-five-registers) separates transmitting a signal from showing that the predictor uses it to compose register swaps. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) give 256 questions per split and the paired totals. The individual answers were never saved.

<a id="section-n7-a-shortcut-in-the-register-generator"></a>

### N7 · A shortcut in the register generator

Both `B3` and `G3` scored 100% on the original and reformatted tests and 0% when the depth changed. In the first generator a requested register could inherit the first printed digit whenever the number of hops was smaller than the number of variables. [Chapter 13](#chapter-13) works through the shortcut. The depth change broke it.

<a id="section-n8-a-numerical-control-as-large-as-the-effect"></a>

### N8 · A numerical control as large as the effect

In the `EXT-13` precision check, the intended change was about 0.004 per element. Near one, the upward spacing between BF16 numbers is 0.0078125. Even with no intervention the two calculations disagreed. Recomputing the measured core in FP32 reduced the reported control from about 1.34 to 0.0030 in `M_9` and 0.0015 in `M_8`. The estimated interaction fell from 1.34 to $8.3\times10^{-6}$. [Problem 4.3](#practice-iv) checks the arithmetic. The underlying traces are unavailable here.

<a id="section-n9-the-price-of-recording-position"></a>

### N9 · The price of recording position

The position features used four bins for the first, second, third and later words. Compare the two classifiers on the original inputs before measuring the effect of a change to those inputs.

| Test | Original inputs | After the change |
|---|---|---|
| TREC | The position model alone was right 23 times and the bag alone 20 times. | Adding “please” reduced the position count from 424 to 222 and the bag count from 421 to 419. |
| Banking77 | On the balanced training run the corresponding counts were 111 and 257. Position started 4.74 percentage points behind. | With “please” the position count fell from 2,150 to 2,058 and the bag count from 2,296 to 2,289. |
| MNIST | The richer patch summary gave 934 correct, the simpler one 927. | A one-pixel shift gave 925 and 926. |

[Chapter 3](#figure-fig02_sandwich) calculates the paired tests. The Banking77 value $p=1.85\times10^{-14}$ compares the classifiers on the original requests.

<a id="section-n10-when-a-local-fit-travels-too-far"></a>

### N10 · When a local fit travels too far

A single-anchor fit matches attention near one query. The [earlier GPT-2 summary](https://github.com/LocalSymmetry/hidden-information-book/blob/d81928ffd05d4227e63eddef6238c370702af100/scripts/build_site.py) reported worse results than sparse controls in layers 5 and 10. It gave relative improvements from −105% to −3,935% and from −469% to −2,899%, respectively. The percentages alone give no absolute error.

[Chapter 19](#section-a-limit-of-the-span-test) distinguishes a bound for one query from the empirical choice of a median span cutoff of 8. A match at the anchor supplies no uniform guarantee far from it.

<a id="section-n11-two-paired-tables-two-directions-of-change"></a>

### N11 · Two paired tables, two directions of change

Take the two targets 0 and 1 in [Lab G](RESEARCH_COMPANION.md#lab-g). The fitted tables reproduce both. Swap the tables and the two predictions exchange places. The squared error rises from zero to 2, above the best tied error of $1/2$. This is an exact counterexample to the claim that one should always alternate the tables in either order.

We withdrew the previous model comparison in this entry. [Our evidence notes](#section-two-passes-at-the-same-file-size) explain the change.

<a id="section-n12-one-target-and-five-seeds"></a>

### N12 · One target and five seeds

[Chapter 6](RESEARCH_COMPANION.md#section-five-extra-rows) compares two allocations on a target private to the first family of sensors. In `STABLE-CUT-04`, part C, the median paired amplification ratio of the 38-row to the 35-row design was 1.458. That cleared the primary threshold of one. The stronger predictions missed. The median was below two and only three of five seeds had ratios above one.

<a id="section-n13-finding-the-control-that-changes-just-one-choice"></a>

### N13 · Finding the control that changes just one choice

At 16× compression of the middle region, the combined fit in [Chapter 20](#section-what-we-lost-on-the-test-questions) beat PA-AM on 21 of 24 documents. Against a method that also froze the values but selected by RMS, it won on 13 of 24 documents. The two-sided Wilcoxon test gave $p=0.143$ for that comparison. The evidence isolates the contribution of the selection rule less clearly than the first comparison suggests.

<a id="section-n14-a-loop-that-lost-to-the-unedited-model"></a>

### N14 · A loop that lost to the unedited model

On the [64 two-digit pairs in Chapter 18](RESEARCH_COMPANION.md#section-the-control-that-won), a rule that could switch to early writes beat a last-only adapter by 19 choices. Both methods saw eight versions of each question. Simply aligning the eight unedited margins and averaging them beat the switch by 59 choices. The switch selected the loop on 43 of 64 pairs, then on none of 16 pairs with different wording. A reduction in worst-case loss against one fitted plan leaves open how good an inexpensive output rule can be.

<a id="section-seven-counterexamples-to-try"></a>

## Seven counterexamples to try

| Claim to test | A case to compute |
|---|---|
| The largest-fiber count obeys the Shannon inequality. | On $(0,0),(1,0),(0,1)$, losing both coordinates costs $\log_2 3$ bits, less than the sum of the two single costs. [Chapter 4](#section-two-ways-to-count-a-loss) derives the Shannon inequality separately. |
| A larger dilation span rules out any finite collision. | For $s>0$ take $f(s)=s^{1.3}\exp(\cos(2\pi\log_2 s))$. It has infinitely many log frequencies but $f(2s)=2^{1.3}f(s)$. [Chapter 8](#section-the-smoothness-assumption) removes even the proportional pair. |
| Enough ReLU layers can distinguish every pair of radii. | On a ray, $2F(v)-F(2v)=0$ for every bias-free ReLU network. [Figure 9.1](#figure-ray_wall) shows what a second layer does change. |
| A full-rank continuum guarantees a full-rank grid. | On the seven points in [Chapter 10](#section-the-width-of-the-useful-interval), a symmetric grid containing zero with step $\Delta$ and at least two positive samples gives rank 5 for $0<b\le\Delta$. The continuous family has rank 7. |
| Doubling a weight before rounding makes no difference. | With codewords $-1,0,1$, [Figure 16.1](#figure-quantizer_grid) gives $Q(0.4)=0$ and $Q(0.8)/2=0.5$. |
| The ordinary derivative detects every nonconstant polynomial. | Over $\mathbb F_2$, $X^2$ has zero derivative and second Hasse coefficient one. [Study 1](RESEARCH_COMPANION.md#section-polynomial-values-and-multiplicities) expands the shift. |
| Eight shared value rows suffice for any 32 retrievals. | With orthonormal values and score 10 on each matching key, the RMS error is at least 0.8648 to four decimal places. [Chapter 21](#figure-needles) constructs a softmax cache attaining the bound. An arbitrary nonlinear decoder lies outside this argument. |

---

<a id="measurements"></a>

# Experiments and measurements

What was changed, what stayed fixed and what counted as a success? The comparisons below come from project records. The [source notes](#sources) link the study plans and amendments. Some earlier runs have only a summary. The [data file](../docs/evidence.json) gives the identifiers, reported values and status for each entry.

<a id="section-how-much-noise-can-a-measurement-tolerate"></a>

## How much noise can a measurement tolerate?

[Chapter 6](RESEARCH_COMPANION.md#section-five-extra-rows) distinguishes the worst amplification across all targets from the value for one interaction. In `STABLE-CUT-04-C` the median across five seeds for that interaction fell from 61.95 at 35 rows to 21.61 at 38 rows. A target private to the first family gave a different ordering. Two stronger predictions about that target [failed](#section-n12-one-target-and-five-seeds).

<a id="section-when-does-a-hidden-layer-add-nothing"></a>

## When does a hidden layer add nothing?

[Chapter 9](#section-a-trained-network-with-a-blind-spot) reports `COMPARE-DIGITS-013`. Nine small models compared two handwritten digits from the difference of their images, with every pair shown in both orders. Over ten starts, one bias-free hidden layer of ReLU, SiLU or GELU units had a median test log loss between 0.429 and 0.430. Logistic regression had 0.427. Biases, a second layer, tanh or a gate brought it to between 0.182 and 0.227. The proof predicts the tie. The size of the gains belongs to this dataset. The [script and all ninety fits](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/comparison) are in the repository.

<a id="section-what-remains-readable-after-a-model-changes"></a>

## What remains readable after a model changes?

| Record | Design and result | Limit |
|---|---|---|
| `READ-DIGITS-009` | Ten runs on one digit split. After full adaptation the adapted model’s own digit score was 36.35% and a refit reached 78.64%, against 97.82% originally. A frozen-trunk refit also reached 97.82%. That is a sanity check, because the frozen layer never changed. | The 80% recovery prediction for full adaptation failed. Grouping the original probabilities won on parity. |
| `READ-PAIR-010` | For two pairs of fitted linear corrections, a shared width of 32 gave worst relative squared errors of 1.55024% and 0.00314%. | Isotropic inputs and a matrix calculation. No language task was scored. |

[Inspect the digit experiment](#figure-readers) and [the two-reader calculation](RESEARCH_COMPANION.md#theorem-18-3). The [reproduction scripts and per-seed results](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs) are in the book repository.

<a id="section-which-predictions-changed-after-rounding"></a>

## Which predictions changed after rounding?

The [Chapter 17 comparison](#section-the-answers-we-gained-and-lost) used Qwen3-4B, 32,768 calibration tokens, 100,000 scored positions across five domains, WikiText-103 test perplexity and 500 MMLU-Pro questions. Rows 1 through 4 compare the Gnomon encoder with stock llama.cpp at identical serialized byte counts. Row 5 compares a new allocation with uniform `Gnomon v2.1 IQ2_XS` at the same byte count. The last three rows have different file sizes.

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

Row 5 is mixed. Token KL and its tail favor the uniform encoder. Perplexity favors the allocator, at 18.40 against 19.38. In the two KL columns a minus sign means worse. In the perplexity column it means better. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) confirm all three.

Which two rows missed the study’s decision criteria? Check the changes in correct answers. One net answer on this test is 0.2 percentage points.

| Row | Accuracy, ours and theirs | Gains / losses | Change, points | Two-sided $p$ | Mean margin change in nats | Recorded decision |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 14.6%, 10.2% | 43 / 21 | +4.4 [1.1, 7.3] | 0.0081 | +7.18 | Pass |
| 2 | 16.4%, 9.8% | 49 / 16 | +6.6 [3.4, 9.2] | 0.00005 | +5.30 | Pass |
| 3 | 26.0%, 22.2% | 25 / 6 | +3.8 [1.6, 5.3] | 0.0009 | +0.75 | Pass |
| 4 | 21.4%, 25.0% | 30 / 48 | −3.6 [−7.0, 0.1] | 0.054 | −1.17 | Fail |
| 5 | 15.2%, 16.4% | 41 / 47 | −1.2 [−5.0, 2.7] | 0.59 | −4.15 | Fail |
| 6 | 14.6%, 11.4% | 55 / 39 | +3.2 [−0.8, 7.0] | 0.12 | +10.73 | Pass |
| 7 | 21.4%, 20.2% | 29 / 23 | +1.2 [−1.8, 4.1] | 0.49 | +0.71 | Pass |
| 8 | 26.0%, 25.0% | 18 / 13 | +1.0 [−1.4, 3.2] | 0.47 | +0.52 | Pass |

The intervals and $p$ values come from an exact sign test on the changed answers. We [added them](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) after the study. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/README.md) give right or wrong for every question, and the rule behind each decision. [Chapter 17](#section-the-answers-we-gained-and-lost) lists its limits. The scoring program never tested peak memory. Rows 6 to 8 passed, and their intervals allow no change or a small loss.

Guessing scores a little over 10% on this benchmark. The comparators in rows 1, 2 and 6 were no better than that. The scorer read answer letters from the 64 likeliest tokens and gave a missing letter −30 nats. Do not compare these accuracies with an ordinary MMLU-Pro leaderboard. The [scoring audit](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/mmlu-scoring-audit.md) explains why.

[Compare rows 4 and 5](#section-n1-a-lower-loss-and-fewer-correct-answers). Both lost answers. Only row 5 increased mean KL.

<a id="section-which-change-repaired-the-keys"></a>

## Which change repaired the keys?

[Chapter 17](#section-which-change-helped) reports `Q-SINK-KEYS-006`. Six files of equal size differed only in their 36 key projections. At a damping of 0.05, neither change gave a KL of 0.66402 on `V`. The start and prefix mixture alone gave 0.47247, shrinkage alone 0.54361 and both together 0.46996. The stock file gave 0.55493. On 13 further texts the same rows gave 0.78596, 0.52203, 0.62186, 0.52080 and 0.62780.

The mixture helped on every text. Shrinkage added nothing we could measure once the mixture was in place. The mixture changes the weight on position zero, the weight on positions 1 through 3 and the number of fresh contexts together, so the test cannot credit position zero alone. It used no reserved text and no test questions. [Recount it from the KL of each text](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/evidence/2026-12-31-ch17-keys).

<a id="section-a-control-that-guessed-among-nine-digits"></a>

## A control that guessed among nine digits

[Chapter 18](#section-a-test-on-five-registers) reports `LOOP-018A`. On the five-register task the recurrent model `G3` scored 21.1%, 23.4% and 21.1%. The control `B3` scored 15.2%, 12.1% and 9.8%. Each split has 256 questions. The reported $p$ values of 0.0314, $7.69\times10^{-5}$ and $1.92\times10^{-5}$ were one-sided.

The mean loss of `B3` was 2.185, 2.206 and 2.198 nats. An even guess among nine digits costs $\ln9\approx2.197$ and scores 11.1%. Guessing among the five digits in the question scores 20%. A guesser who sees which registers are swapped and ignores the order would expect [28.6%, 25.9% and 28.4%](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/order-blind-baseline.md). Neither model reached those levels. The comparison shows a weak control. It gives no evidence that `G3` follows the swaps. The [saved results](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/evidence/2026-12-31-ch17-ch18-review/chapter18-extract.json) hold totals and paired counts. The individual answers were not saved.

<a id="section-two-passes-at-the-same-file-size"></a>

## Two passes at the same file size

We withdrew the model comparison `LOOP-PQ4-27B-006` from the results in this edition. The settings in our surviving record cannot be reconstructed. [Lab G](RESEARCH_COMPANION.md#lab-g) checks the 17-weight example, including the bytes occupied by its indices. It makes no measurement of language-model accuracy.

<a id="section-what-can-we-keep-in-a-smaller-cache"></a>

## What can we keep in a smaller cache?

**`KV-EB-VFREEZE-007`.** The [WikiText-103 table](#section-what-we-lost-on-the-test-questions) reports three middle-region compression ratios on Qwen3-4B. At 4×, 8× and 16×, the combined fit gave perplexities 11.3444, 11.5235 and 12.0751. It beat PA-AM on 23, 24 and 21 of 24 documents. The last count drops to 13 when the control also freezes the stored values.

The two-sided paired Wilcoxon tests use 24 document losses. A baseline check recorded an absolute difference of 0.002723 nats, above the planned tolerance of 0.001 and below the implemented tolerance of 0.01. The combined method used another injection path. These panels had already been inspected.

**`KV-QUALITY-007b`.** Full attention answered 121 of 179 questions correctly. At 10× with passage queries, the project’s PG2 run answered 63 correctly, TopK-RMS 100, PA-AM 103 and the combined method 106. With recent queries the counts were 75, 94, 96 and 91. The 20 records contain only 12 distinct articles. The PG2 run is a failed reproduction and a poor baseline. On Pythia-160M at 4× it reached a perplexity of 228.9 million, where keeping the most recent slots gave 29.00. The reported question-level test for PA-AM against PG2 with passage queries ($p=4.71\times10^{-6}$) therefore says little. Against TopK-RMS the combined method’s differences were +6, +6, −3 and +3 correct answers out of 179. The [95% intervals](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/recount) all include zero, and the widest run from −22 to 24.

**`KV-HYBRID-CUT-008`.** At cut 24 in the FP32 core of the hybrid Qwen3.8-27B model, the single-pass attributions to recurrent and cache paths were 83.9% and 16.1% in `M_9`. In `M_8` they were 78.3% and 21.5%. The recurrent path had the larger share on 20 and 22 of 24 blocks, respectively. With the cache frozen in pass two of `M_9`, the shares were 99.99% and 0.00%. Across three passes the cost was 0.00247 nats. [Chapter 20](#chapter-20) gives the scoring window and the limits of this intervention.

<a id="section-a-finite-message-in-a-frozen-decoder"></a>

## A finite message in a frozen decoder

[Chapter 14](RESEARCH_COMPANION.md#section-an-intermediate-letter-in-a-decoder) reports `DECODER-MESSAGE-011`. The native swap failed the planned transfer test (40/256). A supervised attention head with marked spans solved 256/256, tying exact table lookup. The separate-chat baseline solved 177/256. Reversing the sentences exposed a separate failure. The [run notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge) include that failure, the example-based repair, controls and intervals.

<a id="section-when-both-letters-are-right-and-the-comparison-is-wrong"></a>

## When both letters are right and the comparison is wrong

[Chapter 14](RESEARCH_COMPANION.md#section-can-we-change-one-fact) reports `TWO-BOXES-012`. The selected edit passed 80 of 80 held-out interventions with a matched second letter and 0 of 288 with a conflicting second letter. Of 16 conflict cases tested over all 128 whole-position subsets, eight had no successful subset. [Try the recorded edits](../docs/labs/two-boxes.html) or [recheck the data](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). The claim concerns restricted first-token choices on one template.

<a id="section-the-letter-and-its-spelling"></a>

## The letter and its spelling

[Chapter 14](RESEARCH_COMPANION.md#section-the-letter-and-its-spelling) reports `ROLE-014E`. On 512 new prompts, recomputing coordinate 138 with the other 65 at recipient values under suppression took exact first-token hits from 5 to 401. After trimming spaces they went from 459 to 401. The [drawer lab](../docs/labs/feature-role.html) and [technical account](../docs/feature-roles.html) separate this sample from the swap and recovery tests.

<a id="section-two-answers-from-the-same-cache"></a>

## Two answers from the same cache

[Chapter 18](RESEARCH_COMPANION.md#section-the-information-needed-before-the-sign) reports `SIGN-018B`. On the fresh addition families, borrowed values produced both target answers in 105/144 cases, compared with 41/144 for a joint key and value edit. The second expression was supplied. [Inspect the original pairs and the scoring rule](../docs/records.html#glimmer-before-the-sign).

<a id="section-can-two-writes-cancel"></a>

## Can two writes cancel?

[Chapter 18](RESEARCH_COMPANION.md#section-a-measurement-at-every-position) reports `LOOP-018C`. For Ouro-1.4B on 16 versus 25, the final position's contribution on pass one was −0.01507. The full pass gave +0.04350. In a separate finite comparison on 32 fitting pairs the sum of the worst full-loss changes was about +74.4 millionths of a nat per view. Holding the answer key fixed through all four runs gave −609.9. The [record](../docs/records.html#ouro-in-four-passes) distinguishes the local derivative, the finite changes and the normalized-exit resets.

<a id="section-how-good-was-the-last-pass-alone"></a>

## How good was the last pass alone?

[Chapter 18](RESEARCH_COMPANION.md#section-can-the-last-pass-do-the-job-alone) reports `LOOP-018D`. The [continuous bound](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) covers every last strength on 8,448 stored inputs. The comparison on 64 two-digit pairs used eight related views per pair. The last-only mixture, switch and aligned clean average made 434, 453 and 512 correct A/B choices respectively. The comparison is retrospective. It does not test a general ability to improve on new questions.

<a id="section-can-the-common-prediction-change-its-mind"></a>

## Can the common prediction change its mind?

[Chapter 18](RESEARCH_COMPANION.md#section-when-can-a-different-choice-win) reports `LOOP-018E`. On 64 of 64 main pairs the larger geometric mean of the two aligned clean probabilities exceeded one half. On 7 of 32 fitting pairs both geometric means were below one half. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/common_choice.py) uses the unedited margins. It tests feasibility without labels. It checks correctness separately.

<a id="section-what-if-a-and-b-lose-probability-together"></a>

## What if A and B lose probability together?

[Figure 18.5](RESEARCH_COMPANION.md#figure-mass_room) reports `LOOP-018F`. On 64 stored groups of eight views, suppose each view retains the same fraction of its A/B mass. At 100%, 99%, 95% and 90%, respectively 64, 38, one and zero groups admit a common conditional prediction protecting both mean losses on either answer. The lone pair at 95% is 25 versus 36. The [interval calculation](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/mass_room.py) checks 101 retention settings on all 160 groups. These are hypothetical changes to probabilities, with no additional model executions.
