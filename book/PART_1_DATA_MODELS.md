# Part I · When Your Data Contains an Answer Your Model Cannot See

A bank keeps the amount of each purchase and the risk rating of each merchant. It can lose the link between them in one line of SQL. Which questions can the bank still answer, and how much must it keep to answer the rest?

---

## Chapter 1 · Where Information First Disappears
### *Fibers, exact recovery and the first-loss breakpoint*

[Sources and contributions](#sources-and-contributions-for-chapter-1)

A customer made two purchases this week, spent \$1,010 in all and paid a high-risk merchant once. The bank reviews any account with at least \$500 in high-risk spending. Should it review this one?

Try to write down two histories that fit the report and give opposite answers.

<!-- FIG:fig01_fibers -->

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

#### Fibers and determinacy

Let $\mathcal A$ be the set of admissible states. A state might be the two amounts above or an entire transaction history. The measurement $M:\mathcal A\to\mathcal Y$ produces a report. The target $T:\mathcal A\to\mathcal Z$ gives the answer we want.

The **fiber** over report $y$ consists of all states that could have produced it.
$$M^{-1}(y)=\{x\in\mathcal A:M(x)=y\}.$$
If purchases must be positive whole numbers of dollars, our fiber consists of 1,009 points on the line, one for each $h=1,\ldots,1009$. A constraint on the purchases can shorten that list.

**How many bits would you add?** For this report, an auditor who wants the exact value of $h$ needs to distinguish all 1,009 possibilities. A fixed-width field takes at least ten bits since $2^9<1009\le 2^{10}$. Storing $h$ in binary works. If the bank only asks whether $h\ge 500$, a single bit works. We need that bit because both answers occur on the line.

Write $E_M$ for the set of pairs $(x,x')$ with equal measurements and $E_T$ for the pairs with equal targets. Treating the members of each nonempty fiber as one object gives the **quotient** $\mathcal A/E_M$. There is one such object per report that can actually occur. The question of **determinacy** is whether each of these objects has a single answer. This is the question [Nash, Segoufin and Vianu](https://www.di.ens.fr/~segoufin/Papers/Mypapers/views.pdf#page=1) ask about a database view and a query. The second part below uses two possible answers to bound the [radius of information](https://arxiv.org/pdf/math/9201269v1#page=8).

> **Badges:** `[PROVED]`

> **Theorem 1.1 (Exact recovery and an error bound).** Suppose $\mathcal Z$ is nonempty.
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

<!-- PROOF_START: Find the best point in the plane -->
Let $v_1,v_2,v_3$ be the three vertices. Their sum is zero and each has length one. Expand the squared distances from a prediction $u$ and average them. The three cross terms cancel.
$$\tfrac13\sum_{i=1}^3\|u-v_i\|^2=1+\|u\|^2.$$
At least one squared distance is at least 1. Predicting the center makes all three distances 1. The best worst-case error is therefore $1$, larger than the bound from any pair. The same triangle appears in [Figure 7.3](https://localsymmetry.github.io/hidden-information-book/ch07.html#fig-geometry).
<!-- PROOF_END -->

**What if two reports are merely close?** Suppose the reports are $\delta$ apart and the answers are $\Delta$ apart. If a decoder is $K$-Lipschitz, its two predictions are at most $K\delta$ apart. By the triangle inequality the errors at the two ends must cover the remaining distance. The larger error is at least
$$\tfrac12\max\{0,\Delta-K\delta\}.$$
With exact readings and no restriction on the decoder, even a tiny nonzero gap can be enough. [Theorem 6.1](https://localsymmetry.github.io/hidden-information-book/ch06.html#theorem-6-1) works out the price of measurement error in a linear model.

#### What should the river gauge keep?

Return to the gauge in the preface. Put the noon reading $x$ on the horizontal axis and the dusk reading $y$ on the vertical axis. Both can take any value from 0 to 8 feet. Monday is the point $(2,6)$.

Suppose the gauge keeps the mean $m=(x+y)/2$. Sketch the days with the same report as Monday. Now imagine it also records whether the water rose. How much of your sketch can you erase?

In the table, **change** means $y-x$ and **high** means the maximum of the two readings. The last row keeps $m$ and the weighted mean $w=(x+3y)/4$.

<!-- FIG:river_table -->

The two lines in the last row meet at one point. Given $m$ and $w$, how do you find the coordinates of that point?

<!-- PROOF_START: Recover the readings and check the other five rows -->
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
<!-- PROOF_END -->

The open circle at $(4,4)$ matters. That day has the right mean, but the two readings were equal. What if the extra bit recorded whether the dusk reading was *at least* as high as the noon reading? Which row of the drawing would you change?

<!-- PROOF_START: Move one endpoint -->
Include $(4,4)$ in the upper half of the line $x+y=8$ when the extra bit records $y\ge x$. With the original bit, that point belongs to the same group as $(6,2)$. The new question has opposite answers on those two days.
<!-- PROOF_END -->

#### A test using the nullspace

For linear measurements $M(x)=Ax$ and linear targets $T(x)=Bx$, subtract one state from the other. Equal reports mean $A(x-x')=0$. Recovery requires $B(x-x')=0$ for all such differences. With $\mathcal A-\mathcal A=\{x-x':x,x'\in\mathcal A\}$ the test is
$$(\mathcal A-\mathcal A)\cap\ker A\ \subseteq\ \ker B.$$
On the full vector space this reduces to $\ker A\subseteq\ker B$. For the bank, $A=(1,1)$ misses every multiple of $(1,-1)^\top$. The average $B=(1/2,1/2)$ also vanishes on that direction. High-risk spending $B=(1,0)$ changes along it.

What if a contract requires $s=10$ for every admissible transaction pair? Does the total now determine $h$? What happened to the nullspace?

<!-- PROOF_START: Check the allowed differences -->
The decoder is $h=M(h,s)-10$. The matrix $A$ still has the same nullspace. Every admissible difference now has the form $(u,0)$ and the only such vector in $\ker A$ is zero. Checking $\ker A$ alone would have ruled out a valid decoder.
<!-- PROOF_END -->

#### At what stage did the answer disappear?

A pipeline applies a sequence of operations $M_1,\ldots,M_L$. Let $F_i=M_i\circ\cdots\circ M_1$ be the full computation up to stage $i$ and let $F_0$ be the identity. If each operation receives only the preceding output, then
$$E_{F_0}\subseteq E_{F_1}\subseteq\cdots\subseteq E_{F_L}.$$
Each inclusion follows by applying the same deterministic operation to equal inputs. The next result uses this elementary observation to locate the first damaging operation.

> **Badges:** `[PROVED]`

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

## Chapter 2 · When Tables Lie Without Containing a Single Wrong Number
### *Join fanout, missing values and transportation cycles*

[Sources and contributions](#sources-and-contributions-for-chapter-2)

Customer 107 placed three orders of \$100 each and filed four support tickets. Before running the query, predict the revenue and ticket count it will report. Assume one row per order, one row per ticket and a non-null ID for each ticket.

```sql
SELECT o.customer_id, SUM(o.revenue) AS rev, COUNT(t.ticket_id) AS tickets
FROM orders o
LEFT JOIN support_tickets t ON o.customer_id = t.customer_id
GROUP BY o.customer_id;
```

The join pairs each order with all four tickets. That makes 12 rows, so the query reports \$1,200 and 12 tickets. This repetition of rows is **join fanout**. A customer ID identifies a customer. It can occur many times on both sides of this join.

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

#### Three ways to get a zero

Suppose instead that we look up a merchant’s risk score. An unmatched purchase, a merchant with an unknown score and a merchant with score zero all produce zero under [`COALESCE(score, 0)`](https://www.postgresql.org/docs/18/functions-conditional.html#FUNCTIONS-COALESCE-NVL-IFNULL). Before filling in the zeros, use a non-null key from the merchant table to flag a match. Set a second flag only when a matched merchant has an unknown score.

| Row | Score | Match | Missing | Filled |
|---|---|---:|---:|---:|
| Absent | `NULL` | 0 | 0 | 0 |
| Present | `NULL` | 1 | 1 | 0 |
| Present | 0 | 1 | 0 | 0 |

The first flag separates the first two cases. The second separates the last two. A single binary flag cannot distinguish all three when the filled score agrees. Two bits suffice, or use a single category with three values. Problem 1.4 asks for the SQL expressions.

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

<!-- EXPLORE:cycles -->

The additive sum counts each row weight ten times and each column weight ten times. It must be $10(100+1)+10(100+1)=2020$, however the links are paired.

#### Which queries can we answer from the margins?

A linear query on an $I\times J$ table assigns a weight $C_{ij}$ to every cell and returns $\langle C,X\rangle=\sum_{i,j}C_{ij}X_{ij}$. Let $r_i$ and $c_j$ be the row and column sums. When $C_{ij}=\alpha_i+\beta_j$ the answer follows directly.
$$\langle C,X\rangle=\sum_i\alpha_i r_i+\sum_j\beta_j c_j.$$

For a general weight matrix there are two questions. Is the answer already determined on the allowed tables? If we can save extra weighted sums of the form $a^\top Xb$ before discarding the table, how many do we need? The answer to the second question depends on which tables are possible.

For counts we use the moves studied by [Diaconis and Sturmfels](https://www.math.ucdavis.edu/~deloera/MISC/LA-BIBLIO/trunk/Diaconis/Diaconis8.pdf#page=16). For real tables we separate row and column effects from the interaction, as in [Gollob’s model](https://doi.org/10.1007/bf02289676). Only the interaction can cost us another measurement.

We will use a matrix that subtracts the mean of a vector from each of its entries. With $I_m$ the identity and $\mathbf1_m$ the vector of $m$ ones, this centering matrix is
$$P_m=I_m-\tfrac1m\mathbf1_m\mathbf1_m^\top.$$

> **Badges:** `[PROVED]`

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

<!-- PROOF_START: Find the longer cycle -->
Any two rows have just one allowed column in common. There are no allowed rectangles. Yet we can place the three ones at $(1,2),(2,3),(3,1)$ or at $(1,3),(2,1),(3,2)$. Their difference has six alternating entries and changes $X_{12}$ by one. Testing only rectangles would miss this pair.
<!-- PROOF_END -->

#### Counting extra measurements by double centering

For each cell of $C$, subtract its row mean and its column mean, then add the grand mean once. In matrix form this **double centering** gives $C_0=P_I C P_J$. The weights we removed have the form $\alpha_i+\beta_j$, so the margins give their contribution. For the product query $C=ab^\top$ the remaining weights are
$$C_0=(P_Ia)(P_Jb)^\top.$$
The rank is one if both weight vectors vary, zero if either is constant.

*Proof of the real-table claim.* A rank-$r$ matrix is a sum of $r$ outer products. Factor $C_0=\sum_{k=1}^r a_k b_k^\top$. Measure each $a_k^\top X b_k$, add the results and include the known additive part. This proves sufficiency.

For necessity, list the entries of $X$ as a vector. Each retained measurement, including each margin, is one row of a linear map. By Theorem 1.1, the vector of query weights must be perpendicular to the nullspace of that map. It therefore lies in the row space, even if the decoder may be nonlinear. Write the rows as matrices again. Double centering sends all margin weights to zero and each extra weight $ab^\top$ to a matrix of rank at most one. A sum of $k$ such matrices has rank at most $k$. Thus $k\ge r$. $\square$

#### A finite table can cost less

Take $C=I_3$. The query is the diagonal sum, and $P_3 I_3 P_3=P_3$ has rank two. For unrestricted real tables we need two additional measurements. Now restrict $X$ to the six permutation matrices, with one 1 in each row and column and all other entries zero. One measurement can identify the *whole* table.
$$s=(1,3,9)\,X\,(0,1,2)^\top.$$
Each row selects a digit, and the three digits of $s$ in base three tell us which column each row selected. For example, $s=7=1+3\cdot2+9\cdot0$ places the ones in columns 2, 3 and 1, respectively. The diagonal sum is zero. The margins alone cannot distinguish this table from the identity, whose diagonal sum is three. The one-measurement solution uses discrete inputs and enough precision to read each digit.

A schema constraint can even make an extra measurement unnecessary. Suppose two named rows have nonnegative integer values $y_1,y_2$ with sum 2. A **functional dependency** from group ID to value forces $y_1=y_2$ within the group. Of $(0,2),(1,1),(2,0)$, only $(1,1)$ remains. We still needed the total to learn the common value.

#### Numerical rank and the choice of tolerance

Compute the centered rank for a sum and a product of the same two attributes.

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

#### Can one bias per key work for every query?

The same four-cell test has an application to [attention in Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html). Put queries in rows and keys in columns. Suppose we want to change the scores in each row by the amounts in a matrix $D$. Can we get the desired attention weights by storing just one adjustment per column? Compare
$$D=\begin{pmatrix}1&2\\3&4\end{pmatrix},\qquad D'=\begin{pmatrix}1&2\\3&8\end{pmatrix}.$$
The row differences between columns are 1 and 1 in the first table, 1 and 5 in the second.

<!-- PROOF_START: Check the ratios of attention weights -->
Assume every query sees every key and the scores $S_{ij}$ are finite. The softmax rule assigns each key a positive weight proportional to the exponential of its score. In row $i$ the ratio of weights for keys $j,k$ after the desired change is
$$\frac{p_{ij}}{p_{ik}}=\exp(S_{ij}-S_{ik}+D_{ij}-D_{ik}).$$
With fixed column adjustments $\beta_j$ the last difference becomes $\beta_j-\beta_k$. Equality of all the ratios determines the weights because each row sums to one. For each $i$, $D_{ij}-\beta_j$ must be constant in $j$. Call this constant $\alpha_i$. We get $D_{ij}=\alpha_i+\beta_j$, or equivalently $P_I D P_J=0$ by Problem 1.2.

For $D$ use column adjustments $(0,1)$. The unused row constants 1 and 3 cancel in the normalization. For $D'$ the second key would need a relative adjustment of 1 in one row and 5 in the other. A single bias cannot supply both. This test asks for equality of the weights. Different weights can still produce the same weighted average if, for instance, all the values are equal.
<!-- PROOF_END -->

#### A consistency check on the margins

In the restaurant example in the [glossary](https://localsymmetry.github.io/hidden-information-book/guide02.html#margin) there are several ways to assign payments to meals. In other problems there may be none. Suppose three reports on fair binary variables say that $A=B$, $B=C$ and $C\ne A$ each hold with probability one. Every report gives the same fair marginal for each variable it shares with another. The first two equalities force $A=C$, contradicting the third. This is the extension problem studied by Vorob’ev.

Even a complete table of who bought what may omit *when* each purchase occurred. Moving a withdrawal from Tuesday to Monday can change a customer’s balance at the end of Monday and leave every weekly total intact.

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

## Chapter 3 · Why Timing Is Information
### *Order, pooling and prediction under a shift*

[Sources and contributions](#sources-and-contributions-for-chapter-3)

An account starts at zero. A customer deposits \$5,000 on Monday and withdraws \$4,500 on Tuesday. Reverse the dates and the customer overdraws the account. Reverse the order of the rows in the file, leaving the dates attached, and nothing changes.

Which changes should a model notice? On a bank statement the date can decide the answer. In a question like “Where is Lima?” the first word is a clue to the kind of answer we need. If a user begins with “please,” we would still like the model to recognize a question about a place.

#### How much does one extra word matter?

> **Badges:** `[EMPIRICAL]`

We compared two classifiers trained on the same 2,048 examples from [Li and Roth’s TREC question classification task](https://aclanthology.org/C02-1150/). One used a *bag of words*, counting occurrences of each known word. The other kept separate counts for the first, second and third positions, then pooled all later positions in a fourth bin. We divided the counts by the square root of the question length and fitted a ridge classifier in each case. Adding “please” shifts the positions and changes the length. It can also add a word to the counts.

On the 500 original questions, the position model alone was right 23 times and the bag of words alone was right 20 times. That gives the position model three extra correct answers, 424 against 421. What would you expect if we added “please” to every test question and kept both classifiers fixed?

<!-- FIG:fig02_sandwich -->

The position model’s accuracy fell from 84.8% to 44.4%. The bag of words fell from 84.2% to 83.8%. Even the smaller change rules out exact invariance. The experiment measures the effect of the entire edit. It cannot tell us how much of the loss came from the change of position alone.

> **Badges:** `[EMPIRICAL]`

We tried related comparisons on two other datasets. For each choice of features, the table counts correct predictions on the same examples before and after the edit.

| Test | Edit | Simpler | More detailed |
|---|---|---:|---:|
| TREC, 500 questions | Add “please” | 421 → 419 | 424 → 222 |
| [Banking77](https://aclanthology.org/2020.nlp4convai-1.5/), 3,080 requests | Add “please” | 2,296 → 2,289 | 2,150 → 2,058 |
| [MNIST](https://doi.org/10.1109/5.726791), 1,000 digits | Shift right one pixel | 927 → 926 | 934 → 925 |

For Banking77 the first 2,048 training examples covered only 17 of 77 intents. The table uses a separate balanced sample of 2,048 with all intents represented. On the original test requests, the position model alone was correct 111 times and the bag of words alone 257 times. The position model thus started $100(257-111)/3080\approx4.74$ percentage points behind.

<!-- PROOF_START: How do we compare two classifiers on the same questions? -->
Count only questions on which one classifier was right and the other wrong. On the original TREC questions there were $23+20=43$ such cases. If the wins are independent and each classifier has an equal chance of winning, the win count $B$ for the position model has a binomial distribution with parameters 43 and $1/2$. A split at least this uneven requires 20 or fewer wins or 23 or more. By symmetry its probability is
$$2\Pr\{B\le20\}\approx0.76.$$
Using 368 cases and the smaller count 111 gives $p=1.85\times10^{-14}$ for the balanced Banking77 run. These two-sided tests compare the classifiers on the original questions. They do not measure the effect of adding “please.” The test splits had been used before, and the comparisons are descriptive and unadjusted.
<!-- PROOF_END -->

For MNIST the features describe patches of two rows by three columns of pixels. Thresholding each pixel gives $2^6=64$ patterns. Within each region of the image the simpler model uses 38 measurements and the full model recovers all 64 pattern frequencies. The edit shifts each image right and fills the new column with zeros. The two models finished just one correct answer apart on that subset.

#### Draw the account as a path

Return to the account. Mark cumulative deposits $D$ on the horizontal axis and cumulative withdrawals $W$ on the vertical axis. Use thousands of dollars. Both histories end at $(5,4.5)$. After a transaction the account is overdrawn if its point lies above the line $W=D$.

Close each path by drawing a straight segment from its endpoint back to the origin. Here the closing segment lies just below the zero-balance line since $4.5<5$. Count counterclockwise area as positive and clockwise area as negative. What changes if both events have the same timestamp and the bank settles them together?

<!-- FIG:order_area -->

Each triangle has area $\tfrac12(5)(4.5)=11.25$ in squared thousands of dollars. The two paths give opposite signs. When both events settle together, the path follows the closing segment in reverse and the area is zero.

The same construction works with any number of timestamps. Sum deposits and withdrawals separately at each distinct time, then sort by time. Write $(a_j,b_j)$ for the two amounts at time $j$ and $(D,W)$ for the cumulative totals just before it. Step $j$ goes from $(D,W)$ to $(D+a_j,W+b_j)$. The triangle formed by these points and the origin has twice its signed area given by
$$\begin{vmatrix} D&W\\ D+a_j&W+b_j \end{vmatrix}=D b_j-W a_j.$$
Adding the triangles cancels their shared edges, with overlapping areas counted by sign. Keep three running numbers, $D,W,R_{\mathrm{ord}}$, initially zero. Add $D b_j-W a_j$ to $R_{\mathrm{ord}}$ *before* adding $a_j$ and $b_j$ to their respective totals. In the opening example a deposit first gives $5\cdot4.5-0\cdot0=22.5$. A withdrawal first gives $-22.5$.

Since $D=\sum_{i<j}a_i$ and $W=\sum_{i<j}b_i$ just before step $j$, expanding each update gives a sum over ordered pairs of times.
$$R_{\mathrm{ord}}=\sum_{i<j}(a_i b_j-b_i a_j).$$
This is the difference of two [second-order signature coordinates](https://www.wias-berlin.de/preprint/2603/wias_preprints_2603.pdf#page=12). It compares deposits before withdrawals with withdrawals before deposits, weighting each pair by the product of its amounts. Reversing time negates the result because every ordered pair trades places. Shuffling the file preserves it because the timestamps stay attached to their events.

**Does the area settle the overdraft question?** Use unit deposits `D` and unit withdrawals `W` on five distinct dates, starting at zero. Compare `D W D W D` with `W D D D W`. Compute the ending balance, $R_{\mathrm{ord}}$ and the lowest balance for each before reading on.

<!-- PROOF_START: Compare the two paths -->
> **Badges:** `[COUNTEREXAMPLE]`

Each history ends at $(3,2)$ and leaves a balance of 1. Both read the same backward as forward, so each statistic must equal its own negative. Hence both have $R_{\mathrm{ord}}=0$. The balances after each event are $(1,0,1,0,1)$ and $(-1,0,1,2,1)$. Only the second account was overdrawn. To recover that answer for every history, keep the smallest balance reached so far as you process the timestamps.
<!-- PROOF_END -->

#### Order after pooling

**Pooling** combines the readings into one summary. A sum of event features $\sum_i\phi(z_i)$ stays fixed under any permutation of the events. Even adding a position vector $p_i$ to each event feature before summing leaves the same problem.
$$\sum_i\big(\phi(z_i)+p_i\big)=\sum_i\phi(z_i)+\sum_i p_i.$$
A positional binding such as $\sum_i i\,\phi(z_i)$ *can* distinguish a swap. With scalar values 2 and 5, the two orders give $2+2\cdot5=12$ and $5+2\cdot2=9$. The multiplication must happen while the position and its value are still paired.

A summary can discard order without losing evidence about a particular parameter. Consider $n$ independent flips of a coin with unknown head probability $p$. Each sequence with $k$ heads has probability $p^k(1-p)^{n-k}$. Given the count, all those sequences are equally likely for every $p$ for which the count is possible. The count is a **sufficient statistic** for $p$. When $0<k<n$ the count leaves the outcome of the first flip uncertain.

#### The mean and the deviations

Consider measurements such as the spread of the readings within an account or the correlation between successive deviations from the mean. How well can a nonlinear predictor estimate a target built from these deviations if we give it only the mean and the number of readings? The same [rotation that separates a normal sample mean from its sample variance](https://ocw.mit.edu/courses/18-443-statistics-for-applications-fall-2006/feeae6a2dbc7f6b055f4ff2216f7f96c_lecture5.pdf#page=3) gives the answer for every square-integrable function of the centered rows.

> **Badges:** `[PROVED]`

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

> **Badges:** `[EMPIRICAL]`

In our `REL-NEURAL-05` experiment the distribution of sequence lengths changed between training and testing. The model fitted after pooling reported mean squared error 2.04254 against the noisy response, near the recorded theoretical minimum of 2.01. The model operating before pooling reported 0.000192 against the clean signal. Both optimizers reached their iteration limits. A direct comparison of the two errors would require the same target.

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

> **Theorem 3.2 (Two fiber inclusions and the cost of a shift).** A representation ignores every designated nuisance and permits exact recovery of the target precisely when
> $$E_N\subseteq E_M\subseteq E_T.$$
> For two fixed predictors $h_0$ and $h_1=h_0+g$ with finite squared risk on a deployment distribution $Q$, let $r_0=Y-h_0$. Then $h_1$ has higher mean squared error exactly when
> $$2\mathbb E_Q[r_0g]<\mathbb E_Q[g^2].$$

*Proof.* The first inclusion expresses invariance. The second is Theorem 1.1. For the risk test, subtract the two squared errors.
$$(r_0-g)^2-r_0^2=g^2-2r_0g.$$
Taking expectations under $Q$ gives the stated condition for the difference to be positive. $\square$

A fitted classifier may ignore changes in its inputs, so a change in the representation alone does not establish a change in the decision. Conversely, adding features to a predictor class that can ignore them cannot worsen its best achievable risk. The comparison above concerns two particular predictors. Problem 1.3 shows how a correction that halves the training-distribution error can raise the error on new data even while it remains positively correlated with the residual. The TREC experiment measures classification accuracy, so the squared-error formula does not quantify that loss.

In the five-event example, the totals and the signed area leave both answers possible. To say how surprising an overdraft would be, we also need the probabilities of those answers. Chapter 4 compares counting alternatives with measuring surprise.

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

## Part I Practice Problems & Worked Solutions
### *Reports, cycles, prediction under a shift and temporal order*

The four problems use the methods of [Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html#sources-and-contributions-for-chapter-1), [Chapter 2](https://localsymmetry.github.io/hidden-information-book/ch02.html#sources-and-contributions-for-chapter-2) and [Chapter 3](https://localsymmetry.github.io/hidden-information-book/ch03.html#sources-and-contributions-for-chapter-3). The numerical examples and worked solutions are Gnomon teaching materials.

<!-- PROBLEM_START: 1.1 | ★ Computation | One report, two risk scores -->
A fraud screening system assigns a risk score to each account. For this exercise the two possible histories and their scores are given below.

| History | High risk | Low risk | Score |
|---|---:|---:|---:|
| $x_A$ | \$1,200 | \$200 | 80 |
| $x_B$ | \$200 | \$1,200 | 20 |

Stage $M_1$ groups purchases by customer and passes only `(n_txns, sum_amount, n_high_risk)` to a fixed standardization step $M_2$. Each scale is positive. A fitted model $M_3$ predicts a score from the standardized features.

**(a)** Compute the reports. Which stage is the first-loss breakpoint?

**(b)** Find the smallest possible worst-case absolute error on these two histories for any decoder. Which prediction attains it?

**(c)** Add one SQL expression to the rollup, using columns `amount` and `risk_tier`. Show how to recover both scores from the revised reports.

<!-- SOLUTION_START: Worked solution to Problem 1.1 -->
**(a)** Both reports are $(2,1400,1)$. Since the raw histories have different scores, $i_*=1$. The fixed scaler and model each receive identical inputs in the two cases.

**(b)** Any decoder must return the same $\hat z$ in both cases. The scores are 60 apart, so Theorem 1.1 gives
$$\max\{|\hat z-80|,|\hat z-20|\}\ge30.$$
A prediction within 30 of both scores must belong to $[50,110]\cap[-10,50]=\{50\}$. The unique choice is 50 and it attains the bound.

**(c)** Compute the amount spent at high-risk merchants.

```sql
SUM(CASE WHEN risk_tier = 'high_risk' THEN amount ELSE 0 END) AS high_risk_amount
```

Return 80 when the new column is 1,200 and 20 when it is 200. This gives zero error on the specified histories. For a larger set of accounts we would need to know how their scores are assigned.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 1.2 | ★★ Proof | The price of changing one cell -->
Let $P_m=I_m-\mathbf1_m\mathbf1_m^\top/m$. Consider the weight matrix
$$C_1=\begin{pmatrix}5&7&10\\8&10&13\\4&6&9\end{pmatrix}.$$
Form $C_2$ by replacing the 9 in the bottom right with 12.

**(a)** For any $I\times J$ matrix $C$, prove $P_I C P_J=0$ if and only if $C_{ij}=\alpha_i+\beta_j$ for some $\alpha,\beta$.

**(b)** Double center $C_1$ and $C_2$. Find the ranks of the resulting matrices and the nonzero singular value of the second one.

**(c)** Give a transportation cycle $\Delta$ with $\langle C_1,\Delta\rangle=0$ and $\langle C_2,\Delta\rangle=3$. Construct two nonnegative count tables with equal margins that illustrate the difference. What one extra measurement would suffice for $C_2$?

<!-- SOLUTION_START: Worked solution to Problem 1.2 -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 1.3 | ★★★ Counterexamples | When a useful correction becomes too large -->
Let $Y=2Z+\eta$, where $Z$ and $\eta$ are independent with mean zero and variance one. On the training distribution $P$ an extra feature is $S=\eta+\xi$, with $\xi$ independent of $(Z,\eta)$ and also centered with variance one.

**(a)** Compare $f_0(Z)=2Z$ with the population least-squares fit $f_1(Z,S)=2Z+\beta S$. Find $\beta$ and both mean squared errors on $P$.

Now keep the fitted coefficients fixed. On the new distribution $Q$, the joint law of $(Z,\eta)$ stays the same but $S=0.2\,\eta+\xi_Q$. Here $\xi_Q$ is centered, independent of $(Z,\eta)$ and has variance 1.96. Compute both errors on $Q$. How can the extra feature hurt if it still correlates positively with $\eta$?

**(b)** A colleague reads Theorem 3.1 and concludes that the sample mean can never reveal anything about deviations from the mean. Test this with independent fair bits $X_1,X_2$. What does their mean tell you about $|X_1-X_2|$? About $X_1-X_2$?

<!-- SOLUTION_START: Worked solution to Problem 1.3 -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 1.4 | ★★★★ Design | Recovering order and missing scores -->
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

<!-- SOLUTION_START: Worked solution to Problem 1.4 -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
