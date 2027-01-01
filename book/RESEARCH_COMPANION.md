<a id="companion"></a>

# Research companion
<a id="section-fourteen-studies-in-measurement-memory-and-repeated-computat"></a>

## Fourteen studies in measurement, memory and repeated computation

Give a decoder two boxes, each containing A. Change the first answer to B. It now reads back **B** and **A**. Ask whether the letters match. It still says **yes**.

That last question is the reason for this volume. A test that looks decisive can leave two explanations alive. The studies below look for an observation that will separate them, or a proof that no permitted observation can.

[Try the box experiment](../docs/labs/two-boxes.html) · [Start with Study 1](#study-1) · [Read the practitioner book](BOOK_HIDDEN_INFORMATION_COMPLETE.md#preface)

<a id="section-research-access-and-funding"></a>

### Research access and funding

**[Open the research compute access directory](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md)**

*Companion resource added 30 December 2026. The directory's prominent last-updated and provider-terms-checked dates are the source of truth for its current status.*

If you are coming back to academia after time away, pursuing research independently or building an open-source project, you belong in this conversation. Start with an experiment you can explain and reproduce. Then choose the resource it actually requires.

| What your experiment needs | Where to look |
|---|---|
| Run your own model or change its weights | [GPU and TPU access](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#hardware-access) |
| Academic or national research computing | [Research allocations](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#research-allocations) |
| Support for an open project | [Open-source and maintainer programs](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#open-source-and-maintainers) |
| Hosted models, coding support or other cloud services | [Hosted inference](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#hosted-inference), [coding tools](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#research-and-coding-tools), [cloud programs](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#cloud-programs) |

A grant can cover the wrong service, and a funded account can have zero GPU quota. Before applying, match the grant to the device and software you need, check eligibility and capacity, and understand the charges, expiry and publication terms. Use the directory's [application template](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#what-to-put-in-a-request) and [award checklist](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md#before-accepting-an-award). Provider rules can change. Consult the current official terms.

No grant yet? [Join us in open source research](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/researcher-guide.md). The researcher guide introduces a paper exercise, laptop replays and a bounded task for an AI agent. A careful counterexample or replication can be a contribution in its own right.

<a id="section-how-to-read-the-studies"></a>

### How to read the studies

This compendium is the second volume of *Hidden Information*. Start with any of its four parts. Each study opens with a problem and links back to a chapter. For a first visit to a topic, use the chapter link. To follow a result from a paper or lab, use the [theorem index](BOOK_HIDDEN_INFORMATION_COMPLETE.md#theorems). Both volumes use the same numbers. For example, Study 10 contains Theorem 15.17 because its starting point is Chapter 15.

<a id="section-i-measurements-under-noise"></a>

### I · Measurements under noise

[Chapter 6](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-6) prices an error in one answer. The next step calls for subspace dimensions, conditional Gaussian laws and tail integrals.

| Study | What to look for |
|---|---|
| [1. Sensor budgets for overlapping families](#study-1) | A fifth row can leave the squared error infinite. Identify the family that has to supply a sixth. |

<a id="section-ii-evidence-for-a-hidden-signal"></a>

### II · Evidence for a hidden signal

[Chapter 14](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-14) distinguishes a change in what the model reports from a loss of information. We use conditional probability, KL divergence, finite counting and controlled interventions.

| Study | What to look for |
|---|---|
| [2. Evidence for a change of prediction](#study-2) | Choose the sampling unit, then find the cheapest change in a ranking. |
| [3. A message that travels between prompts](#study-3) | Move an intermediate answer to another lookup table. Follow the two boxes through every edit. |
| [4. Neurons and the answers they change](#study-4) | Compare replaying a recording with letting the rest of the network respond. |

<a id="section-iii-what-a-task-forces-a-network-to-store"></a>

### III · What a task forces a network to store

[Chapter 15](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-15) changes coordinates without changing the answer. Studies 5–8 use matrix order, tensor products, Boolean polynomials and linear estimation. Studies 9–10 also use continuity, invariance of domain and Borsuk–Ulam. The finite examples stand on their own.

| Study | What to look for |
|---|---|
| [5. Two readers and a shared bank](#study-5) | Distinguish how many coordinates you need from how large they must be. |
| [6. A change that leaves the other answer alone](#study-6) | Look for independent edits on a tree and on a loop. |
| [7. The cost of keeping a bit editable](#study-7) | Change the allowed readout and count the stored features again. |
| [8. Noise through a stack or a tree](#study-8) | Reorder operations that agree on clean data. Find the first error that separates them. |
| [9. Commands that force a shared path](#study-9) | A third command rules out one of two machines. |
| [10. Two reads and a late sign](#study-10) | Count the cells a sum or difference can require before the sign is known. |

<a id="section-iv-repeated-computation"></a>

### IV · Repeated computation

[Chapter 18](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-18) works through one stored error, a toy model of when to stop and two tests of a loop. These studies use projections, Jacobians, log odds and convexity. The last two follow the same four passes through a transformer.

| Study | What to look for |
|---|---|
| [11. One set of indices for two passes](#study-11) | Fit 17 weights with 16 indices and find out when two readers can share a channel. |
| [12. The sign arrives late](#study-12) | Supply a value from another calculation, then take it away. |
| [13. One answer key across four passes](#study-13) | Follow the effects of 72 writes. Reset the displayed probabilities and watch what survives. |
| [14. The last write and the winning answer](#study-14) | Price a change of winner and compare it with averaging eight unedited margins. |

<a id="section-working-with-the-evidence"></a>

### Working with the evidence

For a theorem, compare its assumptions with the problem you have in mind. For an experiment, start with the [run records](../docs/records.html) and check the sample size and the comparison. For a first project, use [Gnomon’s guide to research on ordinary hardware](https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/consumer-compute-guide.md). In [the feature study](../docs/feature-roles.html), try to predict which edits will still work when the model runs again.

Astra and Gemini Neon worked with the mathematician who built Gnomon. That person carried out all six reviews of the starting edition. The [source guide](BOOK_HIDDEN_INFORMATION_COMPLETE.md#sources) gives credit for earlier mathematics, and the [comparison notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/attribution) give dated statements and independent calculations.

*Hidden Information · LocalSymmetry / Gnomon Research Series · Second edition*

*29 December 2026 · Codex added links to the researcher guide and experiments in this introduction.*

[Who made this book](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-who-made-this-book) · [How we checked the sources](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-method-and-limits)

---

<a id="study-1"></a>

# Study 1 · Sensor budgets for overlapping families
<a id="section-gaussian-measurements-erasures-and-the-cost-of-a-single-targ"></a>

## Gaussian measurements, erasures and the cost of a single target

A small singular value can make one estimate unusable while a second stays accurate. Suppose the problem is to order more sensors. The choice of target can change which order you place.

Start with [Chapter 6](BOOK_HIDDEN_INFORMATION_COMPLETE.md#theorem-6-1). A sensor is a row of $A$, with noise measured in Euclidean norm. The state is $x\in\mathbb R^m$. For a scalar answer $\ell^\top x$ let $\kappa(A,\ell)$ be the minimum length of $u$ such that $A^\top u=\ell$, or infinity if no such $u$ exists. We order the rows before seeing their coefficients.

The threshold for independent standard normal entries was $p<n-m+1$ for a finite $p$th moment of amplification. Now suppose the rows have different fields of view. The proof uses dimensions of subspace sums, conditional Gaussian densities and integration of a tail probability.

<a id="section-sensors-with-different-fields-of-view"></a>

#### Sensors with different fields of view

One family of sensors can measure any combination of $x_1,x_2$. Another can measure any combination of $x_2,x_3$. Suppose all rows are independent Gaussian draws with positive variance in every direction of their allowed planes. Five readings leave two extra rows for three unknowns. Can they give a finite mean squared amplification for every direction?

Imagine assigning two rows to the first family and three to the second. If $x_2$ and $x_3$ were known, only those first two rows would say anything about $x_1$. For standard normal coefficients, that is a one-dimensional problem with just one surplus row. Even with this extra knowledge, its expected squared amplification is infinite. Reversing the allocation gives the same problem for $x_3$. We need at least three rows on each side.

[Sarkar, Khare and Srivastava, Theorem 2.2](https://arxiv.org/pdf/2602.21487v2#page=9), bound inverse moments for a matrix of independent standard normal entries. Here a whole family can have zero variance in a direction that another family measures.

For the general calculation, let $J$ index the $k$ families. Family $j$ supplies $b_j$ independent Gaussian rows in a fixed subspace $W_j$ of $\mathbb R^m$. Each row has full support in its subspace, the families are independent, and together the subspaces span $\mathbb R^m$. Write
$$W(S)=\sum_{j\in S}W_j,\qquad d(S)=\dim W(S),\qquad b(S)=\sum_{j\in S}b_j.$$
A **cut** separates a set $T$ of families from the rest. Its private dimension
$$c(T)=m-d(J\setminus T)$$
counts independent directions invisible to every measurement outside $T$. In the two-plane example each singleton cut has private dimension 1 and the full set has private dimension 3.

Allow up to $s$ known erasures. Write $A_{-D}$ for the matrix remaining after deleting the rows in $D$. The greatest amplification over unit targets and allowed erasures is
$$K_s(A)=\max_{|D|\le s}\frac1{\sigma_{\min}(A_{-D})},$$
with value $+\infty$ if any surviving matrix lacks full column rank.

> **The Gaussian family rule (`U.5`).** For $p>0$,
> $$\mathbb E[K_s^p]<\infty\quad\Longleftrightarrow\quad b(T)\ge c(T)+s+\lfloor p\rfloor\quad\text{for every }T\text{ with }c(T)>0.$$
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-reports-and-measurements)

With $p=0$ we use the right side for almost-sure recovery after erasures. In the two-plane example $p=2$ and $s=0$ impose lower bounds of three rows per family and five from the full cut. Three in each family satisfy all the inequalities. The proof below covers overlapping families as well as separate blocks.

**Why skip cuts with $c(T)=0$?** Suppose both families measure the same scalar. With one erasure, three independent standard Gaussian rows give finite mean amplification. Every surviving pair has this property, so the maximum over the three pairs does too. Two rows would leave a single Gaussian after an erasure, with infinite mean reciprocal magnitude. Charging each singleton for protection would demand four rows, even though neither family measures anything private.

<a id="section-five-extra-rows"></a>

#### Five extra rows

In our `even30.json` example, five families together measure 26 dimensions. Each family has two private dimensions. Start with six rows per family. Erasing four readings from any one family leaves just two for its private directions.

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

<a id="section-the-minimum-budget"></a>

#### The minimum budget

If every family has a positive private dimension, the minimum total row budget is given by the [upper Dilworth truncation](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf#page=35)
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

<a id="section-a-single-target"></a>

#### A single target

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

<a id="section-checks-on-a-random-combination"></a>

#### Checks on a random combination

The rest of this study leaves Gaussian noise behind. It collects two algebraic checks that [Chapter 5](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-the-records-that-pass-every-check) leaves out, for readers who work with codes.

Sometimes a test examines a random combination $u_0+\gamma u_1$ of two tables. For example, it might check the distance to a table of low-degree polynomial values, as in a Reed–Solomon code. A **proximity gap** bounds the chance of passing when the tables lack a common structured explanation on enough of the same positions. To interpret such a claim, we need the code, the distribution of $\gamma$, the acceptance rule and the probability bound. The intersection count above alone gives no such probability.

<a id="section-polynomial-values-and-multiplicities"></a>

#### Polynomial values and multiplicities

Over the two-element field $\mathbb F_2$, the polynomials $X$ and $X^2$ give the same values at both available inputs, 0 and 1. To distinguish formal polynomials one can also record coefficients after a shift. The binomial theorem gives, for $f(X)=\sum_{i=0}^n a_i X^i$,
$$f(X+T)=\sum_{j=0}^n D^{[j]}f(X)\,T^j,\qquad D^{[j]}f(X)=\sum_{i=j}^n\binom ij a_i X^{i-j}.$$
The coefficient $D^{[j]}f$ is the order-$j$ [Hasse derivative](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf#page=5). Over the reals it equals $f^{(j)}/j!$. In arithmetic modulo two, division by $2!$ is impossible, but the binomial expansion still gives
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

**Try a longer polynomial.** Over $\mathbb F_2$, take $f(X)=X^4+X^3+X^2+X$. Find $f'$ and $f''$, then the Hasse derivatives $D^{[1]}f$ through $D^{[4]}f$. Which term contributes to the fourth but to none of the first three?

<details>
<summary><strong>Expand the shift</strong></summary>

Ordinary differentiation gives $f'=X^2+1$ and $f''=0$. Collect the positive powers of $T$ in $f(X+T)-f(X)$, reducing the coefficients modulo two,
$$f(X+T)-f(X)=(X^2+1)T+(X+1)T^2+T^3+T^4.$$
The four Hasse derivatives are $X^2+1$, $X+1$, $1$ and $1$ in that order. The term $X^4$ contributes only to the last of these. Its three intermediate binomial coefficients are $4,6,4$, all even.

</details>

<a id="section-sources-and-contributions-for-chapter-6"></a>

#### Sources and contributions for Chapter 6

**What we contribute.** The chapter connects a target-specific recovery bound to sensor allocation after erasures. Our earlier notes state the Gaussian thresholds for overlapping families and individual targets. Here we derive them by grouping small projections by powers of two. The paired experiment and the calculation in Problem 2.4 illustrate how the value of an extra row depends on the target.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [6.1](BOOK_HIDDEN_INFORMATION_COMPLETE.md#theorem-6-1) | [Generalized inverse](https://doi.org/10.1017/S0305004100030401) and [worst-case recovery](https://arxiv.org/pdf/2111.02601#page=2) | Match a decoder with a pair of opposite states, even when the state itself is lost |
| One family | [Inverse Wishart calculation](https://arxiv.org/pdf/1903.07571#page=5) and [Gaussian inverse moments](https://arxiv.org/pdf/2602.21487v2#page=9) | Read the threshold for a single preselected direction from the row surplus |
| Overlapping families | [Partition bound](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf#page=35) for intersecting supermodular demands | Identify the cuts to charge and prove necessity at the moment threshold |
| One target | Minimum-norm estimation and independence of projected rows | Find the largest surplus maximizer and repeat after each allowed deletion |
| Algebraic checks | [Hasse derivatives](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf#page=5) | Distinguish two binary polynomials with the same values |

[Derivations and checks for Chapter 6](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/06.md)

##### Earlier and related work

- [Roger Penrose (1955), A generalized inverse for matrices](https://doi.org/10.1017/S0305004100030401). The generalized inverse and its projection identities underlie the decoder in Theorem 6.1. E. H. Moore’s earlier work is also recognized in the name Moore–Penrose inverse.
- [Simon Foucart and Chunyang Liao (2021 preprint), Optimal Recovery from Inaccurate Data in Hilbert Spaces: Regularize, but what of the Parameter?](https://arxiv.org/abs/2111.02601). Section 1.1 places bounded observation errors and worst-case reconstruction in the optimal recovery literature. Theorem 6.1 here takes unrestricted finite-dimensional states and proves the simple case directly.
- [John I. Marden (2015), Multivariate Statistics: Old School](https://sites.stat.washington.edu/people/mdperlma/542%20Multivariate%20Analysis%20Material/Marden%20Multivariate%20book.pdf). Proposition 8.1 gives the Schur complement of a partitioned Wishart matrix. Rotate a fixed unit target to the first axis. Removing the other m − 1 columns leaves a chi-square variable with n − m + 1 degrees of freedom whose reciprocal is squared amplification.
- [Mikhail Belkin, Daniel Hsu and Ji Xu (2019 preprint), Two models of double descent for weak features](https://arxiv.org/abs/1903.07571). Theorem 1 gives the Gaussian regression risk singularity near interpolation. The example of independent orthogonal blocks adds the separate variance contributions.
- [Tamás Király (2003), Edge-connectivity of undirected and directed hypergraphs](https://tkiraly.web.elte.hu/pub/tkiraly_thesis.pdf). Equation (2.10) defines upper Dilworth truncation by a maximum over partitions. Proposition 2.14 credits Lovász for its supermodularity properties. This accounts for the combinatorial operation once the cut demands are known.
- [Irving S. Reed and Gustave Solomon (1960), Polynomial Codes Over Certain Finite Fields](https://epubs.siam.org/doi/abs/10.1137/0108018). Source of the polynomial evaluation code in the note on random combinations. A randomized test needs its own probability bound.
- [Swastik Kopparty, Shubhangi Saraf and Sergey Yekhanin (2011), High-Rate Codes with Sublinear-Time Decoding](https://www.ias.edu/sites/default/files/math/csdm/10-11/skopparty_high_rate_codes_2ith_sublinear_time_decoding.pdf). Section 3, Definition 5 gives the Hasse derivative by coefficient extraction in a formal shift. The example uses the univariate version in characteristic two.

##### Project records

- [LocalSymmetry / Gnomon (2026), From Hidden-Information Recovery to Invariant Statistical Discovery: Extending Gnomon Signal Theory to Data Modeling & Unknown Pattern Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/SIGNAL_THEORY_DATA_MODELING.md). Section 3.2, results 14–16, states the independent Gaussian family model, the worst-deletion moment threshold on positive private cuts and the essential-catalog budget. These are project results, with the partition step inherited from truncation theory.
- [LocalSymmetry / Gnomon (2026), Neural Signal Discovery Theory: Why Neural Networks Work and How to Generalize Them to All Data Discovery](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md). Section 2.3, A.2–A.3, gives the saturated set and the target-specific surplus exponent for independent Gaussian rows. A.4 treats deletions separately. The proof here allows constants that depend on the fixed target and the Gaussian laws of the rows.
- [LocalSymmetry / Gnomon (2026), Signal theory laboratory results](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json). STABLE-CUT-04, part C, stores five paired seed runs on the even30 families. The [lab script](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L834-L1016) specifies the allocations and the two targets. The table uses `kappa_m123`. The paired comparison uses `R_priv_38_over_35`. Section 3.3 of the data modeling treatise reports the primary and secondary predictions.

---

<a id="study-2"></a>

# Study 2 · Evidence for a change of prediction
<a id="section-comparable-examples-protected-odds-and-the-cost-of-losing-a-"></a>

## Comparable examples, protected odds and the cost of losing a rank

[Chapter 14](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-14) recovered a handwritten digit by fitting a new reader after training a network to answer only *odd* or *even*. There is a difference between that observation and a claim about new people, new tasks or a feature chosen after looking at hundreds of candidates. Start with the sampling unit. We will then design a change that leaves certain answers fixed and measure how much log loss it takes to dislodge a winner.

<a id="section-checking-the-evidence"></a>

### Checking the evidence

The handwriting test used 597 images. How many different writers produced them? Did any also supply training images? To measure performance on new writers, keep each writer’s images together and give the test its own writers.

<a id="section-are-fifteen-pairs-fifteen-trials"></a>

#### Are fifteen pairs fifteen trials?

Six independent people give fifteen pair comparisons. Suppose their observed ranks are $(2,1,4,3,5,6)$ against a fixed ascending order. Thirteen pairs agree. At a one-sided 1% cutoff, would you reject random ordering?

<details>
<summary><strong>Count the permutations before choosing a test</strong></summary>

Treating the pairs as independent fair trials would give a binomial tail of $(1+15+105)/2^{15}\approx0.00369$. But each person appears in five pairs. Under a null in which all six ranks are exchangeable, count permutations with at most two inversions instead.

One order has no inversions. Five have one inversion, one for each adjacent swap. For exactly two inversions, build the order by inserting the numbers from smallest to largest. Inserting one number two places back gives four choices, 3 through 6. Inserting two numbers one place back gives $\binom52=10$ choices. Thus there are $1+5+4+10=20$ qualifying orders out of $6!=720$. The one-sided probability is $0.02778$. At 1% the permutation test does not reject.

</details>

There is a related error in splitting data. In `REL-PARENT-06`, each customer was assigned a random sign and each transaction inherited it. A lookup table memorized the sign for every customer seen in training and predicted zero for new customers. Splitting by transaction put $97.54\%$ of test rows in the first category. The squared errors were zero for a known customer and one for a new customer. Their mean was $0.0246$. With all test customers new, it was $1$. The first split answered a different question.

<a id="section-a-lower-bound-on-the-size-of-an-explanation"></a>

#### A lower bound on the size of an explanation

Let $Z\sim\mathcal N(0,I_d)$ and let the signal be $Y=(\|Z\|^2-d)/\sqrt{2d}$. The $d$ terms in this sum are independent and each has variance $1/d$. Rotating the coordinates leaves the law and the target unchanged. A centered quadratic predictor $Z^\top BZ-\operatorname{tr} B$ with $B$ symmetric of rank $r$ uses just $r$ directions in an eigenbasis of $B$. The remaining $d-r$ contributions are independent of what it sees. Its mean squared error is at least $1-r/d$, attained by keeping the centered contribution of the first $r$ coordinates. Problem 4.4 gives the matrix calculation.

At $d=40$ the best rank-two quadratic can explain only $5\%$ of the signal variance. In `NEURAL-DISTILL-04` the full quadratic fit reached a centered $R^2$ of $0.9974$ on the clean signal after a change of environment. Its rank-two approximation reached $0.0478$. Requiring a short formula before testing the full model would have discarded most of what the model found.

<a id="section-counting-the-cases-the-software-checked"></a>

#### Counting the cases the software checked

In a GGUF calibration test the log showed 4,096 input tokens in eight windows of 512 tokens each. The scoring program `llama-perplexity` counted 255 predictions per window, giving $8\times255=2{,}040$ positions. The reported top-choice agreements of $88.088\%$ and $89.265\%$ correspond to $1797/2040$ and $1821/2040$. About twenty scores lie in the upper 1% of this sample. For uncertainty, use the independent sampling unit. Eight windows from one document do not give eight independent documents.

A second example involved a three-way intervention in four layers of `Qwen/Qwen3.8-27B` (`EXT-13`). The intended change was about $0.004$ per element at one token. Near 1 the upward spacing of adjacent BF16 values is $0.0078125$. Even with **no perturbation**, the reported norm of the difference between two computations of a $104\times5120$ suffix was $0.677$. A change in reduction order is one possible source of the discrepancy. See [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

Recomputing the measured layers in FP32 while reusing the same BF16 prefix changed the numerical control called `Gate 3` from about $1.34$ to $0.0030$ on `M_9` and $0.0015$ on `M_8`. Our estimate of the interaction fell from $1.34$ to $8.3\times10^{-6}$. The BF16 result alone therefore gives no reliable estimate of the interaction. We have summary results for these two tests. The per-run traces are unavailable here. Problem 4.3 lets you check the arithmetic independently.

<a id="section-testing-a-feature-after-selecting-it"></a>

#### Testing a feature after selecting it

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

We use four checks, called Gates I through IV. They concern predictive evidence. The numerical control in the BF16 example is a separate test.

| Check | Question | What to compare |
|---|---|---|
| I. Novelty | Can the candidate distinguish cases the baseline treats alike? | Pair cases with equal $B$. Any common term $f_0(B)$ cancels in the difference. |
| II. Concordance | Does the candidate point the right way? | Compare signs of predicted and observed differences. Require the adjusted lower confidence bound on agreement to exceed one half. |
| III. Stability | Does the result travel across the confirmation environments? | Compare the direction of the effect in each environment under a prespecified rule. |
| IV. Shifted utility | Is the improvement large enough to use? | Apply the fixed utility rule to an untouched shifted population. |

For independent Bernoulli trials with a common success probability, Gate II can use a one-sided Clopper–Pearson limit. With $Q$ candidates and one such claim per candidate, a simple Bonferroni rule uses tail probability $\alpha/Q$ to keep the chance of any false rejection at most $\alpha$. For overlapping pairs use an analysis justified by the sampling design, such as the rank permutation test above.

When comparing two predictors on the same independent examples, report wins, losses and ties. A sign test uses the direction of each nonzero difference. A Wilcoxon signed-rank test also uses the ranks of the absolute differences and assumes symmetry under its usual null. Name the test so a reader can reconstruct the comparison. Once results have suggested a change, use fresh data to confirm it.

**Can a prediction point the right way and still make things worse?** Suppose the observed difference is $+1$. A baseline predicts zero. A new model predicts $+3$. The new model gets the sign right but doubles the absolute error. A rule that rewards smaller error would count this as a loss.

For the quadratic experiment, compare the lower confidence limits for agreement in each confirmation environment with the interval for utility after the shift. We used a threshold of $0.50$ for the utility lower limit.

| Candidate | Agreement, environment 1 | Agreement, environment 2 | Shifted utility interval |
|---|---:|---:|---:|
| Full quadratic | 0.9352 | 0.9396 | $[0.8774,0.9085]$ |
| Rank two | 0.5439 | 0.5352 | $[0.4950,0.5453]$ |

The full model passed all four checks. The rank-two model passed the first three. Its utility interval straddles $0.50$, so the shifted test leaves open whether the model helps.

Our simulation passed all 51 exact checks and matched all 46 empirical predictions. The 37 candidates in three environments had three metrics with two endpoints each, $37\times3\times3\times2=666$ Clopper–Pearson bounds. At a tail allocation of $0.00005$ per valid endpoint, the chance of missing coverage on any endpoint is at most $0.0333$ by the union bound. None of the 18 null candidates passed all four checks. Those 18 outcomes describe these simulations. They cannot certify a general false-positive rate.

<a id="section-change-one-answer-and-keep-the-others"></a>

### Change one answer and keep the others

Suppose your handwriting model must now answer a question about the paper. **Did the writer use a lot of ink?** You still want to ask if a mark looks more like a 1 or a 7.

With room for a second output we could keep the original digit reader. Suppose we have to reuse its ten outputs. Let their total probability on odd digits mean *high ink*. Within the odd group, keep the old odds of 1 against 7, 1 against 9, and every other pair. Do the same within the even group. Which comparisons have we given up?

<a id="section-what-one-extra-number-buys"></a>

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

<a id="section-the-part-the-reward-can-change"></a>

##### The part the reward can change

For a gold answer $i$ in group $g$, the log loss splits exactly.

$$-\log p_i=-\log s_g-\log p(i\mid g).$$

A system can get much better at putting its probability on the four offered answer letters without getting better at choosing among them. Log both terms. In a feedback ablation, subtract the terms **on the same prompts**. They can move in opposite directions.

If SFT sees only the group label, the first term leaves the conditional split unspecified. Giving every member the same target probability adds a second instruction to flatten the split. A target that copies the old conditionals gives a different instruction. The ideal KL-regularized policy above with reference $b$ and a reward constant within each group preserves those conditionals exactly. Its exponential multiplier cancels in every within-group ratio. But a group can become so rare that sampling almost never shows its answers.

**Which outcomes are grouped?** A reward on complete answers can reverse the first token. Suppose the reference begins with A or B with probabilities 0.6 and 0.4. Success probabilities after those tokens are 0.1 and 0.9. Multiply the reference weight of every successful completion by four and leave failures alone. The unnormalized first-token masses become $0.6(0.9+4\cdot0.1)=0.78$ and $0.4(0.1+4\cdot0.9)=1.48$. B wins. The odds between any two successful *complete answers* are unchanged. A claim about token probabilities needs the conditional expected multiplier after each prefix.

<a id="section-the-gate-missed-its-target"></a>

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

<a id="section-the-cost-of-a-lost-rank"></a>

#### The cost of a lost rank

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-activations-and-readers)

**First place.** With $k=1$ only the winner $a$ and runner-up $b$ enter the pool. In the first group of our four-answer example the arithmetic solution replaces $(0.54,0.06)$ by $(0.30,0.30)$. Its forward cost is $0.54\log(1.8)+0.06\log(0.2)\approx0.221$ nats. The second group costs only $0.147$ nats. Losing both strict leads costs the sum, about $0.368$ nats.

In the reverse direction the contribution of a pair to $1-Z$ is $(\sqrt{q_a}-\sqrt{q_b})^2$. In the opening example these contributions are 0.24 and 0.16. For both winners to lose their strict lead costs at least $-\log(0.60)\approx0.511$ nats in the reverse direction. Adding two separately normalized costs would give the wrong answer. [Chapter 17](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-when-can-a-lower-kl-hide-a-wrong-answer) uses the forward case to explain how a model with better average fidelity can lose multiple-choice accuracy.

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

[Two orders of the same answers](BOOK_HIDDEN_INFORMATION_COMPLETE.md#theorem-14-2) separate an additive position effect from the answer scores. Now consider a reward that can change the size of that effect.

<a id="section-when-reward-encourages-a-position-effect"></a>

##### When reward encourages a position effect

[Zeng et al., §4.1.2](https://openreview.net/notes/edits/attachment?id=VJ78wIm5pm&name=pdf) use this binary cancellation in pairwise ranking. For two options, write the logit advantage of the correct answer in the two orders as $s+b$ and $s-b$. A strict win in both requires $s>|b|$. An order-averaged win requires only $s>0$. A change from $(s,b)=(1,2)$ to $(1,0)$ repairs the first measure while leaving the second unchanged.

Let $p$ and $q$ be the two probabilities of choosing correctly, obtained by applying the logistic function to these margins. For two independent choices use the reward

$$R_w=(1-w)(p+q)/2+wpq,\qquad 0\le w\le 1$$

in expectation. Here $w$ is the share of reward placed on the pair. The first term pays for each success. The second pays for getting both right. With $t=e^s$ and $D=1+2t\cosh b+t^2$, substitution gives $R_w=((1-w)t\cosh b+t^2)/D$. Differentiating at fixed $s$ gives

$$\frac{\partial R_w}{\partial b} =\frac{t\sinh b}{D^2}\left[(1-w)-(1+w)t^2\right].$$

If the content margin is negative, the ordinary mean reward can rise as the model leans harder on a position. It rescues one of two likely mistakes. Giving half the weight to joint success moves the threshold from $0$ to $-\log(3)/2$. Below that new threshold the incentive still exists. Pure joint reward favors smaller $|b|$ for every finite margin and nonzero $b$.

This derivative isolates one reward term with the content margin held fixed. A KL penalty and shared network weights can change the training direction. Even a large increase in strict wins cannot establish that the network learned mathematics or pruned neurons. Record both margins, then test on new problems in a different format. [Run the arithmetic](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/cyclic_readout.py).

---

<a id="study-3"></a>

# Study 3 · A message that travels between prompts
<a id="section-interventions-finite-alphabets-and-a-shared-code-across-ques"></a>

## Interventions, finite alphabets and a shared code across questions

An intermediate answer can be decoded in its original prompt. If it actually supplies the next lookup, transplanting it should work with a different second table. We first test the transplant and then ask when the answers force the model to use a single code.

<a id="section-an-intermediate-letter-in-a-decoder"></a>

### An intermediate letter in a decoder

Start with D and look it up twice. The first table sends D to E. The second sends E to C. You ask the model only for the final answer. **Did it use E?**

Make four versions of the problem. In the other first table D goes to F. The second table can change too. Here is the first group in our test set.

| First lookup | Second table 0 | Second table 1 |
|---|---|---|
| D becomes E | G | C |
| D becomes F | D | F |

[Try the recorded decoder swaps](../docs/labs/decoder-bridge.html) for all 64 groups.

Use the top right problem as the recipient and the bottom left as the donor. Move the donor's proposed intermediate state into the recipient. If the state carries F and the recipient still runs its own second lookup, the new answer is **F**. Copying the donor's answer gives D. Keeping the original gives C. Mixing the tables the other way gives G.

This is an interchange intervention. A decoder-only transformer can revisit earlier tokens through attention. The residual vector at the last position is one possible carrier. The earlier keys and values are another. Patching that vector tests a particular route through the network. A successful linear probe by itself would only establish that a reader could extract information.

<a id="section-an-attention-head-with-a-testable-job"></a>

##### An attention head with a testable job

Give the decoder two marked table spans. In span $t$, retain the contextual key $h_i$ at every occurrence of a letter, including both sides of every arrow. Let $v_i$ be the visible letter there. Learn one query $w_s$ for each possible input letter $s$. Use the same queries in every span.

$$P_t(s,y)=\sum_{i:v_i=y}\frac{\exp(w_s^\top h_i)}{\sum_{j\text{ in span }t}\exp(w_s^\top h_j)}.$$

Both sums run over eligible letter positions in that span. Starting from a one-hot row $e_x$, predict with $e_x P_1 P_2$. The intermediate row $e_x P_1$ is available for inspection, substitution or reuse. The input $x$ enters this head only after the tables have been encoded. The second table's keys may still contain information about the first table because the encoder is causal.

For a fixed start, swap two first-table keys while the visible letters $u,v$ stay in their original slots. Their attention weights $a,b$ trade places. The change in the final distribution is exactly

$$(a-b)\big(P_2(v,\cdot)-P_2(u,\cdot)\big).$$

This separates two reasons an intervention can fail. The first reader may give both slots the same weight. The next reader may give both letters the same consequence. Test the two factors separately.

<a id="section-the-size-of-the-message"></a>

##### The size of the message

Fix the tables. Suppose every one of $n$ starts has a different correct destination. Number the destinations by their correct starts. A message with $r$ possible symbols has an encoder $H$ with $n$ rows and $r$ columns and a reader $R$ with $r$ rows and $n$ columns. Each row is a probability distribution. All dependence on the start must go through the message.

With zero error and a square alphabet, [the stochastic inverse theorem](https://doi.org/10.4169/college.math.j.44.2.108) forces a permutation. How close must the encoder be if the reader is occasionally wrong?

<a id="theorem-14-3"></a>

> **Theorem 14.3 · A nearly exact finite message.** With uniform starts the mean correct probability is at most $\min(1,r/n)$. Suppose $r=n$ and every diagonal entry of $HR$ is at least $1-\varepsilon$, with $0\le\varepsilon<1/2$. There is a permutation $\pi$ of the symbols such that, for every $i$,
>
> $$R_{\pi(i),i}\ge1-\varepsilon,\qquad H_{i,\pi(i)}\ge1-\frac{\varepsilon}{1-\varepsilon}.$$
>
> The encoder bound is sharp for every $n\ge2$.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-activations-and-readers)

<details>
<summary><strong>Why near-perfect answers force a code</strong></summary>

Summing over starts gives $\sum_i (HR)_{ii}=\sum_m\sum_i H_{im}R_{mi}\le\sum_m\sum_i R_{mi}=r$. For the second assertion each diagonal entry is a weighted average of a column of $R$. Choose a row $\pi(i)$ attaining at least $1-\varepsilon$. A probability row cannot put more than half its mass on two different answers. The chosen rows are therefore distinct and exhaust all $n$ symbols.

Every other row puts at most $\varepsilon$ on answer $i$. Thus $1-\varepsilon\le H_{i,\pi(i)}+(1-H_{i,\pi(i)})\varepsilon$. Rearranging proves the claim.

For sharpness put $a=\varepsilon/(1-\varepsilon)$ and use

$$H=\begin{pmatrix}1-a&a\\0&1\end{pmatrix},\qquad R=\begin{pmatrix}1&0\\\varepsilon&1-\varepsilon\end{pmatrix}.$$

Both diagonal entries of the product equal $1-\varepsilon$. Append identity blocks for larger alphabets.

</details>

The bound concerns a sampled message or a linear mixture of the reader rows. A nonlinear decoder can read more than $r$ distinct real vectors of length $r$. A residual bypass can also carry the start. Even when the theorem applies, the permutation can depend on the tables. To give the symbols stable meanings across contexts, test the crossed examples.

<a id="section-results-on-a-frozen-decoder"></a>

##### Results on a frozen decoder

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

<a id="section-seven-positions-in-memory"></a>

##### Seven positions in memory

The model was Qwen3-4B in chat mode with thinking disabled. We cached the text through the last letter. At each chosen token position we copied the donor's keys and values across all layers. Then we appended a question. We compared the first-token scores for A through D, or for Yes and No. The reference was a fresh run with the desired pair of letters.

In this experiment, *first* and *second* refer to display order. In the reverse order the first line describes Box 2. On all 16 clean pairs in both display orders, the model made all 96 choices correctly. We predicted that copying the first-written letter's position would transfer that letter in at least 80% of edits. It did so in **0 of 96**. Copying the last-written letter's position worked in **96 of 96**. In this second case the last letter is all that differs in the prefix, so this is also a replay check. Li's earlier work on prefill describes how later positions can retain the old information after an edit.

<a id="section-measure-the-whole-interaction"></a>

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

**[Figure 14.2 · Which comparisons must change?](#figure-box_grid)**

![Fix the second letter and advance only the first, with D followed by A. Four pairs lose equality and four gain it. The two sets never overlap.](figures/box_grid.png)

Advancing both donor letters preserves equality. The recorded decoder kept its old comparison on all 16 pairs, so no combination of switches could solve the eight marked cells.

Write the original letters as $a,b$ and the new first letter as $c$. The target flips the comparison in four cases with $a=b$ and four with $c=b$. These sets are disjoint because $a\ne c$. Comparing the reported letters outside the decoder repairs all eight failures for the newline edit.

Across the two grids, a short rule reproduces every top choice. Let $a,b$ be the original letters, $c,d$ the donor letters, $u$ the newline switch and $v$ the last-position switch. The first choice selects $a$ or $c$ by $u$. The second selects $b$ or $d$ by $v$. The comparison selects “$a=b$” or “$c=d$” by $v$. Check that against [all 12,288 recorded choices](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). How far does this rule travel? The four failures of mask 3 to preserve the second letter in the matched confirmation all occurred in the reverse order. The rule describes these two grids of choices only.

The distinction matters when we design a network. If we transfer a fact, which derived answers must we recompute? [Chapter 15](#section-editing-one-fact-at-a-time) turns this question into a rank calculation for a specified class of linear edits.

<a id="section-the-contents-of-a-signal"></a>

#### The contents of a signal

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

<a id="section-questions-that-separate-the-explanations"></a>

##### Questions that separate the explanations

For each proposed explanation, write one row of predicted answers to the available questions. A **separating question** for two rows is a column where they differ. Mark those columns for each pair of rows. The smallest fixed set of questions that hits every marked set is called a minimum hitting set. If up to $t$ answers can be wrong, every pair must differ in at least $2t+1$ chosen columns. Otherwise one can split their differing columns into two groups of size at most $t$, leaving a possible observation within $t$ errors of either row. In the other direction the triangle inequality rules this out. This is [Theorem 5.1](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-5) with questions as measurements. If up to $s$ chosen answers can also be missing, require $2t+s+1$ differences.

[Try four questions in the switchboard lab.](../docs/labs/probes.html) Imagine two switches in series. Each permutes three tracks numbered 0, 1 and 2. Call the permutations $A$ and $B$. We control the starting track $s$ and can insert a bridge $b$ between the switches. We see only the final track $B b A(s)$.

| Bridge | Start | Distinct answer lists so far |
|---|---:|---:|
| Straight | 0 | 3 |
| Straight | 1 | 6 |
| Swap 0 and 1 | 0 | 18 |
| Swap 1 and 2 | 1 | 36 |

The first two answers determine the whole permutation $Q=BA$. For each remaining answer, apply $Q^{-1}$ to the track we saw. That tells us what $A^{-1}bA$ does at one point. A swap of two out of three tracks is determined by its action on a single point, even when that point stays still. The fixed point of the first conjugated swap is the track that $A$ sends to 2. The fixed point of the second is the track it sends to 0. The third track is forced. Now $B=QA^{-1}$. Three questions could never distinguish 36 pairs because $3^3=27$.

<a id="section-a-code-that-travels"></a>

##### A code that travels

Put six switches on a ring. Each performs one of the six permutations of three tracks. A writer sees every switch and stores one of six symbols at each site. Only afterwards do we choose two neighbors, in order, to play the roles of $A$ and $B$. A single reader gets their two symbols and must give the four answers from the table above. We call this ordered list the *transcript*. No switch names, positions, original input or other memory reach it. Could the writer and reader agree on a private convention for each pair of neighbors?

For a middle site, the code used as the second input to one question must also serve as the first input to the next. This overlap supplies a test that one isolated pair cannot give.

<a id="theorem-14-4"></a>

> **Theorem 14.4 · A shared code from overlapping questions.** Take an alphabet of $n\ge 2$ values and exactly $n$ available code symbols per site. Each ordered value pair has its own fixed, distinct target transcript. A deterministic reader sees only the two selected codes in order. The codes are fixed before the query. Suppose we can sample a path of two edges in one world, with the same stored codes throughout, so that each edge together with its world has the evaluation law and the three consecutive true values are jointly uniform on $n^3$ triples. Let $e$ be the probability of any error in an edge's transcript.
>
> If $e<1/n^2$, there is one permutation $g$ from values to symbols. On **every** symbol pair $(g(a),g(b))$ the reader gives the transcript for $(a,b)$. Some sites may still be written incorrectly.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-activations-and-readers)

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

<a id="section-two-circuits-with-the-same-answers"></a>

##### Two circuits with the same answers

Here are two different circuits that agree on every question. For ordinary examples let $U=T=V=a$ with $a$ a sign. A question supplies a second sign $q$. Each circuit has a branch $D$ that is always zero in ordinary use.

$$D_A=U-V,\quad Y_A=q(T+D_A),\qquad D_B=T-V,\quad Y_B=q(U+D_B).$$

Even if we replace any or all of the three stored signs, both answers equal $q(T+U-V)$. No adaptive sequence of replacements and questions at this cut can identify the circuit. Equal histories give the same next observation by substitution. With equal prior odds a forced guess is right half the time.

Now flip $U$, hold the **internal branch** $D$ at zero and ask with $q=1$. Circuit A gives $a$. Circuit B gives $-a$. We gained access to one more place to intervene. The question became answerable.

This separates three claims a feature description can blur. We can read a fact, use an edit to change an answer, or show which route an ordinary computation takes. Each needs its own evidence. The [twelve probes and their controls](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Probes.md) include a harder version where every small set of coordinates even has the right distribution after the misleading edit.

---

<a id="study-4"></a>

# Study 4 · Neurons and the answers they change
<a id="section-replay-recomputation-and-the-limits-of-a-recording"></a>

## Replay, recomputation and the limits of a recording

Two lists of neurons can give the same predictions on recorded states and behave differently when the network recomputes the answer. This study tests the difference on individual letters and counts how much a follow-up question can resolve.

The [feature notes](../docs/feature-roles.html) follow the same question through five samples. The [experiment records](../docs/records.html) give the denominators and links to the runs.

<a id="section-explaining-an-answer-and-changing-it"></a>

### Explaining an answer and changing it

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

<a id="section-the-letter-and-its-spelling"></a>

#### The letter and its spelling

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

**[Figure 14.3 · Which part of the answer changed?](#figure-drawers)**

![Which part of the answer changed?](figures/drawers.png)

At −2.5, the first tokens for drawers 1 and 2 were ␠K and ␠H. At +2.5, they were K and H. The chance of a bare capital rose from 15.4% to 86.3% for drawer 1 and from 42.1% to 98.2% for drawer 2. Given a bare capital, the right letter had over 99% probability at all four settings.

Compare the two settings for each drawer. The mark **␠** stands for a space. At −2.5 the model gives a space followed by the right letter in a single token. At +2.5 it gives the bare letter. A grader that demands exactly K or H counts two repairs. A grader that ignores initial spaces counts none.

For either setting the 66 numbers are identical on the two prompts. The outputs differ. Somewhere else in the computation, a difference between the two requests must still be getting through. The original activations were free to vary. Could we predict the letter from them?

<a id="section-a-fresh-set-of-cards"></a>

##### A fresh set of cards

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

<a id="section-answers-left-open-by-a-recording"></a>

##### Answers left open by a recording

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

<a id="section-sources-and-contributions-for-chapter-14"></a>

#### Sources and contributions for Chapter 14

**What we contribute.** Theorem 14.1 combines rival selection, separate arithmetic and geometric pools, global normalization and a correction for fixed group masses. Theorem 14.2 gives a two-pass reconstruction for a single cycle and the sharp error for each specified contrast, followed by a binary reward calculation. We use four checks for predictive evidence. The swapped-rate example and the digit and ink experiments include both confirmed and failed predictions. Theorem 14.3 gives a sharp bound for a finite message. Our decoder experiment tests whether the predicted message actually transfers between prompts. The two-box experiment tests every subset of seven positions under two donor rules. Its exact choice description is confined to those grids. Theorem 14.4 derives a shared codebook from overlapping pairs at a tight alphabet size. The switchboard, partner transfer bound and twin circuits are exact constructions. Our [Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/community) adapts the neuron community tests of Shilov and colleagues. We contribute the controlled transfer task, two ways to reselect members, and a comparison on the same eligible tests. Neither refinement established a reliable advantage. Priority for the quantitative statements is open.

The matching argument draws on [optimal transport and robust classification](https://proceedings.neurips.cc/paper/2019/file/02bf86214e264535e3412283e817deaa-Paper.pdf) and [privacy-preserving signals](https://kaihaoyang.com/wp-content/uploads/2024/09/Privacy-Preserving-Signals.pdf). The intervention questions build on [Shilov et al.](https://static.goodfire.ai/neuron-communities/neuron-communities-paper.pdf), [Gong et al.](https://arxiv.org/abs/2607.01940) and [the previous Qwen comparison](https://github.com/LocalSymmetry/hidden-information-book/tree/12b8fae242b26f95a9d2e5a00f23e0434de5a0c2/labs/community).

[Recorded examples and scoring rules](../docs/records.html#qwen-and-the-four-row-problem). The proof for two answers assumes equal class sizes and allows randomized choices within a fixed menu of recordings.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [14.1](#theorem-14-1) | [Mode estimation](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25), [Rényi bound](https://proceedings.neurips.cc/paper_files/paper/2019/file/335cd1b90bfa4ee70b39d08a4ae0cf2d-Paper.pdf#page=4) and [order restrictions](https://doi.org/10.1080/01621459.1972.10481216) | Select rivals and normalize disjoint pools in both directions |
| [14.2](BOOK_HIDDEN_INFORMATION_COMPLETE.md#theorem-14-2) | [Connected designs](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4) and [PriDe](https://arxiv.org/pdf/2309.03882#page=1) | Compute the exact largest error for one pair and test a third order |
| [14.3](#theorem-14-3) | [Exact stochastic inverses](https://doi.org/10.4169/college.math.j.44.2.108) | Use a lower bound on every diagonal entry to get a sharp row bound |
| [14.4](#theorem-14-4) | [Zero-error coding](https://doi.org/10.1109/TIT.1976.1055607) and [causal abstraction](https://arxiv.org/pdf/2301.04709#page=1) | Count the disagreements of two overlapping edges when a single code must work twice |

[Derivations and checks for Chapter 14](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/14.md)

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
- [LocalSymmetry / Gnomon (2026), Digit study by seed](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/digits_results.json). The same test split is reused across seeds. This file records our runs.
- [LocalSymmetry / Gnomon (2026), NEURAL-DISTILL-04](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2314-L2350). The dense experiment reports shifted centered R² of 0.99741 and 0.04783. The full and rank-two fits illustrate the population bound. The [gate outcomes and confidence limits](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L2349-L2494) distinguish concordance from utility.
- [LocalSymmetry / Gnomon (2026), REL-PARENT-06](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_signal_lab.json#L919-L926). The [lookup code](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/signal_data_lab.py#L1646-L1657) uses a random sign shared by all rows of one parent.
- [LocalSymmetry / Gnomon (2026), Neural Signal Discovery Theory](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md#L239-L258). Sections 6 and 8 describe the test budget and the laboratory outcomes. The [summary](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/neural-signal-discovery-and-info-theory/treatises/NEURAL_SIGNAL_DISCOVERY_THEORY.md#L26) reports the 51 exact checks and 46 predictions. The result files alone cannot establish the timing of the protocol.

---

<a id="study-5"></a>

# Study 5 · Two readers and a shared bank
<a id="section-where-features-can-be-stored-and-how-much-noise-a-reader-amp"></a>

## Where features can be stored and how much noise a reader amplifies

In [Chapter 15](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-15) scaling a feature by two and halving a weight left the answer fixed. Once we cap the weights, scaling becomes a design choice. How expensive is it to store enough for a second reader? The answer depends on which features can reach the store and which ones the reader already has.

<a id="section-two-readers-one-protected-bank"></a>

### Two readers, one protected bank

Return to the [handwriting exercise](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-the-answer-disappeared-did-the-distinction). An old reader needs to distinguish **1 from 7**. Another needs **1 from 9**. Both distinctions can disappear behind the single word *odd*. If we want to preserve them, should we store two independent scores, a common representation, or nothing extra?

A **bank** is a short vector of features saved at a chosen boundary. A **reader** maps that vector to the desired scores. Width counts coordinates. Energy is the sum of squared feature values in a specified metric. Halving the stored values forces a linear reader to double its weights. It then doubles the effect of any fixed additive error in storage.

<a id="section-first-decide-which-layer-can-supply-each-distinction"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-coordinates-and-memory)

**Proof.** Project away $B_{j-1}$. Only later banks in this list can contribute, each channel adding rank at most one. Conversely, let $W$ be the row space of $T$. Extend a basis of $W\cap B_0$ through the nested intersections $W\cap B_j$. Exactly $d_j$ basis vectors first become available at or after level $j$. Start with the most restricted vectors and give each one any unused channel at an eligible level. The displayed inequalities guarantee enough places. Expanding $T$ in this basis gives the output weights. The columns of weights are centered when $T$ is centered, by independence of the basis rows. $\square$

**Try it.** If $d_1=2$ and $d_2=1$ with all target rows in $B_2$, where should two channels go? One at each tap works. Both at the most inclusive tap work too. Both at the first tap fail. The latter choice cannot carry the second distinction, whatever optimizer we use.

**Hard anchors.** Suppose the edit must vanish on certain examples. Let $Z$ be the sample vectors that vanish there. Intersect every $B_j$, including the free space, with $Z$ **before** dropping anchor columns. For every attainable anchored output its row space $W$ is inside $Z$. Thus $W\cap B_j$ is unchanged by the intersection. The theorem now supplies a representation in which each term separately vanishes on anchors, even when the original terms canceled. This preserves feasibility. It gives no promise about unseen neighbors or the cost of storing a signal before subtraction.

<a id="section-a-width-calculation-misses-the-cost-of-noise"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-coordinates-and-memory)

The trace minimum is the binary state-discrimination dual behind the [Holevo–Helstrom theorem](https://cs.uwaterloo.ca/~watrous/TQI/TQI.3.pdf). For $\operatorname{tr}(A+B)>0$, divide both matrices by that trace to get two weighted states, then rescale the optimum. A zero matrix can be given weight zero. If both vanish the answer is zero. We use this value to construct a bank at the minimum width and lift it to the available features.

No shared eigenbasis is required. The bank itself can rotate. The formula selects a minimum-trace upper bound. It need not be smaller than every other upper bound in the positive semidefinite order.

**Proof.** Put $G=F^\top F$. We need $G\succeq A,B$, where $G\succeq A$ means $v^\top Gv\ge v^\top Av$ for every $v$. This follows from the gain limits. Conversely, the inequalities make $Fv\mapsto T_i v$ well defined and bounded by $\ell_i$ on the image of $F$. Extend each map by zero on its orthogonal complement. This is the finite-dimensional [Douglas factorization argument](https://doi.org/10.1090/S0002-9939-1966-0203464-1).

Write $Y=G-B$ and project with $P$ onto the positive eigenspace of $A-B$. Since $Y\succeq0$ and $Y\succeq A-B$,

$$
\operatorname{tr}Y\ge\operatorname{tr}(PY)\ge\operatorname{tr}(P(A-B))=\operatorname{tr}\big((A-B)_+\big).
$$

Taking $Y=(A-B)_+$ attains both bounds. Equality in the first forces the positive semidefinite $Y$ to vanish off the range of $P$. Equality in the second fixes its compression there to $(A-B)_+$. The optimal $G$ kills exactly the vectors killed by both targets. Its positive eigenvalues and eigenvectors give a square-root factor with one row per necessary direction. $\square$

<a id="section-the-energy-saved-by-sharing"></a>

#### The energy saved by sharing

Two unit score rows meet at an angle $\theta$ between $0$ and $\pi/2$. Cap both gains at one. For a positive angle, choose axes in their plane so the first row is $(1,0)$ and the second is $(c,s)=(\cos\theta,\sin\theta)$. Then
$$A-B=\begin{pmatrix}s^2&-cs\\-cs&-s^2\end{pmatrix}.$$
The trace is zero and the determinant is $-s^2(s^2+c^2)=-s^2$. The eigenvalues are therefore $\pm s$. Theorem 15.3 gives a shared energy of $1+\sin\theta$, compared with 2 for separate storage.

At $30^\circ$ the cost is 1.5, yet two coordinates are still necessary. At zero angle the two rows coincide, so one coordinate and one unit of energy suffice. Width can jump while the energy changes continuously.

Compare the two rows in [Figure 15.1](BOOK_HIDDEN_INFORMATION_COMPLETE.md#figure-reader_angle). The angle controls how much a single line misses, while the gain sets the cost of storing both rows exactly.

In [Study 11](#section-a-smaller-reader-for-two-passes) the same calculation will help us fit two readers with several rows.

**Where is the signal stored?** Suppose the final reader can use the first coordinate for free and the only raw feature is $(1,1)$. Both readers want $(0,1)$ with unit gain. Storing the residual would cost 1. Storing the actual available feature costs 2, then the free reader cancels its first coordinate.

There is an exact repair. Let $R$ project off the common free space, $U$ be the allowed raw row space, and $L$ take each vector in $R(U)$ back to its shortest preimage in $U$. Write the residual targets as $T_iR$. If their rows lie in $R(U)$, lift each row by $L$ and apply Theorem 15.3 to $T_iR L^\top$. Project any stored row off $U\cap\ker R$. Its residual stays fixed, its norm cannot increase, and the new row is the unique shortest lift. Linearity makes the same statement true of every reader combination. Conversely, projecting a lifted solution recovers the required residuals. This assumes both tasks have the same free space and can use it without restriction. If each task gets a different free coordinate, the single row $(1,1)$ can supply either coordinate by subtraction.

<a id="section-test-the-cheaper-rival"></a>

#### Test the cheaper rival

On the frozen handwriting model in Chapter 14, divide each old score difference by its training root mean square. Storing those two numbers directly costs 2 in mean squared norm. The shared construction cost a median of 1.807 at unit gain. At matched energy 2, its median worst reader gain was 0.9505 instead of 1. We measured the two score errors on fresh images. Neither exceeded $10^{-8}$ in any run.

Did the extra machinery help a decision? For an additive disturbance of length at most 0.25, certify a binary answer only if its signed margin exceeds 0.25 times that reader's gain. Both designs certified a median 242 out of 242 eligible pair decisions. Some images enter both questions. For this use, save the two direct scores. A tighter bound had no median decision benefit.

[The bank lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/protected_bank.py) constructs the factors. [The constrained-storage lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/raw_bank.py) checks the lift. The proofs of Theorems 15.2 and 15.3 concern the given score tables. Generalization to fresh images is a separate measurement.

---

<a id="study-6"></a>

# Study 6 · A change that leaves the other answer alone
<a id="section-linear-edits-tensor-decompositions-and-loops-in-the-connecti"></a>

## Linear edits, tensor decompositions and loops in the connections

[The box experiment](#section-can-we-change-one-fact) gave an awkward result. A decoder could report the desired letters and still get their comparison wrong. We now ask for an edit that works for **every** recipient and donor. To reason about all those tests at once, arrange the answers in a table, keeping a separate index for each input.

<a id="section-editing-one-fact-at-a-time"></a>

### Editing one fact at a time

A reader can report the contents of either of two boxes. A third reader reports whether the contents match. All three always answer correctly. You want to replace the first fact and leave the second alone. **What should happen to the third answer?**

If you replace A by B in the pair (A,A), the answer must change from Yes to No. If you replace A by B in (A,C), the answer must stay No. So we need to know how a change combines with the surrounding facts. In [the two-box lab](../docs/labs/two-boxes.html), the comparison followed the last position even when the reported letters changed. Those answers leave open how the decoder computes equality.

<a id="section-keep-the-boundary-visible"></a>

#### Keep the boundary visible

Take a small piece of a computation. Label every connection across its boundary. For a finite system, record a number for every combination of those labels. This array is a **tensor**. A boundary label might select a value in memory, a question, a setting of an experimental switch or a possible response.

As an example, let $T(a,b,c)$ be 1 for the four even-parity binary triples and 0 otherwise. Fix any two bits and the third follows. Sum over any one bit and you get a table of ones. Every two-bit marginal of the uniform distribution on those four triples looks independent. The three-way constraint is essential.

A deterministic operation $y=f(x)$ has a tensor $\mathbf 1\{y=f(x)\}$. To join two operations on a shared index, multiply their entries and sum over that index. For example,

$$
C(a,c)=\sum_b A(a,b)B(b,c).
$$

This is **contraction**. With more exposed indices we use the same rule. If a value feeds three consumers we must enforce equality of its copies. Grouping several operations into one larger tensor leaves every external contraction unchanged. This is just distributivity over finite sums. A reverse query can have several solutions or none. Deciding where we may intervene still requires the directed computation and a rule specifying what the intervention replaces.

A transformer has continuous states. We can form a finite tensor by *running* a grid of interventions, keeping one axis for each switch and one for the measured responses. All claims about that table are relative to the measured grid. An exact contraction of local finite operations and a table of responses sampled from a nonlinear network have different justifications.

<a id="section-a-spectrum-needs-a-cut"></a>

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

<a id="section-a-determinant-test-for-separate-blocks"></a>

#### A determinant test for separate blocks

Take a nonzero real tensor with at least three ports. Fix an inner product on each port and use orthonormal coordinates. Ask whether every port has two perpendicular sets of directions, with one part of the tensor using only the first set on every port and the other part using only the second. First remove unused directions on each port by restricting to the column space of the unfolding with that port on the row side.

Choose a symmetric matrix $X_i$ on each port. Let $X_i^{(i)}T$ mean that we apply the matrix on that port alone. Build a linear system $L$ requiring all these answers to agree. The common identity tuple $\iota$ always solves it. If a split exists, its projectors give a solution linearly independent of $\iota$. Conversely, take such a solution and diagonalize each $X_i$. Every nonzero entry of the tensor must meet the same eigenvalue at every port. Grouping by that value gives a split.

Thus $\det(L^\top L+\iota\iota^\top)>0$ means there is only one block. In practice compute a rank. [The full proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Structure.md) shows that the nullity of $L$ counts the finest blocks. Adding $\iota\iota^\top$ to $L^\top L$ removes just the identity direction.

For a tree we can write the equations at each small tensor separately. Include every exterior port. Each internal edge must leave exterior ports on both sides when cut. At each small tensor, every unfolding with one port on the row side must have full row rank. Use symmetric matrices on the exterior ports. Allow an arbitrary matrix at one end of each internal bond and use its transpose at the other end.

In the worked example, 98 small tensors form a chain with 100 binary exterior ports. The expanded table would contain $2^{100}$ numbers. The local system uses **688 unknowns**. Change the internal coordinates and the count stays at two blocks. Change the computation at just one junction and it drops to one.

<a id="section-what-a-fixed-linear-edit-can-do"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-coordinates-and-memory)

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

<a id="section-the-cost-of-comparing-two-letters"></a>

#### The cost of comparing two letters

Let $e_a$ denote the one-hot vector of a letter. Compare the following two records.

| Record | First fact alone can move | Second fact alone can move | Shared dimension |
|---|---:|---:|---:|
| $(e_a,e_b)$ | 3 directions | 3 directions | 0 |
| $(e_a,e_b,\mathbf1\{a=b\})$ | 4 directions | 4 directions | 1 |

There are four possible letters. In the second record, take the change from A to B once with the other letter A and once with the other letter B. Subtracting the two changes cancels the letter coordinates and leaves twice the comparison coordinate, up to sign. Either fact can move that coordinate alone in its span. It is the only shared direction.

A rank-three projection copies the first letter exactly, preserving the second. The single remaining coordinate can be repaired by recomputing $e_c^\top e_b$. That bilinear operation combines the transferred and retained facts. A fixed linear edit of the second record cannot do the whole job. A larger hidden state could contain other useful features.

<a id="section-finding-the-pieces-before-naming-them"></a>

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

<a id="section-when-the-connections-form-a-loop"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-coordinates-and-memory)

<details>
<summary><strong>How pairs detect a global block</strong></summary>

The column spaces of $F$ and $FF^\top$ agree over the reals, since $\|F^\top z\|^2=z^\top FF^\top z$. Each equation therefore tests equality of two actions on the full tensor. Equality propagates along the comparison graph.

Why do we need a third axis? Write $X_i,Y_i$ for two solutions acting on axis $i$, suppressing the action superscripts. On $T$ we can move each action to a different axis. Operators on distinct axes commute. Choose $i,j,k$ distinct. Then
$$X_iY_iT=X_iY_jT=Y_jX_iT=Y_jX_kT=X_kY_jT=X_kY_iT=Y_iX_kT=Y_iX_iT.$$
We removed unused directions, so the unfolding on axis $i$ has full row rank. Thus $X_iY_i=Y_iX_i$. On each axis, simultaneously diagonalize a basis of the symmetric solutions. A nonzero tensor entry can connect only coordinates with identical lists of eigenvalues. Each list gives a block, and the projector onto each block solves the equations. Every solution is scalar on each block, so the number of blocks equals the dimension of the solution space. Any other valid split groups some of those blocks together.

</details>

These are **reduced Gram matrices**. They retain inner products of whole rows, including off-diagonal terms. Ordinary two-variable marginals of a probability table cannot replace them. On a ring of fixed local dimensions we can compute all adjacent Grams and solve the path equations in linear arithmetic time. On a general network obtaining even one Gram may be expensive.

A nearly shared action raises a second question. If we round it to two groups, how much of the tensor falls between them? The [stability bound](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Stability.md) controls that mass. It also explains how a very small group can produce a convincing spectral signal. [The complete ring argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Rings.md) includes an exact algorithm and the failure of single-edge tests.

---

<a id="study-7"></a>

# Study 7 · The cost of keeping a bit editable
<a id="section-linear-writes-nonlinear-readers-and-the-gain-needed-for-pari"></a>

## Linear writes, nonlinear readers and the gain needed for parity

Two memories give the same answer today. Tomorrow we will overwrite one of the bits and ask again. Deciding which memories can share a state requires looking at the possible writes. The last example asks a different question. Even if we can store the bits, how much will a reader amplify an error?

<a id="section-what-does-one-division-buy"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-coordinates-and-memory)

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

<a id="section-a-polynomial-reader"></a>

#### A polynomial reader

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-coordinates-and-memory)

<details>
<summary><strong>Why overlapping groups cannot save space</strong></summary>

Zero resets isolate each stored monomial, as in Theorem 15.6. Writing ones forces all of its subsets to be available too. Products of monomials on bits take unions of their index sets. To get the full term some $d$ available sets must cover all bits. Assign each bit to just one covering set. Its group and every subset of that group are available. The groups share only the empty subset.

A group of size $a$ costs $2^a-1$ beyond the constant. Moving a bit from a group of size $a$ to one of size $b\le a-2$ saves $2^{a-1}-2^b>0$. Thus the minimum requires balanced groups and no extra terms. Conversely, splitting any monomial across the groups realizes it with at most $d$ factors. Finally every function within error less than one of parity has positive correlation with parity. Under uniform independent bits, every term missing even one bit has zero correlation with parity.

</details>

Each layer of binary products can double the degree. For twelve bits the sequence of minimum widths is $4096,127,29,17,13$ at depths zero through four. This counts stored coordinates. Evaluating an arbitrary polynomial on them can still take a great deal of work.

If a particular switch changes much more often than the others, isolating it can be worth the extra storage. The [full argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Depth.md) gives a way to choose the groups from write frequencies. It also asks what changes if we only need correct answers for the next few edits.

<a id="section-the-gain-needed-for-parity"></a>

### The gain needed for parity

[Flip a bit in the attention lab](../docs/labs/head-gain.html). Begin with eight switches. All three circuits agree on every input. Now let each head make an error of at most one ten-thousandth. Two of the circuits can give the wrong sign.

In the first two circuits each head takes a weighted average. Its query is fixed. Each visible slot reads at most one bit and has value between $-1$ and $1$. Flipping that bit multiplies the slot's positive weight before normalization by at most $\kappa$ in either direction. The list of slots is fixed. The answer is a constant plus a linear combination of head outputs.

If the output weights are $w_j$, errors of size $\delta$ at the head outputs can add up to exactly $\delta\sum_j|w_j|$. Call the sum of absolute weights the **gain**. We are testing the worst error signs and treating the final mixing as exact.

[Rajaraman, Sundaram and Tesfaye](https://arxiv.org/pdf/2609.04046#page=5) settle how many heads parity requires when output gain is unrestricted. Put a price on amplification and the cheapest solution can use many more heads.

<a id="theorem-15-8"></a>

> **Theorem 15.8 · The price of an exact answer.** For $n\ge2$ and a finite $\kappa>1$, the smallest possible gain for exact signed parity in this model is
>
> $$
> G_*=2^{n-1}\prod_{j=1}^{n-1}\left(1+\frac{n}{j(\kappa-1)}\right).
> $$
>
> If each head can choose which bit value to favor at each position, this gain takes at least $2^{n-1}$ heads and that many suffice. With no constraint on gain, $n$ heads suffice and are necessary.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-coordinates-and-memory)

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

<a id="section-protection-from-a-second-layer"></a>

#### Protection from a second layer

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

---

<a id="study-8"></a>

# Study 8 · Noise through a stack or a tree
<a id="section-order-wiring-and-the-price-of-sharing-attention-keys"></a>

## Order, wiring and the price of sharing attention keys

Follow one distinction through a series of layers. If the clean result is the identity, it is tempting to ignore the intermediate states. Two reorderings below give exactly that result and still have different tolerances to noise. We then ask whether two computations should meet earlier in a tree or share an attention key.

<a id="section-shortcuts-and-sensitivity"></a>

#### Shortcuts and sensitivity

Think of a single fact needed twice. A sentence gives the name of a city. A much later sentence asks for its country. In between, the model processes several unrelated details. Two things must go right. The city must remain distinguishable from other cities. The later question must also be able to find it.

A **residual connection** gives a direct way to carry a state across depth. **Attention** gives a way to fetch information across positions, with the source selected by content. A transformer uses both. Neither alone guarantees reliable composition.

For a plain chain $h_{j+1}=F_j(h_j)$, small changes pass through a product of derivatives. If each stage retains 95% of a small change along its path, after a hundred stages the fraction left is $0.95^{100}\approx 0.00592$. An orthogonal map preserves length. A chain of a hundred such maps preserves it too.

A residual block writes $h_{j+1}=h_j+f_j(h_j)$. With a clean shortcut, setting the correction to zero reproduces the earlier computation. The derivative is $I+D f_j$. Both the signal going forward and the gradient going backward have an identity path. The learned branch can still cancel it. This is one reason to control the size of the updates and where normalization is applied.

Gradient size alone can mislead. In the original [ResNet experiments](https://arxiv.org/pdf/1512.03385), the authors saw healthy gradient norms in the deeper plain network, yet it had higher training error than the shallower one. A large gradient may point in an unhelpful direction.

<a id="section-following-a-distinction-through-a-stack"></a>

#### Following a distinction through a stack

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-noise-and-shared-computation)

<details>
<summary><strong>Why the extra cost is a sum of squares</strong></summary>

Take any final linear reader $w$ with $w^\top v_L=1$. At each cut $Q_j^\top w$ pairs to one with $v_j$. Its component parallel to $v_j$ is exactly $v_j/\|v_j\|^2$. The remaining component is perpendicular. The squared worst error is $\sum_j\|Q_j^\top w\|^2$ by Cauchy–Schwarz, attained by aligning the collection of errors with the pulled-back readers. Pythagoras gives the displayed expression.

Why can a nonlinear decoder do no better? Put $C=\sum_jQ_jQ_j^\top$. It is positive definite since $Q_L=I$. The minimum over readers is $1/(v_L^\top C^{-1}v_L)$, attained by a multiple of $C^{-1}v_L$. To move a clean final state $a v_L$ to zero, take $e_j=-a Q_j^\top C^{-1}v_L$. Their total squared norm is $a^2v_L^\top C^{-1}v_L$. At the largest allowed $a$, both $a$ and $-a$ can give exactly the same observation. No decoder can guarantee a smaller error on both.

</details>

The extra cost is zero precisely when each map between measured layers sends directions perpendicular to the current signal into directions perpendicular to the next signal. The [matrix version](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) treats several facts at once. For a nonlinear model the formula applies to a linearization at one example. A finite change of fact needs its own test.

<a id="section-same-blocks-different-order"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-noise-and-shared-computation)

<details>
<summary><strong>How to force a collision and prove it is the first</strong></summary>

The remaining coefficients after block $j$ sum to $-s_j$. Read $x+t z$ at the end. An error at block $j$ therefore enters with coefficients $(1,t-s_j)$. The maximum possible change is $\delta$ times the denominator above. A median minimizes that denominator. Below the threshold the original sign survives.

For the positive input, subtract $\delta_*$ in the first coordinate after each block. In the second coordinate subtract $\delta_*$ at the lower half of the sorted heights and add it at the upper half, ordering tied heights arbitrarily. For odd $L$ use zero at the middle rank. The second-coordinate errors sum to zero. Their effects on the reader all push toward zero. The final state is exactly the origin. Opposite errors take the negative input to the same point.

</details>

<a id="figure-shear_paths"></a>

**[Figure 15.2 · Which ordering amplifies a disturbance?](#figure-shear_paths)**

![For 64 steps of height ½ in runs of 1, 8 or 32, the median heights are 0.25, 2 and 8. The sums of absolute deviations are 16, 64 and 256.](figures/shear_paths.png)

All three paths return to zero. The longest runs give a total deviation of 256. Two answers can then collide at a quarter of the noise needed for alternating steps.

For alternating steps the heights are $1/2,0,1/2,0,\ldots$. Choose the midpoint $t=1/4$. All 64 deviations are $1/4$, so the first collision occurs at $1/(64+16)$. For runs of 32 the heights climb to 16 before descending. Grouping equally distant heights about 8 gives a total deviation of 256.

These are the two default orderings in the lab. Changing the order also changes the condition number on the positive spectrum of the training loss Hessian from $1.125$ to $22.375$ when every matrix entry is trainable and the model fits a specified squared-error task exactly. The [derivation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) gives the hypotheses and explains why this local calculation cannot predict an entire training run.

<a id="section-attention-paths"></a>

#### Attention paths

One head returns $u=\sum_i p_i v_i$, with $p$ the softmax of scores $s$. Its derivative separates into two parts,

$$
du=\sum_i p_i\,dv_i+\sum_i p_i(v_i-u)\,ds_i .
$$

The first part moves the contents of a source. The second changes which source is chosen. A question can reach a distant token in one step. If the weight on that token is tiny, that direct path may still carry very little.

Averaging alone can destroy the distinction we want. If two tokens each keep $90\%$ of their own scalar and take $10\%$ of the other, their difference is multiplied by $.8$ at every step. One useful design is to preserve the source and write the retrieved value into a separate workspace. Further depth earns its keep when a later operation reads that new value, perhaps to choose the next source.

There is also a reason to shrink some changes deliberately. The map $(3x-x^3)/2$ fixes both signs and has derivative zero at each. It suppresses small errors near either answer. That helps after a decision and can make learning through the decision difficult. The central question is **which differences should survive, which should be corrected, and where the next reader will look**.

<a id="section-the-order-of-the-computation"></a>

### The order of the computation

You have four bits. Check whether the first two agree and whether the last two agree. Return 2 if both tests pass and 0 otherwise. Each bit is an independent fair coin, so the mean squared answer is one.

If a branch has both bits of a pair, it can report a single verdict. If it has only the first bit, it has to tell us which bit it saw. Knowing that the branch has seen a bit is useless. The missing partner determines what the answer should be.

Write a table with the settings of one branch on the rows and all possible completions on the columns. Two settings may be identified precisely when their rows agree. In a tree of bilinear merges, the span of the columns gives the functions of those settings that the message has to carry. A rank-one table needs one coordinate. The two possible unmatched bits give independent rows and need two.

Now let every message have expected squared length at most one on clean inputs. Add independent centered noise with covariance $zI$ after every message, including the leaves. The root reports its answer without an extra disturbance. Choose the best possible weights for each tree, requiring the exact clean answer. [Change the noise and watch the best tree change](../docs/labs/selectivity.html).

<a id="theorem-15-11"></a>

> **Theorem 15.11 · When to finish a pair.** Among all bilinear binary trees on these four inputs, finish both pairs separately when $0<z<(\sqrt{17}-1)/8$. Above this threshold, finish one pair and read the other two bits one at a time. Both arrangements are optimal at the threshold. Their difference in mean squared error, chain minus balanced, is $z(1-z-4z^2)$.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-noise-and-shared-computation)

<details>
<summary><strong>How to compare every tree</strong></summary>

For this task a cut splitting $b$ pairs has rank $r=2^b$ and equal nonzero singular values after probability weighting. Each complete pair contributes a rank-one factor. Each split pair contributes a scaled identity. The [proof for general trees](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) shows that the optimal allocation on such a cut divides the unit power evenly among its $r$ required directions. In coordinates where the clean second moment is the identity, a disturbance then contributes $rz$ times the identity. The two children are independent. Their second moments multiply at a normalized merge, which has orthonormal rows.

So each leaf starts at $q=1+2z$. Multiply the child numbers at a merge and add $rz$, except at the root where we just multiply. Subtract the clean second moment, one, to get the squared error. Joining a matched pair gives $A=q^2+z$. Joining unrelated bits gives $q^2+4z$ and increases the cost. A triple always splits one pair. There are just two shapes, giving best errors $A^2-1$ and $(Aq+2z)q-1$. Subtraction gives the claim.

</details>

<a id="figure-message_trees"></a>

**[Figure 15.3 · When does a deeper tree give a smaller error?](#figure-message_trees)**

![In a bilinear tree on four independent bits, compare two completed pairs, a chain starting with one completed pair, and two crossed pairs. The answer is 2 when both comparisons hold and 0 otherwise.](figures/message_trees.png)

Finishing both pairs first wins at z = 0.1. The chain wins at z = 0.5. Splitting both pairs in the first merges requires width four and loses at both noise levels.

For example, at $z=0.1$ the leaf factor is $q=1.2$. Completing a pair gives $A=1.54$. The first tree has error $1.54^2-1=1.3716$. At $z=0.5$, $q=2$ and $A=4.5$. Now the chain gives $(4.5\cdot2+1)2-1=19$, $0.25$ less than the first tree.

The deeper tree has to keep an unfinished comparison alive. What does it gain? Errors from parallel branches can multiply when they meet. An error on an ancestor of another noisy node adds to the earlier error, without multiplying it. Thus any one product of errors uses a set of nodes in which no node is above another. Such a set is called an **antichain**. A chain has fewer places for products of errors to arise, at the cost of carrying the unfinished comparison.

With $m$ pairs the first change happens at a variance asymptotic to $\log(11/6)/(5m)$. Even a small disturbance per message can matter on a large task. A second example in the [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) needs only width two for exact computation. A different tree using width four beats every width-two tree under noise.

<a id="section-recovering-the-wiring-from-a-trained-network"></a>

#### Recovering the wiring from a trained network

Consider two messages $(u,a)$ and $(v,b)$, with $a=b=0$ on every clean input. The reader returns $uv+2ab$. If you change $a$ alone, nothing happens. The same goes for $b$. Change them together and you discover an interaction that none of the clean examples revealed.

<a id="theorem-15-12"></a>

> **Theorem 15.12 · The sibling test.** In a bilinear tree computing a nonzero finite task exactly, assume independent, full-support inputs and independent centered isotropic disturbances of positive variance at every nonroot message. For each message, project its clean coordinate functions onto the required task functions using the input probabilities. Call the span of the resulting message vectors its active space. The excess noise cost from reading outside those spaces vanishes exactly when every sibling pair passes one test. Replacing the two messages by arbitrary vectors must give zero output whenever either replacement is perpendicular to its active space, for every clean outside setting.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-noise-and-shared-computation)

<details>
<summary><strong>Why testing neighbors can detect distant interactions</strong></summary>

Expand the output in the added errors. Each product involves branches with no ancestor relation. Different products are orthogonal in expectation because some centered disturbance occurs in only one of them. In each product the part of its coefficient tensor outside the product of the active spaces contributes a separate squared norm, weighted by the corresponding variances.

Vanishing of all those terms implies the sibling test. Conversely, passing each sibling test also places each single-message reader in its active space, by inserting the other sibling's clean value. These readers span the active space by the task rank at that cut. Thus pulling any active reader back through a merge puts it in the tensor product of the two child spaces. Begin with the entire output space and repeat down the tree. Every product coefficient has the required support. The [full derivation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) gives a second-moment calculation that avoids listing the products.

</details>

An audit can separate three costs. Did the message leave power unused or spend it on an irrelevant function? Did it distribute the remaining power poorly among the necessary functions? Did a later merge read noise from an extra direction? In this model a minimum-width network can remove all three costs at once. Weight sharing, extra paths and nonlinear decisions can change the answer.

<a id="section-heads-that-can-share-keys"></a>

#### Heads that can share keys

A query decides between two visible keys using their score difference. That difference equals the log ratio of the two attention probabilities, with any fixed bias accounted for. What would it cost to have two heads use the same keys?

Pick a reference key $k_0$. A **key contrast** is a difference $k_i-k_0$. In each head $h$, make a table with one row for each possible query $x$ and one column for each contrast $i$, ordered the same way across heads. Enter every dot product before the usual division by $\sqrt d$. Assign positive probabilities $p_h(x)$ to all queries and positive probabilities $p(i)$ to all contrasts, using the same contrast probabilities in every head. The weighted table is
$$M_h[x,i]=\sqrt{p_h(x)p(i)}\,q_h(x)^\top(k_i-k_0).$$
The matrix $M_h^\top M_h$ records how the different comparisons vary together across queries. If we include all pairs instead, the differences must agree with one another. For example, the score for $i$ against $j$ must equal the score for $i$ against 0 minus the score for $j$ against 0.

<a id="theorem-15-13"></a>

> **Theorem 15.13 · Sharing keys without an extra noise cost.** Fix width $d$, positive head weights and the product grid just described, with common contrast probabilities. Allow arbitrary query and key tables that preserve the clean scores of these comparisons. Give the query and key difference independent centered isotropic noise with fixed positive variances, common across heads. A group can share keys exactly if its vertically stacked score table has rank at most $d$. Among feasible groups, the optimal average squared error in log attention odds equals the separate optimum exactly when all $M_h^\top M_h$ agree.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-noise-and-shared-computation)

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

---

<a id="study-9"></a>

# Study 9 · Commands that force a shared path
<a id="section-continuous-bottlenecks-and-updates-seen-only-at-the-end"></a>

## Continuous bottlenecks and updates seen only at the end

A working circuit exhibits one way to solve a task. To show that the task forces part of the circuit, we have to rule out the alternatives. The continuous proofs use [Borsuk–Ulam](https://www.ias.edu/sites/default/files/Imre%20Leader%20Lecture%20Notes.pdf#page=7) to force two inputs to share a message. The finite-alphabet version uses counting. Both arguments depend on what the machine is allowed to carry from step to step.

<a id="section-two-paths-and-three-commands"></a>

### Two paths and three commands

Give a machine three numbers, say $(3,5,2)$. A command asks it to double one number and leave the others alone. The machine has two paths. A **shared path** does the same calculation for every command. The other gets to send **one real number** through a continuous encoder that can inspect all three inputs. A decoder turns that number into a correction, which the machine adds to the shared result.

Ask it to double the first number. One solution copies $(3,5,2)$ and adds $(3,0,0)$. Another starts at $(6,10,2)$ and subtracts $(0,5,0)$. The first machine reads the requested number. The second reads its neighbor. Both can handle either of the first two commands on every input.

[Try the third command](../docs/labs/overlap.html). For the second machine to produce $(3,5,4)$ it needs the correction $(-3,-5,2)$. As the input varies, those three numbers vary independently. One continuous number cannot carry them all.

Could a more ingenious shared calculation survive all three commands?

[Block and colleagues](https://proceedings.neurips.cc/paper_files/paper/2025/file/369d5d79908d1f7d4b4ac42e68037a13-Paper-Conference.pdf#page=8) analyze identification with low-rank linear adaptations. Here even a nonlinear encoder has to fit the selected block into exactly its own number of real coordinates.

<a id="theorem-15-14"></a>

> **Theorem 15.14 · Three commands force the shared computation.** Let $x$ consist of at least three independently variable blocks of $r$ real numbers each. Command $i$ must double block $i$ and leave all others unchanged. Suppose the answer always has the form
>
> $$
> H(x)+D_i(E_i(x)),\qquad E_i(x)\in\mathbb R^r,
> $$
>
> with $H(0)=0$ and continuous $E_i$. Then $H(x)=x$. Each $E_i$ is an invertible recoding of the requested block alone, with the inverse defined on the code's image. The statement holds on the full real space or a product of open balls about zero.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-noise-and-shared-computation)

<details>
<summary><strong>Why the third command removes every alternative</strong></summary>

Subtract the answers for commands $i$ and $j$. The shared result cancels. The two codes together tell us both $x_i$ and $x_j$. They have exactly enough coordinates to carry those two blocks.

Fix the other blocks. The map from the two requested blocks to their pair of codes is a continuous injection in dimension $2r$. The invariance of domain theorem says that a continuous injection between open sets of the same Euclidean dimension has open image. Here each code pair therefore has a neighborhood of attainable code pairs. Vary the remaining blocks a little. The resulting code pair is still in the original slice's image. Since the two requested blocks are determined by that code pair, its preimage on the original slice must be the original point. Thus the code pair is unchanged. Connectedness extends this conclusion to every setting of the other blocks.

Now pair $i$ first with $j$ and then with a third index $k$. The code $E_i$ depends only on $(x_i,x_j)$ and only on $(x_i,x_k)$. It must depend on $x_i$ alone. The difference $H(x)-x$ can therefore be calculated from any one block alone. The blocks vary independently, so the difference is constant. The anchor makes it zero. The correction recovers the requested block, proving the last assertion.

</details>

The three commands identify the function computed by the common path in every exact implementation with these resources. An identity function could still be implemented by several operations. Without the anchor, a constant can move between the branches. On a finite input list a lookup table can defeat the dimension argument.

If the small reader is a weighted average of the original blocks, with nonnegative weights summing to one and the same allowed range in every block, try an input where all blocks equal $z$. The reader has to return $z$. Since it depends only on the requested block, it must return that block on every input. When that block lies outside the convex hull of all the others, the entire weight has to land on it. We can identify the retrieved value more often than we can identify the weights.

[The general three-task test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) uses ranks of observable differences to decide whether an arbitrary common function is unique for three feasible linear tasks. It also gives a stability estimate for imperfect doubling.

<a id="section-the-finite-version"></a>

#### The finite version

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

<a id="section-what-one-extra-symbol-buys"></a>

#### What one extra symbol buys

With only commands 1 and 2, take $H(x)=x+P_1x+P_2x$. A branch reads the other block and subtracts it. On the binary cube, command 3 would then require eight different correction values.

With three commands on binary inputs and just **one extra symbol per branch**, take $H(x)=x$ except at $(1,1,1)$ where $H(1,1,1)=(0,0,0)$. Each branch sends its addressed bit on ordinary inputs and symbol 2 on the exception. At symbol 2 the decoder returns $(1,1,1)$ plus a unit vector in the requested coordinate. This gives the correct answer even on the exception. The shared calculation now differs from the identity despite the anchor $H(0)=0$. A branch with two bits of physical storage can implement this example. The [binary check](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/recordings/cube.py) uses the same construction with its exception at the origin. There $H(0)=(1,1,1)$, and the third symbol subtracts that vector.

A vector of 128 floating-point numbers has far more than two possible values. Applying the conclusion to a neural cache would require a separate bound on distinguishable messages. The same program enumerates the necessary two-message condition on all 255 nonempty subsets. Passing that condition alone does not construct decoders.

[Check the eight inputs and the message counts](../docs/records.html#three-finite-commands).

<a id="section-recovering-an-update-from-a-final-state"></a>

#### Recovering an update from a final state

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-noise-and-shared-computation)

<details>
<summary><strong>Compare two windows sharing all their middle steps</strong></summary>

Call the difference between the actual step and its intended update its error. We can arrange for any two chosen transitions to be the first and last steps of a word of length $L+1$. Fix the first transition. Set all middle increments to zero except the last middle increment. The first $L$ steps give a continuous map of that free increment within a bounded distance of a translation. To see why this reaches every state, write the map as $z\mapsto z+c+e(z)$, with $\|e(z)\|\le\varepsilon$. For any target $y$, the continuous map $z\mapsto y-c-e(z)$ carries the closed ball of radius $\varepsilon$ about $y-c$ into itself. Brouwer's fixed point theorem gives a point with $z+c+e(z)=y$. Aim it at the start of the chosen last transition.

Subtract the error sums on the two overlapping windows of length $L$. The middle errors cancel. Any two step errors are therefore within $2\varepsilon$ of each other. Comparing one step with the average along a word starting there gives the bound $(2-1/L)\varepsilon$. This settles $L=2$ and shows that varying one increment can reach any next state by the same fixed point argument.

For $L\ge3$ let $h$ be the error on a chosen step from $x$ to $y$, $c$ on a return to $x$ and $t$ on a loop at $x$. The three sums $A=h+(L-1)t$, $B=2h+c+(L-3)t$ and $C=c+(L-1)t$ each come from a legal word of length $L$. Use $Lh=A+(L-1)(B-C)/2$ and the triangle inequality. The [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) constructs examples attaining the bounds.

</details>

At zero error the update must add the requested increment. The task can specify that increment by giving the address of a packet and asking the machine to add or subtract its contents. The theorem uses every starting state and arbitrary real increments. Neither a single prompt nor successful training at one sequence length establishes those hypotheses.

<a id="section-overlapping-paths"></a>

#### Overlapping paths

Suppose a reader gets two averages of packets $u$ and $v$. The first is $3u/4+v/4$. The second is $u/4+3v/4$. Multiply the first reading by $1.5$ and subtract half the second. The unwanted packet cancels.

Now add disturbances of size at most $0.05$ to the two reads. If each can change separately, the worst error in that calculation is $0.10$. If both inherit the very same disturbance, the two coefficients combine to one and the error is $0.05$.

The rule for a linear graph is to **give each original packet or disturbance one column**. At a merge add the incoming coefficient rows with their local weights. A copied value keeps its column on every path. Only after the paths have met do we measure its effect. A pair of indistinguishable inputs can then certify that a proposed reader is optimal.

For nonlinear merges we can instead ask which possible future answers the entire live state must determine. Advancing a step restricts the list to futures beginning with that step. This one rule explains why the timing of a question matters. To return $x+v_j$ or $x-v_j$ after the sign arrives, the state must support both answers. Their half-sum gives the old register $x$, and their half-difference gives $v_j$. For independently variable $d$-dimensional packets, continuous encoding needs $2d$ coordinates at that cut if the address is known. If any of $n$ addresses could still be requested, it needs $(n+1)d$. Count every bypass and cache that can still supply the answer.

The [composition note](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Channels.md) gives the full rule for finite controls, a test for a prescribed graph and a path bound that does not deteriorate with depth. The rule distinguishes a value traveling along several paths from several independently chosen values.

---

<a id="study-10"></a>

# Study 10 · Two reads and a late sign
<a id="section-attention-limits-storage-graphs-and-the-cost-of-avoiding-a-c"></a>

## Attention limits, storage graphs and the cost of avoiding a common cell

[Study 9](#study-9) required a copy of an old register and a new packet whenever a sign known later might ask for their sum or their difference. Here the machine can see the address first. We will limit either how sharply it can weight the packets or how many cells it can read. Those restrictions lead to different answers.

<a id="section-two-heads-and-a-requested-address"></a>

#### Two heads and a requested address

In Theorems 15.16–15.18, the packet and cell dimension satisfies $d\ge 1$.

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-addresses-and-approximation)

<details>
<summary><strong>Why extra heads cannot beat this bound</strong></summary>

With one head put weight $A$ on the target and divide the result by $A$. With two heads give the target weights $A$ and $B$, sharing the remaining weight equally among the distractors in each. If the readings are $Y_A,Y_B$, the estimate $((1-B)Y_A-(1-A)Y_B)/(A-B)$ cancels the distractors. These constructions give the stated bounds. Guessing zero costs at most one.

For a matching lower bound call the claimed error $t$. Put the requested packet at $tu$ for an arbitrary unit direction $u$. With one head sweep all distractors together from $-u$ to zero. The coefficient along $u$ starts at most $At-(1-A)\le\eta$ and ends nonnegative, so somewhere a disturbance can bring the reading to zero.

With two or more heads put every distractor at $-tu(A+B)/(2-A-B)$. These vectors fit in the ball since $A+B\le1$. Every possible head has target weight between $B$ and $A$. Thus every reading has length at most $t(A-B)/(2-A-B)\le\eta$. All can be erased. Opposite unit directions now give identical observations and opposite targets of length $t$.

</details>

With no noise and a finite ratio greater than one, two heads can recover the exact packet even though neither head puts all its weight on the target. They can do it by subtraction. With noise the price of that subtraction matters. The [proofs and tests](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) cover different budgets per head and specify when optimal heads must take opposite extremes. Actual Transformers also learn value projections and share parameters across positions. Those additional constraints need their own tests.

<a id="section-reconstructing-a-shared-path-from-two-reads"></a>

#### Reconstructing a shared path from two reads

Give the machine an old value $x$ and three numbers $a,b,c$. Let it fill four cells with any continuous functions of those four numbers. Ask for B. The machine can open two cells. It can choose the second after seeing the first. **Only then** do we tell it whether we want $x+b$ or $x-b$. The other cells are now out of reach.

If $x=10$ and $b=3$, the possible answers are 13 and 7. Their average is 10. Half their difference is 3. So before the sign arrives those two cells must already determine both values.

Draw a dot for each cell and an edge for each pair the machine reads. [Try a star, a chain and a triangle](../docs/labs/cells.html). Where did we tell the machine which dot should be the old value?

<a id="figure-read_graphs"></a>

**[Figure 15.4 · Which two cells can a request use?](#figure-read_graphs)**

![The requests need (x, a), (x, b) and (x, c). A star has a center shared by all three. A chain has two shared cells. A triangle has three.](figures/read_graphs.png)

Exact recovery forces a private cell for each requested value. With four cells and three requests, only the star has a private end on every edge.

<a id="theorem-15-17"></a>

> **Theorem 15.17 · Two reads force a star.** Let $x,v_1,\ldots,v_n$ be independently variable real vectors of dimension $d$, with $n\ge2$. A continuous encoder fills $n+1$ cells of $d$ coordinates each. Given $i$, a deterministic reader may inspect at most two cells before learning the sign. Its only data come from those reads. If it always returns $x\pm v_i$ exactly, the pairs are fixed across inputs. After renaming cells, request $i$ always reads cells $0$ and $i$. Cell $0$ depends only on $x$. Cell $i$ can depend only on $(x,v_i)$.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-addresses-and-approximation)

<details>
<summary><strong>How two reads leave only one possible graph</strong></summary>

The two possible answers recover $(x,v_i)$. Together the requests recover the entire input. By invariance of domain, storage is a homeomorphism onto an open region of the cell space.

Fix an input and one request. Vary all the unread cells slightly, keeping the read values fixed. The reader takes exactly the same steps. Inverting storage gives inputs with the same $(x,v_i)$. At most $(n-1)d$ coordinates can vary independently there. So the reader must open two distinct cells. The dimensions now match. Invariance of domain again says these variations cover a neighborhood within the set of inputs fixing $(x,v_i)$.

Thus the entire read transcript is locally constant on that set. The set is connected, so the transcript is constant there. Why must the *pair of indices* also stay fixed when $(x,v_i)$ changes? For each unread cell we just found a change of the other inputs that moves it. By continuity the same change still moves it at nearby inputs. A read cell could never move that way. Hence all unread cells remain unread nearby. Connectedness gives one pair throughout.

Now a cell shared by two requests can depend only on their common input $x$. No edge can have two shared ends, since then it could never supply its own $v_i$. Choose one private end per edge. These consume $n$ distinct cells. Every other end must be the one remaining cell.

</details>

The graph alone leaves room to mix the stored values. Both $(x,a+x,b+x,c+x)$ and $(2x,a,b,c)$ work. Can the task rule out the mixing? Add a request for $a\pm b$ and one for $b\pm c$, each with the same timing. Every value now appears with at least two different partners. A cell used with two partners can depend only on that one value. The [general proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) shows why the same renaming of cells works across every request. This is one way to design tasks that make individual features identifiable.

The same argument leads to a practical test for more general linear requests. Count how many independent real numbers each request needs. Suppose the read budget equals that count for every request. If a continuous encoding with adaptive reads can solve them all exactly, a suitable **linear encoding with fixed read sets** can do it too, even with extra cells. The storage map may have to change. The [rank test and construction](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) use intersections of the spaces of requested measurements. The [technical proof for extra cells](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Adaptive.md) explains how to remove the assumption of smoothness.

<a id="section-a-chain-in-place-of-a-star"></a>

#### A chain in place of a star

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-addresses-and-approximation)

<details>
<summary><strong>Why a cycle fails and a chain must amplify</strong></summary>

Any $s$ requests together must approximate $x$ and their $s$ values, by the average and half-difference trick. A cycle gives only $s$ cells. Borsuk–Ulam on the boundary of the product of $s+1$ unit balls gives opposite inputs with identical readings. At least one block has norm one, ruling out error below one. Conversely, choose a root in each tree, store $x$ there and add a tiny multiple of the next packet as you move along each edge. The difference recovers that packet. The parent's accumulated error can be made arbitrarily small on a finite tree.

At zero error a fixed read pair determines $(x,v_i)$. Fixing all other packets gives a continuous injection of the two open balls into a space of the same dimension. The open-image argument of Theorem 15.14 makes those two cells independent of the other packets, first in the interior and then by continuity on the boundary. A cell shared by two requests depends only on $x$. No request can have two shared ends and still recover $v_i$. This leaves disjoint stars. Conversely, store $x$ at each center and the corresponding packet at each leaf.

For the gain bound, change the middle packet between two opposite unit vectors with everything else zero. Each endpoint is used by another request. That other request has exactly enough space for its own two blocks. The [collision argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) bounds each endpoint's movement by $2K\varepsilon$. The answer to the middle request must move by at least $2-2\varepsilon$ and can move by at most $2LK\varepsilon$. Rearranging gives the bound.

</details>

The chain above has $K=1+\delta$ and $L=1/\delta$. It attains the leading constant as $\delta$ tends to zero. A useful experiment is to test accuracy again after a controlled perturbation of the stored values.

<a id="section-one-more-command-fixes-the-update"></a>

#### One more command fixes the update

There is a different way to expose a hidden computation. Run a fixed sequence of commands and read the result. Run it again with **one more command**. In both runs the machine starts from the same input. Suppose we can do this for every initial value. We never observe the intermediate states inside either run.

<a id="theorem-15-19"></a>

> **Theorem 15.19 · One more command.** A machine encodes $x\in\mathbb R^d$ into a hidden state of exactly $d$ real coordinates. It uses the same update $F_a$ whenever command $a$ appears and the same final reader $D$. Encoding, updates and reading are continuous. Each command is supposed to add a known vector $v(a)$. Suppose the final error is at most $\varepsilon$ for one fixed prefix and for that prefix followed by any one command, uniformly over all $x$. Then for every hidden state $s$ and every command,
>
> $$
> \|D(F_a(s))-D(s)-v(a)\|\le 2\varepsilon.
> $$
>
> At zero error $D$ is a homeomorphism and $F_a(s)=D^{-1}(D(s)+v(a))$.
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-addresses-and-approximation)

<details>
<summary><strong>Why one extra step reaches the whole state space</strong></summary>

Let $f(x)$ be the hidden state after the fixed prefix and $w$ its intended total increment. At zero error $(D-w)f$ is the identity. Hence the image of $f$ is open by invariance of domain and closed as the fixed set of $f\circ(D-w)$. It is the whole state space. The [bounded-error proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) shows that $f$ is still onto for any finite uniform error on the full space.

Choose $x$ with $f(x)=s$. The two final predictions are within $\varepsilon$ of $x+w$ and $x+w+v(a)$. Subtraction gives the bound. At zero error the first equation also supplies the inverse of $D$. To see sharpness, add a fixed bias of $2\varepsilon$ in one unit direction at each step and subtract $(2m+1)\varepsilon$ in that direction at the end, where $m$ is the prefix length.

</details>

Put the two experiments together. A command supplies fresh values, selects an address and eventually reveals a sign. At zero error, Theorem 15.19 identifies an additive update in the reader's coordinates. If the machine prepares the step in the cells of Theorem 15.17 before seeing the address and has no other data path, the late sign also identifies which cells it must read. The only addition we specified was in the answers. The internal arithmetic, the encoding of each value and the physical implementation of the reads were left open.

These guarantees concern the stated continuous models. A cache accessible outside the counted cells, a reader that can inspect every key for free, or an experiment limited to a finite set of prompts changes the argument.

<a id="section-sources-and-contributions-for-chapter-15"></a>

#### Sources and contributions for Chapter 15

**What we contribute.** In Chapter 15 we use balancing to choose coordinates at a transformer layer (15.1). Study 5 gives a placement rule for nested feature spaces and a minimum-energy construction for two readers (15.2–15.3), including how to recover the cost of storing the raw features. In the handwriting experiment the improved gain bound certified no additional median decisions.

The edit theorem counts directions of unavoidable error (15.4). The companion notes give the tree test and the example with integer coefficients. The loop test uses the exposed axes of a tensor (15.5). The write results (15.6–15.7) compare readout rules for a memory with exact linear updates.

For 15.8, the head count is due to Rajaraman, Sundaram and Tesfaye. We calculate the largest parity coefficient, the resulting gain, optimal settings and error budgets for a tree. The stack results (15.9–15.10) apply estimation and reachability to readers and residual updates. The tree and attention results (15.11–15.13) concern wiring, a local test for unwanted responses and the cost of sharing keys under specified noise models.

The last group (15.14–15.19) asks when commands force a common path, an additive update or a particular read pattern. The finite version after 15.14 uses a product distribution and a common set of successful inputs. The formal checks cover future equivalence, distinguishing words, the combinatorial covering bound and the finite star count after the topological step. Priority for the specific formulations is unsettled.

**Choosing a representation**

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [15.1](BOOK_HIDDEN_INFORMATION_COMPLETE.md#theorem-15-1) | [Minimum roundoff](https://doi.org/10.1109/TCS.1976.1084254), [balancing](https://doi.org/10.1109/TAC.1981.1102568) and [equalization](https://proceedings.mlr.press/v80/mianjy18b/mianjy18b.pdf#page=3) | Choose coordinates for noise, then compare the deletion cost before and after mixing |
| [15.2](#theorem-15-2) | [Hall’s theorem](https://doi.org/10.1112/jlms/s1-10.37.26) | Assign rank to the layers that can still supply it |
| [15.3](#theorem-15-3) | [Douglas factorization](https://doi.org/10.1090/S0002-9939-1966-0203464-1) and [Holevo–Helstrom](https://cs.uwaterloo.ca/~watrous/TQI/TQI.3.pdf#page=5) | Realize a minimum-trace bound at the minimum bank width |
| [15.4](#theorem-15-4) | [Distributed alignment](https://proceedings.mlr.press/v236/geiger24a.html) and [subspace connectivity](https://drops.dagstuhl.de/storage/00lipics/lipics-vol107-icalp2018/LIPIcs.ICALP.2018.80/LIPIcs.ICALP.2018.80.pdf) | Minimize the dimension of measured errors, including oblique edits |
| [15.5](#theorem-15-5) | [Local orthogonality](https://arxiv.org/pdf/1310.4473#page=1) and [multilinear centers](https://arxiv.org/pdf/2110.07915#page=1) | Use symmetric equations on a connected set of exposed pairs |

**Writes and noisy messages**

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [15.6](#theorem-15-6) | [Invariant observables](https://arxiv.org/pdf/1510.03007#page=1) | Count the monomials forced by all resets of a reciprocal function |
| [15.7](#theorem-15-7) | [Generators by unions](https://people.math.ethz.ch/~sudakovb/disjoint-unions.pdf#page=1) | Use both writes to force closure under subsets and identify equality cases |
| [15.8](#theorem-15-8) | [Degree obstruction](https://arxiv.org/pdf/2605.12171#page=1) and [head hierarchy](https://arxiv.org/pdf/2609.04046#page=5) | Minimize gain with bounded weight ratios, then count heads at that gain |
| [15.9](#theorem-15-9) | [Reachability](https://web.stanford.edu/class/archive/ee/ee263/ee263.1082/lectures/contr2.pdf) and [least squares](https://instruct1.cit.cornell.edu/courses/econ620/Beamer_Lec11.pdf) | Price the use of a common final reader |
| [15.10](#theorem-15-10) | [Support functions](https://skoge.folk.ntnu.no/prost/proceedings/ifac2008/data/papers/0569.pdf) | Compute the collision threshold by a median |
| [15.11](#theorem-15-11) | [Hierarchical ranks](https://doi.org/10.1137/090764189) and [conditioning](https://arxiv.org/pdf/2001.01191#page=1) | Find the variance where the best four-input tree changes |
| [15.12](#theorem-15-12) | [Nested tensor spaces](https://doi.org/10.1007/s00041-009-9094-9) | Detect use of inactive directions with a test on siblings |
| [15.13](#theorem-15-13) | [Grouped queries](https://arxiv.org/pdf/2305.13245#page=1) and [factor penalties](https://arxiv.org/pdf/1410.2596#page=2) | Distinguish rank feasibility from equality of the noisy optima |

**Commands and addresses**

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [15.14](#theorem-15-14) | [Three linear tasks](https://proceedings.neurips.cc/paper_files/paper/2025/file/369d5d79908d1f7d4b4ac42e68037a13-Paper-Conference.pdf#page=8) and [invariance of domain](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=91) | Use a saturated continuous code to identify the shared map |
| [15.15](#theorem-15-15) | [Brouwer’s fixed point theorem](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=62) | Reach the desired middle state and compare overlapping windows |
| [15.16](#theorem-15-16) | [Index retrieval](https://arxiv.org/pdf/2406.09347#page=1) and [fixed coefficients](https://arxiv.org/pdf/2612.03155#page=10) | Allow packet-dependent weights and adversarial reading errors |
| [15.17](#theorem-15-17) | [Read certificates](https://arxiv.org/pdf/1404.5743#page=4) and [continuous dimension](https://arxiv.org/pdf/2610.13881#page=13) | Deduce a star even when the second read may be adaptive |
| [15.18](#theorem-15-18) | [Nonlinear widths](https://gwern.net/doc/cs/algorithm/1989-devore.pdf#page=6) and [Borsuk–Ulam](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=93) | Separate forests from stars and price a shared edge |
| [15.19](#theorem-15-19) | [Topological automata](https://www.numdam.org/item/ITA_1974__8_3_73_0.pdf#page=5) and [invariance of domain](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=91) | Turn one extra tested step into a bound at every state |

[Derivations and checks for Chapter 15](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/15.md)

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
- [Block et al., Theorem 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/369d5d79908d1f7d4b4ac42e68037a13-Paper-Conference.pdf) establish three-task identification under linear positive-semidefinite low-rank adaptations. Theorem 15.14 allows continuous nonlinear encoders. The bottleneck proofs use [invariance of domain](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=91) and the [nonlinear width argument of DeVore, Howard and Micchelli](https://gwern.net/doc/cs/algorithm/1989-devore.pdf).
- [Bhattamishra et al.](https://arxiv.org/abs/2406.09347) and [Kozachinskiy, Opazo and Urrutia](https://arxiv.org/abs/2607.22361) study indexing under resource constraints. [Ran-Milo](https://arxiv.org/abs/2603.11487) studies forced sinks in a trigger task. [Guo et al., Lemma 9](https://arxiv.org/abs/2612.03155) give a fixed-coefficient retrieval result.
- The composition notes draw on [linear optimal recovery](https://arxiv.org/abs/2512.20826), [tensor trains](https://doi.org/10.1137/090752286), [linear switched systems](https://arxiv.org/abs/1103.1343), [shared-variable tensor circuits](https://arxiv.org/abs/2209.07410) and [network function computation](https://arxiv.org/abs/1501.01084).
- [Wang and Yin, Definition 1](https://arxiv.org/pdf/1404.5743#page=4) define certificates in the cell-probe model. [Jenkinson Alvarez, Lemma 11](https://arxiv.org/pdf/2610.13881#page=13) gives the continuous memory dimension bound. The new arguments use [invariance of domain](https://pi.math.cornell.edu/~hatcher/AT/AT-doublepage.pdf#page=91) and [Borsuk–Ulam](https://www.ias.edu/sites/default/files/Imre%20Leader%20Lecture%20Notes.pdf#page=7).
- The general linear read test uses [Rado's theorem](https://page.math.tu-berlin.de/~felsner/Lehre/SemMatS/Literatur/Schrijver-41%3AMatIntersection.pdf#page=3). The design of requests to isolate individual values leads to [Spencer's completely separating systems](https://www.sciencedirect.com/science/article/pii/S0021980070800382). [Ehrig and Kühnel](https://www.numdam.org/item/ITA_1974__8_3_73_0.pdf#page=5) study topological automata and their realizations.

##### Project records

- [Gnomon, What can the task tell us about the wiring?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) and its [technical supplement](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Adaptive.md) give the two-read proof, linear replacement result and update classification. The [graph step in Lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Star.lean) covers the finite counting argument.
- [Gnomon, When must a network carry the input and choose a source?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) proves the shared-function and tied-block results, the timing law and the bounded-mixture optimum.
- [Gnomon, Composition when paths overlap](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Channels.md) treats graph realizability, finite-control state widths, routing and repeated disturbances.
- [Gnomon, What should a network keep?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) gives the exact tree optimum, the sibling test, the matching and graph examples and the shared-key calculation.
- [Gnomon, What has to survive composition?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) derives the matrix decomposition, exact order bounds, local curvature example and attention test.
- [Gnomon, The price of multiplying later](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Depth.md), [the gain calculation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/AttentionGain.md), [optimal shared settings](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Tied.md) and [composing gates](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Gates.md) give the models, proofs and checks.
- [Gnomon, What does one division buy?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Writes.md) gives the Boolean write theorem, the error bounds and checks. [Which blocks survive a loop?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Rings.md) gives the cycle witnesses and corrected test.
- [Gnomon, What has to stay together?](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Structure.md). Includes a rank test, exact finite checks and connections to earlier results.
- [LocalSymmetry / Gnomon (2026), Gnomon Operator-Quotient Quantization & Architecture Efficiency Theory, v2](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/operator-quotient-gauge-quantization/GNOMON_OPERATOR_QUANTIZATION_THEORY.md). Our working paper gives Q.3 and Q.3b and credits the digital filter and balancing literature. The chapter develops the reader placement and energy questions separately.
- [LocalSymmetry / Gnomon (2026), Protected bank experiment](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/protected_bank.py). Provides the construction for the two-reader calculation and numerical checks.

---

<a id="study-11"></a>

# Study 11 · One set of indices for two passes
<a id="section-rounding-errors-alternating-tables-and-a-shared-reader"></a>

## Rounding errors, alternating tables and a shared reader

In [Chapter 18](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-18), the same stored error could double or disappear on a second pass. Sharing an index raises two design questions. Could the two passes use different numbers at that index? And if they share a smaller bank, which scores must remain available to each pass?

<a id="section-equal-angles-and-different-work"></a>

#### Equal angles and different work

For nonzero states $h,h'$ with angle $\theta$, the law of cosines separates a change in length from a change in direction.
$$\|h'-h\|^2=(\|h'\|-\|h\|)^2+2\|h\|\|h'\|(1-\cos\theta).$$
For instance, with equal lengths the second term accounts for the entire step. The direction of the turn could still be different for every input.

Our `EXT-5` scan grouped the 64 layers of `Qwen/Qwen3.8-27B` into 16 consecutive blocks of four. For middle blocks `M04` through `M11` we measured angular shares from 88.8% to 98.2%. Block `M_9` had a share of 98.20% and a turn of $24.18^\circ$. Early and late blocks showed larger changes in length or in vocabulary scores. The scan motivates looking at middle blocks. The summary does not specify how the shares were averaged. Nor does the scan test whether two such blocks implement interchangeable maps.

For a simple version of the storage obstruction, suppose one reader needs $r$ independent scores and a second needs $r$ more in a disjoint row space. A shared linear bank must have width at least $2r$ by the stacked rank in Theorem 15.3. An angle measured on one trajectory cannot tell us that rank. We will return to this question using saved reader matrices.

<a id="section-errors-from-the-same-weights"></a>

#### Errors from the same weights

Let $e$ be a shared weight perturbation. The Jacobian $J_s$ describes the effect at the final output of changing just the copy used at pass $s$. The chain rule includes all later passes in $J_s$. To first order, the total change is $\sum_{s=1}^T J_s e$. Write $v_s=J_s e$ and assume at least one $v_s$ is nonzero.

When the contributions consistently reinforce one another, we see **coherent error**. The **coherence ratio** compares the actual squared length of this sum with the sum of squares.
$$\mathcal R_T=\frac{\|\sum_s v_s\|^2}{\sum_s\|v_s\|^2}=1+\frac{2\sum_{s<t}\langle v_s,v_t\rangle}{\sum_s\|v_s\|^2}.$$
The ratio lies in $[0,T]$ by Cauchy–Schwarz. The lower endpoint means complete cancellation. At the upper endpoint every $v_s$ is the same vector. A value of one means the cross terms sum to zero, even if individual terms are large. This is the shared-use calculation of Chapter 17 with a pass index in place of a tensor index.

For four uses of `M_9` at 3 bits, we measured $\mathcal R_4=2.548$ for tied errors and $1.023$ for independent passes. The ratio of these two statistics is 2.49. Comparing absolute losses also requires the denominator in each experiment.

An early test (`EXT-14A`) alternated two stochastic 3-bit approximations. Relative to the tied 3-bit baseline, we measured an 81.2% reduction in excess negative log likelihood (NLL). The two approximations took 4.58 bits per weight after packing. They incurred about 4.5 times the KL divergence of ordinary deterministic rounding at 4.00 bits per weight. This suggests a different question.

<a id="section-two-passes-with-the-same-indices"></a>

### Two passes with the same indices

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-repeated-computation)

**Proof.** For a fixed $v$, fitting $\mu$ removes the component of $y-D_qv$ in the column space of $Z_q$. We are left with $r-D_\perp v$. Fitting $v$ removes the projection of $r$ onto the remaining columns. Pythagoras gives the reduction in squared error. This is [partial regression](https://arxiv.org/pdf/2307.00369v1#page=8). Using column spaces lets us keep the formula even when two columns coincide. $\square$

**Example · Seventeen targets, sixteen indices (`U.L3-B`).** Take the integers $w_i=i$, $0\le i\le16$. Now let the assignment of indices vary. At least two targets must share an index. For two targets separated by $b$, their midpoint leaves total squared error $b^2/2\ge1/2$. Pair 0 with 1 and give each remaining target its own exact index. This attains $1/2$.

The paired table reaches zero. Give targets 0 and 1 the odd-pass shares $3/4$ and $1/4$ from the calculation above. Use $c^A_0=-1/2$ and $c^B_0=3/2$ at their shared index. The other targets split their weight equally between passes and read the same integer from both tables. The two passes read different values from the same indices. [Check the lower bound and both constructions in Lean](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18/Collision.lean).

**A test by swapping the tables.** Hold $\mu$ fixed, put $r_0=Z_q\mu-y$ and write $L(t)=L_q(\mu,tv)$. Swapping the tables sends $v$ to $-v$. Expanding both squares gives
$$L(1)-L(-1)=4\langle r_0,D_qv\rangle.$$
A positive difference favors the swapped order in this model. If the two orders tie, the alternating table can still have a cost through $\|D_qv\|^2$.

<a id="section-lab-g-nine-bytes-for-the-indices"></a>

#### Lab G · Nine bytes for the indices

The four-bit labels form a **prefix code**. No complete label begins another. For 16 labels the Kraft sum is $16\cdot2^{-4}=1$. Shorten a label by one bit and it uses as much space in the code tree as two four-bit labels. Something else has to give. This is separate from how many bits a particular list of labels occupies.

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

<a id="section-accounting-for-the-whole-file"></a>

#### Accounting for the whole file

The nine bytes in Lab G pay for the indices. To compare complete systems, count the tables, scales, headers and alignment as well. Hold the number of serialized bytes fixed, fit the best tied table you can, and evaluate on blocks excluded from the fit. A gain against rounding to the nearest level can disappear against a fitted table.

We have set aside our earlier model comparison. We could verify the index example, but could not reconstruct one evaluation setting from our records. The calculation above establishes a possible gain for a specified set of targets. It gives no estimate of a gain on language data.

<a id="section-a-smaller-reader-for-two-passes"></a>

### A smaller reader for two passes

Imagine a block that reads a single stored number on each pass. On the first pass it wants the horizontal coordinate of a point. On the second it wants the vertical coordinate. Keeping only the horizontal coordinate makes the first answer exact and loses the second completely. Storing the projection onto a diagonal splits the loss evenly.

With two unit score rows at a smaller angle $\theta$, a line halfway between them loses $\sin^2(\theta/2)$ of each row's squared length. At least one target line has to be at least $\theta/2$ from any candidate line, so no other line can improve the worse loss. At $30^\circ$ this costs about 6.7%. In [Chapter 15](#section-the-energy-saved-by-sharing), even that small angle required two coordinates for *exact* storage. How does the approximation calculation change for readers with several rows?

Let $T_1,T_2$ be two nonzero linear maps on a common Euclidean domain. We choose a shared $k$-dimensional input subspace with orthogonal projector $P$. Once that space is fixed, least squares gives $T_iP$ for each map. Attach equal importance to each reader by defining

$$
A_i=\frac{T_i^\top T_i}{\|T_i\|_F^2},\qquad
e_i(P)=\frac{\|T_i(I-P)\|_F^2}{\|T_i\|_F^2}=1-\operatorname{tr}(PA_i).
$$

<a id="section-a-width-test-for-two-readers"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-repeated-computation)

The same method for two traces appears in [equation (4.3) of the preprint by Shen, Davis, Lu and Bai](https://arxiv.org/pdf/2503.00299v1#page=8). They measure a loss relative to each group's own best projection. Here we measure the fraction of each map lost.

**Proof.** The smaller of two captured fractions is at most any weighted average of them. For a fixed weight $t$, the best average is the sum of the top $k$ eigenvalues. To see this, diagonalize the mixture. The projector's diagonal entries lie in $[0,1]$ and sum to $k$. Putting all the weight on the largest eigenvalues attains the bound.

Why can we go back from that average to the worse reader? Each projector gives a line in $t$ whose slope is the difference in its captured fractions. Their upper envelope is convex. At a minimizing interior weight, the active slopes bracket zero. Indeed the left derivative is the least active slope and the right derivative the greatest, by compactness of the projectors and the linear dependence on $t$. If the last chosen eigenvalue is tied, we can rotate the chosen directions continuously within that eigenspace between the two extreme choices. The slope passes through zero. At the left endpoint choose a nonnegative active slope, and at the right choose a nonpositive one. In all cases the worse reader attains the minimizing envelope value. $\square$

**A repeated eigenvalue.** In the horizontal and vertical example at $k=1$, the half-and-half mixture is $I/2$. A library routine might return the first axis, wiping out the second reader. A diagonal line retains 50% of each. Both choices maximize the average, but only the diagonal achieves the bound on the worse loss. Check the two errors separately.

**Now add a third reader.** Take three unit lines in the plane at $0^\circ,60^\circ,120^\circ$. Every line is within $30^\circ$ of a perpendicular to one of them. It therefore retains at most $1/4$ for its worst reader. An original axis attains that value. The uniform covariance mixture gives $I/2$, and no trace-one mixture can have largest eigenvalue below $1/2$. The mixture bound is now strictly larger than the achievable worst captured fraction. [Tantipongpipat and colleagues, Lemma 6.2](https://arxiv.org/pdf/1902.11281v3#page=20), give an earlier three-group example with different matrices.

<a id="section-overlap-in-the-fitted-readers"></a>

#### Overlap in the fitted readers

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

[Study 5](#theorem-15-3) can price a chosen projection under a reader gain cap. Use the unnormalized projected maps for that step. If their cost exceeds a hard budget, the width formula alone cannot solve the constrained problem. Even a scalar target of 1 with unit reader gain and squared bank budget $1/4$ permits a fit of $1/2$ where exact fitting fails.

**Testing in a full transformer.** Compare the extra pass against a one-pass reader with the same causal prefix information, an ordinary trained adapter and a replay with comparable compute. Measure held-out token loss and task answers. Group uncertainty by document. The figures above concern only the archived linear components. They establish no change in perplexity, inference time or reasoning accuracy. [Reproduce the geometry on your own pair of factors](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

<a id="section-can-a-single-channel-do-both-jobs"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-repeated-computation)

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

---

<a id="study-12"></a>

# Study 12 · The sign arrives late
<a id="section-a-controlled-test-of-what-a-second-pass-can-read"></a>

## A controlled test of what a second pass can read

The register experiment in [Chapter 18](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-a-test-on-five-registers) left us without evidence that a new path helped the answers. This study starts with a proposed update and then tests a simpler question. What has to be available before we know whether to add or subtract?

In our implementation the one-pass network reproduced the original computation bit for bit on the test. Freezing keys and values on the second pass reduced measured transfer between tokens to zero (`U.L2-A`). A DeltaNet side channel with fixed state size as the sequence grew gave a suffix-transfer score of 0.496, against 0.0183 for the matched KV reference. The channel could carry a signal. Disabling it produced no drop in register accuracy.

One proposed follow-up, the Anchored Defect-Correction Loop (`ADCL`), uses
$$h_{s+1}=h_s+\alpha_s\big(F_\theta(h_s)-F_{\theta_0}(h_s)\big).$$
At $\theta=\theta_0$ the correction vanishes. A test would compare the trained update with ordinary fine-tuning and disable the learned correction at inference. Whether it improves multi-step reasoning remains open.

<a id="section-the-information-needed-before-the-sign"></a>

#### The information needed before the sign

In [Study 10](#section-reconstructing-a-shared-path-from-two-reads) a sign revealed at the last moment told us which cells a machine had to read. Glimmer has many more paths than that machine. We can still use the late sign to test what reaches the answer. If we change what it can read, will it use the change in **two different calculations**?

Work out the inner sum and stop.

$$
(125+421)\ \square\ 189
$$

In a moment we will fill the square with a minus or a plus. The sum is 546, so the two answers should be 357 and 735. Now borrow part of the attention cache from a second calculation beginning with $484+229$. If the borrowed information replaces 546 by 713 and leaves 189 alone, what should the two answers be?

We used Muse Glimmer 1.5 30B with its weights frozen. In one group at one block, we could replace the **keys** that help decide which positions get attention, the **values** those positions contribute, or both. The other layers still had the original expression. After processing the last operand, 189, we copied the same cache for the two possible signs.

<a id="figure-signs"></a>

**[Figure 18.2 · What changes when we borrow the values?](#figure-signs)**

![What changes when we borrow the values?](figures/signs.png)

Start with 125 + 421 = 546 and keep the final operand 189. Borrow from 484 + 229 = 713. Without an edit, the minus and plus answers were 357 and 735. Borrowing keys alone or both keys and values gave the same answers. Borrowing only values changed the answers to 524 and 902.

With **Values**, Glimmer gives **524** for minus and **902** for plus. With **Both**, the old answers, **357** and **735**, come back. Borrowing the keys along with the values undid the change on this example.

Why ask for both signs? Take the midpoint and half the gap of the answers we got with values alone.

$$
\frac{902+524}{2}=713,\qquad \frac{902-524}{2}=189.
$$

One correct answer could hide a change to both numbers. The pair fixes the inner sum and the last operand under this arithmetic rule. It still leaves open when the addition happened. The model could have kept both inputs and added them later.

<a id="section-a-fresh-set-of-numbers"></a>

#### A fresh set of numbers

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

<a id="section-restoring-the-original-values"></a>

#### Restoring the original values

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

---

<a id="study-13"></a>

# Study 13 · One answer key across four passes
<a id="section-tracing-every-token-and-restoring-two-readings-at-a-time"></a>

## Tracing every token and restoring two readings at a time

In [Study 12](#study-12) we could supply a value from another calculation. Here the model supplies every reading. The experiment will change an early write and then put both answer probabilities back. If that were the entire state needed for the next pass, the final answer could no longer change.

We use $m=z_A-z_B$ for the margin of the two answer tokens. A positive margin favors A. Each row of the first diagram is a pass through the same transformer.

<a id="section-a-measurement-at-every-position"></a>

### A measurement at every position

A change early in the calculation can now change the input to the very rule that made it. How would we tell whether that helped?

Try a question you can check by inspection.

> Which number is larger? A: 16 B: 25

Ouro-1.4B read the question four times. Each time it used the same 24 transformer blocks. We added a rank-one adapter at the last down projection. A knob controls the strength of the change on each pass. All four start at half strength. Turn the first knob up a little. Does the final answer move toward A or B?

Find the outlined cell in Figure 18.3. It is the colon just before the answer, on the first pass. Its negative contribution moves the score toward B, the correct answer. Now compare it with the sum for that pass.

<a id="figure-signed_writes"></a>

**[Figure 18.3 · Which tokens move the final answer?](#figure-signed_writes)**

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

<a id="section-how-to-fill-in-a-cell"></a>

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

<a id="section-from-a-derivative-to-a-finite-change"></a>

#### From a derivative to a finite change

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

<a id="section-one-answer-key-for-the-whole-calculation"></a>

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-repeated-computation)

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

<a id="section-if-we-put-the-probabilities-back-what-survives"></a>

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

---

<a id="study-14"></a>

# Study 14 · The last write and the winning answer
<a id="section-mixtures-answer-mass-and-a-comparison-with-the-unedited-mode"></a>

## Mixtures, answer mass and a comparison with the unedited model

[Study 13](#study-13) found an influence that survived two resets. Does that make an early write useful? Here we hold it back and let just the final write vary. As a second control we give the unedited model the same views of each question.

For each view, $m=z_A-z_B$ is the margin, $M=P_A+P_B$ is the probability assigned to the two letters, and $q=P_A/M$ is A’s share. Align views by multiplying each margin by the known sign $\chi_i$ for the change of wording or order. We measure log loss both within the pair and in the full vocabulary. The latter adds $-\log M$ to the former. Each comparison uses a single answer key throughout.

<a id="section-can-the-last-pass-do-the-job-alone"></a>

### Can the last pass do the job alone?

Give the last pass a fair chance. Fix the state that reaches the final write. We can run the output calculation once with that write off and once with it fully on. Could a mixture of the two predictions do better than a write at half strength?

Ask for the smaller number, B 41 or A 48. At half strength the model gives A a 50.99% share among the two letters. It prefers the wrong one. Keep that share fixed and try to put more probability on **both** letters.

<a id="figure-probability_chord"></a>

**[Figure 18.4 · Can we keep the odds and raise both probabilities?](#figure-probability_chord)**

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

<a id="section-the-reciprocal-of-the-answer-mass"></a>

#### The reciprocal of the answer mass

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-repeated-computation)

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
>
> [Lean · Partly verified](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-repeated-computation)

<details>
<summary><strong>Where can the remaining probability go?</strong></summary>

For answer $k$ the old mean loss is $-\log g_k$. The new loss is $-\log s_k$. The geometric mean is at most the arithmetic mean, so $\sum_k g_k\le1$. Each allowed prediction therefore has the form $s=g+R u$ for some probability vector $u$. Give all the remaining probability to $b$ to maximize its advantage. Equality in the displayed test only permits a tie.

The normalized geometric mean $g/\sum_k g_k$ gives the same change $\log\sum_k g_k$ in mean loss for every key. Any different prediction puts less than that share on at least one key, so its worst saving is smaller. For two answers, normalizing the geometric means gives exactly the average of the aligned log odds, converted back to a probability. Keeping each view's answer mass fixed gives the same changes in full loss.

</details>

**Can the intervals decide it?** The smallest allowed share of A is $g_A$. The largest share of B is $g_B+R$. Comparing one lower limit with another upper limit is called [interval dominance](https://arxiv.org/pdf/1807.01846v3#page=5). Here both limits can be reached at once. Giving all the spare mass to B leaves *every* other answer at its minimum. This is why the comparison decides whether B can win outright.

There is a quick test for two answers. If the winner's geometric mean exceeds $1/2$, the other answer can never catch up. This happened on **all 64** main pairs. We could have ruled out a different common choice under that guarantee before checking which number was larger. On **7 of 32** fitting pairs there was room to change the choice. Only one of those seven needed a correction.

This test compares one common prediction with the original views. The earlier switch allowed different probabilities on each view and used a fitted last-only reference. The two comparisons answer different questions.

<a id="section-a-budget-for-lost-answer-mass"></a>

#### A budget for lost answer mass

Suppose the model used to put 80% of its probability on A and B together. After an edit it puts 76% there. We have kept $76/80=95\%$ of the old answer mass. The conditional probabilities still add to one, so a table showing only those two probabilities would hide the loss.

Take the recorded comparison of 25 and 36. Line up the eight views by which number would be larger. The two geometric means are about $0.40957$ and $0.53575$. Suppose each view keeps 95% of its original answer mass. To protect the full loss as well, our two conditional shares must now be at least

$$
\frac{0.40957}{0.95}\approx0.4311,\qquad
\frac{0.53575}{0.95}\approx0.5639.
$$

Together they need about 99.51% of the available probability. At 94% retention they would need more than 100%. No choice of the two shares can fix that.

<a id="figure-mass_room"></a>

**[Figure 18.5 · Which pairs can still protect both losses?](#figure-mass_room)**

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

The two resets give us a question to carry into [Chapter 19](BOOK_HIDDEN_INFORMATION_COMPLETE.md#chapter-19). Two states agree on everything we have read so far. Which future question might still tell them apart?

[Chapter 19](BOOK_HIDDEN_INFORMATION_COMPLETE.md#section-what-can-a-future-query-see) asks that question about the queries a transformer can send to its stored keys and values.

<a id="section-sources-and-contributions-for-chapter-18"></a>

#### Sources and contributions for Chapter 18

**What we contribute.** The two-reader width formula is an application of published fair PCA. The alternating-table example uses partial regression. We work out a stopping rule for a toy model with independent drift and convert two readers' gain and energy limits into angular tolerances. For the four-pass experiment, we keep one answer key across runs, test whether the last write can be replaced by a mixture and calculate how much answer mass a new choice needs.

A theorem number marks an argument you can check here. We make no claim to be first to prove any of the seven statements.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [18.1](#theorem-18-1) | [Partial regression](https://arxiv.org/pdf/2307.00369v1#page=8) and Pythagoras | A collision between 17 weights and 16 indices, and a test that swaps the tables |
| [18.2](BOOK_HIDDEN_INFORMATION_COMPLETE.md#theorem-18-2) | [Least squares](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=20) and [variance propagation](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4) | In a toy model with independent drift, the first depth at which another reading costs at least as much as it saves |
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
- [LocalSymmetry / Gnomon (2026), One-channel feasibility](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/one_channel.py). Computes the joint width, error and energy constraint for two scalar readers.

**Evidence available.** The [reader measurements](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/reader_geometry.json) contain the fitted error summaries. Replicating the geometry scan, side-channel ablations and reader fits requires the original runs or factors. The signs experiment includes the recorded pairs.
