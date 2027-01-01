# Part VI · What a Smaller Transformer Cache Can Lose

The river gauge kept the mean of two readings. That was enough until someone asked which reading was higher. A transformer faces a similar choice when it frees up memory before the next question arrives.

In our QuALITY test, full attention answered **121 of 179** questions correctly. The best compressed result in the table was **106 of 179**. That is a net loss of 15 correct answers. The next three chapters ask which queries expose a loss, when a smaller memory gives exactly the same answer and what has to be measured before we accept the trade.

---

## Chapter 19 · Attention Is a Reverse Measurement System
### *Exact merges, local approximations and the cost of deleting a slot*

[Sources and contributions](#sources-and-contributions-for-chapter-19)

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

#### Exact merges

Suppose all queries lie in a linear subspace $S$. Only the orthogonal projection $P_S k_i$ affects the score. For example, a query $(t,0)$ gives the same score to $(1,2)$ and $(1,-3)$. If two keys have equal projections, the ratio of their weights is fixed. We can replace both by their total mass and their mass-weighted mean value.

<!-- FIG:fig08_kv_axes -->

Why keep the mass? In Figure 19.1, a slot of value 16 gives the correct answer by itself at any positive mass. Add a third slot of value 0 and mass 5 with the same projected key. What answer does the original cache give? What if we gave the merged slot mass 1?

<!-- PROOF_START: Check both denominators -->
The common exponential cancels. The original answer is $(2\cdot10+3\cdot20)/(2+3+5)=8$. A slot of mass 5 at value 16 preserves it. Using mass 1 gives $16/(1+5)=8/3$. Agreement on a group in isolation can fail as soon as another group competes for attention.
<!-- PROOF_END -->

In Chapter 7, turning the axis made two triangles agree in projection. Here we can turn it to tell two keys apart. Keep the original keys $(1,2)$ and $(1,-3)$. A tiny upward tilt raises the first score and lowers the second. Which value should get more weight than before?

<!-- FIG:key_projection -->

Take $q=t(\cos\theta,\sin\theta)$. Subtracting the scores cancels their common term $t\cos\theta$. The ratio of the first weight to the second is $(2/3)e^{5t\sin\theta}$. At $t=1$ and $\theta=30^\circ$ this is about $8.12$. The answer moves from 16 toward 10 even though the stored values are unchanged.

For whole caches, even the denominators can differ. Shifting every key by the same vector multiplies both numerator and denominator by a common exponential. The following test covers that case too.

[Usami and colleagues](https://arxiv.org/pdf/2611.02943#page=1) study how many entries are needed to fuse separately normalized heads. We can use the same exponential algebra to test two given caches for equality on a prescribed set of queries.

> **Badges:** `[PROVED]`

> **Theorem 19.1 (Equality of attention responses).** Let two finite, nonempty caches have positive masses. Their responses agree on a nonempty relatively open subset of $S$ if and only if, for every distinct projected sum $b$,
> $$\sum_{i,j:\,P_S(k_i+\widehat k_j)=b}a_i\widehat a_j(v_i-\widehat v_j)=0.$$
> In that case they agree throughout $S$.

**Proof.** Cross-multiply the two positive denominators. The difference is
$$N\widehat D-\widehat N D=\sum_{i,j}a_i\widehat a_j e^{q^\top(k_i+\widehat k_j)}(v_i-\widehat v_j).$$
Grouping equal exponents gives the displayed coefficients. If they vanish, the responses agree. For necessity, take a line $q=q_*+tu$ through an interior point of the query set in $S$. Choose $u\in S$ so the numbers $u^\top b$ are distinct. Each pair rules out just one hyperplane of directions. For $m$ distinct sums, take derivatives of orders $0,\ldots,m-1$ at $t=0$. The resulting Vandermonde matrix is invertible, so every coefficient times $e^{q_*^\top b}$ is zero. Each exponential is positive. With just one sum we can read off the coefficient directly. $\square$

If keys and masses stay fixed, the denominators already agree. Applying the same argument to the numerators identifies $\sum_{i:P_Sk_i=u}a_i v_i$ for each projected key $u$. Distinct projected keys then identify individual values. A good fit on a finite sample of queries alone gives no such conclusion.

For queries in an affine set $q_*+S$, absorb $e^{q_*^\top k_i}$ into each mass first. For causal attention use the visible slots for each mask. Problem 6.3 asks how rotations, shared heads and query normalization change the test.

#### A small change of query

Choose a group $g$ of slots and an anchor query $q_0$. Write $Z_g$ for its denominator, $A_g=\log Z_g$ and $F_g$ for its answer, using weights normalized **within the group**. At $q_0$ let $\mu_k,\mu_v$ be the weighted means. For $q=q_0+\delta$, the change in score of slot $i$ is $x_i=\delta^\top k_i$. Only differences among these changes matter for the weights within $g$. Their **logit span** is
$$R_g(\delta)=\max_{i\in g}x_i-\min_{i\in g}x_i.$$
Changes of $(100,100,100)$ leave the within-group weights alone but increase the group's log mass by 100. Changes of $(-1,0,1)$ have span 2. Along $q_0+t\delta$, differentiating a normalized weight gives $p_i'=p_i(x_i-\sum_j p_j x_j)$. Hence at the anchor,
$$\nabla A_g=\mu_k,\qquad \nabla^2 A_g=H=\operatorname{Cov}(k,k),$$
$$DF_g=C_g=\operatorname{Cov}(v,k)=\sum_i p_i(v_i-\mu_v)(k_i-\mu_k)^\top.$$

> **Badges:** `[PROVED]`

In the two-slot example at zero, $\mu_k=0$, $\mu_v=4$ and $C_g=2$. The linear prediction at $q=0.1$ is $4.2$. The exact answer is about $4.19934$. If $D_g=\max_{i,j\in g}\|v_i-v_j\|_2$, the following bound gives an error at most $4(0.2)^2/8=0.02$.

$$\|F_g(q_0+\delta)-\mu_v-C_g\delta\|_2\le D_g R_g(\delta)^2/8.$$

<!-- PROOF_START: Where the factor 1/8 comes from -->
Along the line let $\bar x=\sum_i p_i x_i$ and $F=\sum_i p_i v_i$. Differentiate once more to get
$$F''(t)=\sum_i p_i(v_i-F)(x_i-\bar x)^2.$$
Every $v_i$ is within $D_g$ of the convex combination $F$. The variance of $x$ is at most $R_g^2/4$ because the mean minimizes expected squared distance and the midpoint of the range is at distance at most $R_g/2$ from every $x_i$. Integrating $F''(t)$ against $1-t$ from 0 to 1 gives the extra factor $1/2$.
<!-- PROOF_END -->

#### Preserving the slope

> **Badges:** `[PROVED]`

Suppose we want the same group mass $Z_g(q_0)$, means $\mu_k,\mu_v$ and full derivative $C_g$. With unrestricted virtual keys, values and positive masses, the smallest possible count is
$$b=1+\operatorname{rank}(C_g).$$
For the example $C_g=2$ is a one-by-one matrix of rank 1. The two slots are necessary even to match the slope at zero. With 120 slots in three key dimensions, the same test calls for at most four.

<!-- PROOF_START: Construct the slots from a simplex -->
For $b$ slots the centered keys satisfy $\sum_j p_j(k_j-\mu_k)=0$ with every $p_j>0$. This linear dependence limits their span to at most $b-1$ dimensions. The cross-covariance can have no larger rank.

Conversely, write $C_g=AB^\top$ with $r=\operatorname{rank}(C_g)$ columns in each factor, for example by splitting the singular values evenly between the two factors. Choose $b=r+1$ points $s_j$ in $\mathbb R^r$ with mean zero and $b^{-1}\sum_j s_js_j^\top=I_r$. Take the rows of a matrix whose columns form an orthonormal basis of $\mathbf1^\perp$ in $\mathbb R^b$ and multiply them by $\sqrt b$. These points form a regular simplex. For $r=1$ they are $-1$ and $1$.

Set $\widehat k_j=\mu_k+Bs_j$, $\widehat v_j=\mu_v+As_j$ and
$$\widehat a_j=\frac{Z_g(q_0)}{b}\exp(-q_0^\top\widehat k_j).$$
Every slot has equal weight at the anchor. Averaging recovers the two means and the cross-covariance $AB^\top=C_g$. For $r=0$ use a single slot at the two means.
<!-- PROOF_END -->

When both groups agree to first order, subtract their linear predictions and apply the preceding error bound twice. The resulting bound is $(D_gR_g^2+\widehat D_g\widehat R_g^2)/8$. Check the **new** span and diameter too. Rescaling a factorization can make one of them large.

#### A second cache joins the first

In the opening example replace the keys by $\pm 2$ and the corresponding values by $3,5$. The new response $4+\tanh(2q)$ has the same value and slope at zero as the original $4+2\tanh q$. At $q=\tfrac12\log 3$ it gives $4.8$ instead of $5$. The mass has also changed from $2\cosh q$ to $2\cosh(2q)$. That affects how much attention the other groups receive.

> **Badges:** `[PROVED]`

To preserve the curvature of the log mass as well, match the key covariance $H$. The minimum count for all these targets is $1+\operatorname{rank}(H)$, which can exceed the count for $C_g$ alone. When the anchor mass, key mean and $H$ agree, the log masses satisfy the cubic bound
$$|A_g(q)-\widehat A_g(q)|\le \frac{R_g(\delta)^3+\widehat R_g(\delta)^3}{36\sqrt3}.$$

<!-- PROOF_START: Match the key covariance or fit one direction -->
As before, $b$ slots allow covariance rank at most $b-1$. If $Hz=0$, the projected keys $z^\top k_i$ have zero variance, so $C_gz=0$. In particular, if $H=0$, then $C_g=0$ and one slot suffices.

Otherwise factor $H=BB^\top$ with $B$ of full column rank. Since $\ker B^\top=\ker H\subseteq\ker C_g$, each row of $C_g$ lies in the row space of $B^\top$. Thus $AB^\top=C_g$ has a solution, for example $A=C_g(B^\top)^\dagger$. Use these factors in the simplex construction. The new key covariance is $BB^\top=H$.

With only two slots and a rank-one factorization $C_g=u k^\top$, we can scale the key offsets to $\pm\sqrt\rho\,k$ and the value offsets to $\pm u/\sqrt\rho$ for $\rho>0$. To fit $\delta^\top H\delta$ by $\rho(k^\top\delta)^2$ under a distribution of query changes with finite fourth moments, minimize the mean squared difference. Differentiation gives
$$\rho_Z^*=\frac{\mathbb E[(\delta^\top H\delta)(k^\top\delta)^2]}{\mathbb E[(k^\top\delta)^4]}$$
when the denominator is positive. Even this best scale can miss curvature in other directions.
<!-- PROOF_END -->

<!-- PROOF_START: Why the log-mass error is cubic -->
The third derivative of $A_g(q_0+t\delta)$ is the third central moment of the score changes $x_i$ under the current weights. Its absolute value is at most $R_g^3/(6\sqrt3)$.

To see the constant, center the $x_i$. Peel off mass at a negative point $-u$ and a positive point $v$ in the ratio $v:u$, exhausting one of the two masses. The remainder still has first moment zero. Repeat until only mass at zero remains. Each normalized pair has third moment $uv(v-u)$. Put $z=|v-u|/(u+v)$. Its magnitude is $(u+v)^3 z(1-z^2)/4$. Since $u+v\le R_g$ and the maximum on $[0,1]$ occurs at $z=1/\sqrt3$, the stated bound follows for every pair and their mixture.

The two Taylor polynomials agree through degree two. Apply the remainder factor $1/6$ to each third-derivative bound and add.
<!-- PROOF_END -->

#### Which two slots would you keep?

Put four keys at the corners $(\pm1,\pm2)$ of a rectangle. Give each mass 1 and use its horizontal coordinate as its value. You can afford two slots. Would you flatten the rectangle onto its horizontal axis or its vertical axis? Give each new slot mass 2.

The rectangle is twice as tall as it is wide. But try a horizontal query. It changes the balance between $-1$ on the left and $+1$ on the right. Flatten the rectangle onto the vertical axis and both new values are zero.

Write $q=(s,t)$. For the four corners we can sum over left and right separately from top and bottom. This gives
$$Z_g=4\cosh s\cosh(2t),\qquad F_g=\frac{4\sinh s\cosh(2t)}{Z_g}=\tanh s.$$
The horizontal pair gives $Z_g=4\cosh s$ and the same answer $\tanh s$ for **every** query. The vertical pair keeps the factor $\cosh(2t)$ but loses the horizontal slope.

Now add a slot at the origin with mass 1 and value 30. Try a vertical query that doubles the weight of each top corner. Before you look at the table, predict which pair will give the right answer.

<!-- FIG:cache_corners -->

For $s=0$ and $t=(\log 2)/2$, the top two weights are 2 each and the bottom two are $1/2$ each. Left and right contributions cancel in the numerator. Including the new slot gives $30/(5+1)=5$. The horizontal pair gives $30/(4+1)=6$. The vertical pair gives 5 here, even though it fails the horizontal test.

**Why three slots?** At zero the four corners have $C_g=(1,0)$ and $H=\operatorname{diag}(1,4)$. Their ranks are 1 and 2. Two slots suffice for the slope. To keep the curvature of the log mass as well we need three. The triangle in the last row puts half the mass at the top and a quarter at each lower key. How far apart should the lower keys be?

<!-- PROOF_START: Check the triangle and find a query that exposes it -->
Write the lower keys as $(\pm a,-2)$. They carry half the mass, so we need $a^2/2=1$. Put them $2\sqrt{2}$ apart, with mass 1 each, and put mass 2 at $(0,2)$. Again use the horizontal coordinate as the value. The mean is zero. The upper and lower rows each carry half the mass, so the vertical variance is 4. The two lower keys have opposite horizontal coordinates, so the cross terms cancel. This gives the required $H$ and its first row gives $C_g$.

As the query moves up, the triangle puts more weight on its one upper key. Only the two lower keys contribute to the horizontal slope. Write $r=e^{2t}$. At $(0,t)$ their combined share is $1/(1+r^2)$, so the slope is $2/(1+r^2)$. With $r=2$ it is $0.4$. The corners still give slope 1. A small horizontal step now separates the two answers.
<!-- PROOF_END -->

[He and Yu](https://arxiv.org/html/2611.38381v2#Thmtheorem1) explain why adding a slot can reveal a difference in mass. [MoMA](https://arxiv.org/html/2612.24377v1#Thmproposition3) matches moments along selected key directions. The rectangle gives a reason to check the values when choosing those directions. Here the largest key variance is vertical and the entire change in the group answer is horizontal.

#### Deleting a row

A large span can mean a single winning key. It can also mean a tie. In the **tropical limit**, scaling scores $(2,1,0)$ by a large positive number sends the first probability to 1. Scaling $(2,2,0)$ leaves the top two tied. Both spans grow at the same rate.

> **Badges:** `[PROVED]`

For a proposed nonempty retained set $S$, measure the missing mass $\tau=\sum_{i\notin S}p_i(q)$. If anything is deleted, the original response is $(1-\tau)F_S+\tau F_{S^c}$, where each term uses the conditional weights on its own set. With $D_V$ the diameter of all the values, the deletion error is
$$\|F-F_S\|_2=\tau\|F_{S^c}-F_S\|_2\le D_V\tau.$$
The Lean declaration `support_deletion_bound` checks the norm step given the mixture and the diameter bound. At our three-to-one query, dropping the first slot loses mass $1/4$ and changes $5$ to $6$. The bound $4/4=1$ is attained.

For a change of logits $e_i$ on a fixed set of slots, let $R_e=\max_i e_i-\min_i e_i$. Cohen and Fausti's sharp total variation bound gives
$$\operatorname{TV}(p,\widehat p)=\tfrac12\sum_i|p_i-\widehat p_i|\le\tanh(R_e/4).$$
Multiply by $D_V$ to bound the change of answer at fixed values. The lost and gained probabilities each sum to TV, so the difference is TV times a difference of two value averages.

<!-- PROOF_START: Why the span is divided by four -->
Set $w_i=\exp(e_i)$, $m=\sum_i p_i w_i$, and let $a^2,b^2$ be the smallest and largest multipliers with $a,b>0$. If $a=b$, nothing changes. Otherwise $\widehat p_i=p_i w_i/m$. The graph of $|w-m|$ lies below the chord through the two endpoints. Taking its weighted average and dividing by $2m$ gives
$$\operatorname{TV}\le\frac{(b^2-m)(m-a^2)}{m(b^2-a^2)}\le\frac{b-a}{b+a}=\tanh(R_e/4).$$
The second inequality follows by expanding $(m-ab)^2\ge0$, the step checked by `tv_chord_bound`. Putting all mass at the two endpoints with mean $ab$ attains equality.
<!-- PROOF_END -->

#### A limit of the span test

Gnomon's `LLM-GAUGE-12` study used the median span across prefix blocks and reference queries. Above 8, it kept selected tokens. At or below 8, it also used virtual slots to summarize the remainder. The cutoff was an experimental choice. For a single change of logits with span 8, TV can be as high as 0.964. A median over queries and blocks gives no error guarantee for a particular query.

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]`

The study reports that all six preregistered checks passed on 18 validation articles. The span-based selection procedure was 6.81 times as fast as two-fold chronological validation on GPT-2 and 10.99 times as fast on Pythia-160M. These timings cover compaction. They do not give generation speed.

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

A separate all-layer test compressed the middle 640 slots of a GPT-2 prefix to 40. Perplexity was 23.205 with the full cache, 29.739 when retaining the slots with the highest root mean square attention (`TopK-RMS`), and 27.706 for the method combining selection, virtual slots and the next chapter's calibration (`RG-PA-NBAC`). The reported 31.1% reduction compares **excess** perplexity, from 6.534 to 4.501. The same rule gave worse perplexity than TopK-RMS on Qwen3-4B at all three tested ratios. The study plan had predicted a win at 16×, so that prediction failed. One difference between the models is that several Qwen readers share the same memory.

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

## Chapter 20 · What a Transformer Actually Needs to Remember
### *Calibration, shared keys, shorter values and recurrent state*

[Sources and contributions](#sources-and-contributions-for-chapter-20)

#### Which query exposes a bad fit?

Take the noon and dusk readings from the [river gauge](https://localsymmetry.github.io/hidden-information-book/ch01.html#fig-river_table). Give noon the key $-1$ and dusk the key $+1$. Memory A holds Monday’s readings $(2,6)$. Memory B holds Tuesday’s $(6,2)$. A third memory holds just the number $4$. Suppose we test them only on $q=0$.

All three answers agree. Before looking at the other rows, predict which memory will give the largest answer when the **first** slot gets three quarters of the weight.

<!-- FIG:cache_swap -->

At three to one in favor of the first slot, B answers $5$ and A answers $3$. Reverse the query and we get the weighted mean from Chapter 1. The weight ratio is $e^{2q}$ in favor of dusk, so $q=(\log 3)/2$ gives dusk three quarters of the weight. Now give the favored slot 90% of the weight. The gap grows to $3.2$. Testing the middle row a thousand times would leave this difference undetected.

In **attention matching** we choose a smaller set of slots, then adjust them to reproduce the answers of the original cache on some calibration queries. Rows like that middle one tell us what the fit can learn. Can the original slot values tell us what the calibration rows leave out?

#### The part of a value that survives the fit

Let $X$ contain one row of attention weights per calibration query. With the weights fixed, fitting new values $\Theta$ to a matrix of target answers $Y$ is a linear least-squares problem. In our example $X=(1/2,1/2)$ and $Y=(4)$. Every pair with sum 8 fits exactly. The shortest pair is $(4,4)$, which loses the order.

> **Badges:** `[PROVED]`

To make small changes to an existing memory, measure the distance to its original values $\Theta_{\rm prior}$. With $\lambda>0$, minimize
$$\|X\Theta-Y\|_F^2+\lambda\|\Theta-\Theta_{\rm prior}\|_F^2.$$
The centered ridge solution in dual form is
$$\widehat\Theta=\Theta_{\rm prior}+X^\top(XX^\top+\lambda I)^{-1}(Y-X\Theta_{\rm prior}).$$
Every correction is in the row space of $X$. Its projection onto the **calibration nullspace** is zero, giving the identity
$$P_{\ker X}\widehat\Theta=P_{\ker X}\Theta_{\rm prior}.$$

<!-- PROOF_START: Derive the update without inverting a large matrix -->
Put $U=\Theta-\Theta_{\rm prior}$ and $R=Y-X\Theta_{\rm prior}$. Differentiating gives $(X^\top X+\lambda I)U=X^\top R$. Solve $(XX^\top+\lambda I)Z=R$ and take $U=X^\top Z$. Substitution verifies the equation. Both coefficient matrices are positive definite since $\lambda>0$. The dual solve uses one row per calibration query, useful when queries are fewer than retained slots.
<!-- PROOF_END -->

Try a harder fit. Keep the prior $(2,6)$, but suppose the full cache answered $5$ on the calibration row $(1/2,1/2)$. With $\lambda=1/2$, what happens to the mean and the difference?

<!-- PROOF_START: Work out both coordinates -->
The residual is $5-4=1$ and $XX^\top+\lambda I=1$. The update is $(1/2,1/2)^\top$. The new pair $(2.5,6.5)$ averages to $4.5$ and still differs by $4$. The direction $(-1,1)^\top$ lies in $\ker X$.

A new query with weights $(1/4,3/4)$ now gives $5.5$, half a unit above its prior answer. It uses both the mean and the difference. Only the difference was protected. Starting with the reversed prior would preserve the reversed order just as faithfully.
<!-- PROOF_END -->

#### Fitting the missing contribution

The fit has two jobs. The retained group must compete with the rest of the cache for the right share of attention. It must also return the right conditional average. Following Zweiger and colleagues, fit the mass first and the values second.

1. **Mass.** Normalize over the original group. Keep just the columns for the selected slots in a matrix $M$. A row summing to $0.6$ means that 40% of the group's mass went to deleted slots. Fit multipliers $B$ so $MB\approx\mathbf1$. Each entry of $MB$ is the proposed group mass divided by the original group mass for that query.
2. **Values.** For each $B_j>0$ add $\beta_j=\log B_j$ to the retained score. Omit any slot with multiplier zero. Normalize within the smaller group to obtain $X$. Fit $X\Theta\approx Y$ to the original group responses.

[The original attention matching recipe](https://arxiv.org/pdf/2602.16284#page=3) uses nonnegative least squares for the multipliers and least squares for the values. Our prior-anchored version (`PA-AM`) applies centered ridge to both fits. The priors are $\mathbf1$ and the selected values $V_{\rm sel}$. The projection identity holds for each **unconstrained** fit with its own fixed matrix. The implementation clips the mass multipliers to $[0.1,20]$ before taking logarithms. Clipping can change the projection, and the second fit uses weights computed after clipping.

#### A bias for each query head

In grouped-query attention (GQA), several query heads read the same keys and values. Suppose one reader gave a retained slot half of a group's original mass and another gave it a quarter. If this is the only slot we keep in that group, the two readers need multipliers 2 and 4 to restore group mass. Sharing a single multiplier forces a compromise.

There is a useful check from [Chapter 2](https://localsymmetry.github.io/hidden-information-book/ch02.html#can-one-bias-per-key-work-for-every-query). On a full table of queries and visible keys, one bias per key can reproduce all the requested attention weights exactly when each desired score change splits into a row constant and a key bias. Two readers who need different changes in the score gap between the same two keys fail this test. Separate biases can resolve that conflict across readers. They still have to serve every query within a reader.

On Qwen3-4B, 32 query heads share 8 KV heads, four readers per bank. Storing a bias for each reader costs four 16-bit numbers per slot. Against 128 key and 128 value coordinates at the same precision, that adds $4/256=1.5625\%$. The fraction rises when the keys and values use fewer bits.

Gnomon's coupled empirical Bayes fit estimates a shared center $B_0$ together with a vector $B_g$ for each reader. A reader with little evidence stays close to the group. For the combined experiment, the selected values stayed fixed. The experiment also changed the way the slots were selected.

<!-- PROOF_START: Fit the center and the readers together -->
For the matrix $M_g$ of reader $g$, minimize
$$\lambda_0\|B_0-\mathbf1\|_2^2+\sum_g\bigl(\|M_gB_g-\mathbf1\|_2^2+\lambda_h\|B_g-B_0\|_2^2\bigr).$$
For a given $B_0$, the ridge update above gives
$$B_g=B_0+M_g^\top(M_gM_g^\top+\lambda_h I)^{-1}(\mathbf1-M_gB_0).$$
Differentiating with respect to the shared center gives $\lambda_0(B_0-\mathbf1)=\lambda_h\sum_g(B_g-B_0)$. Substituting the reader updates leaves one linear system for $B_0$. Solve it before clipping the individual multipliers. The combined experiment used $\lambda_0=0.02$ and $\lambda_h=0.015$.
<!-- PROOF_END -->

**Selecting a slot by deleting it.** Suppose at least two slots are visible in a group with answer $F$. Remove slot $j$ and renormalize. The new answer is $(F-p_j v_j)/(1-p_j)$, so the change has size
$$\frac{p_j}{1-p_j}\|F-v_j\|_2.$$
Even a slot with high weight can be cheap to remove if its value is close to the current answer. The combined method (`eb_coupled_del_vfreeze`) ranked slots by the average squared change over calibration queries and readers, keeping the largest. The code floors the denominator at $10^{-4}$. Deleting several slots at once changes the weights again, so this ranking is a heuristic for the joint choice.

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

<!-- PROOF_START: Check the comparisons document by document -->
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
<!-- PROOF_END -->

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

#### Shorter values

We have changed the number of rows. Now hold attention weights fixed and ask how many coordinates we need per row. Let $h=\sum_i p_i v_i$ and let $O$ map this head's answer to its contribution $Oh$. A rank-$r_v$ replacement $O'=LR$ lets us store only $Rv_i$ because
$$O'h=L\sum_i p_i(Rv_i).$$

> **Badges:** `[PROVED]`

The best such map in mean squared error depends on how the head is used. With $\Sigma_h=\mathbb E[hh^\top]$ the uncentered second moment, the value–output calculation gives
$$\min_{\operatorname{rank}(O')\le r_v}\mathbb E\|(O-O')h\|_2^2=\sum_{j>r_v}\sigma_j(O\Sigma_h^{1/2})^2.$$
For example, if $O=\operatorname{diag}(3,1)$ and $\Sigma_h=\operatorname{diag}(1,16)$, the weighted gains are 3 and 4. Keeping only the second coordinate costs 9 in mean squared error. Keeping the first costs 16.

<!-- PROOF_START: Why the weighted singular values set the cost -->
Expand the expectation as $\|(O-O')\Sigma_h^{1/2}\|_F^2$. The best unrestricted rank-$r_v$ approximation to $O\Sigma_h^{1/2}$ keeps its leading singular directions. Let $P$ project onto the leading left singular vectors. Then $O'=PO$ has rank at most $r_v$ and produces exactly that approximation, even if $\Sigma_h$ is singular. If several heads read the same stored values, their reductions must share an encoder or pay for separate copies.
<!-- PROOF_END -->

Quantizing the keys can also change the weights. On a fixed set of slots let $e_i=q^\top\Delta k_i+\Delta\log a_i$. By inserting the intermediate answer $\sum_i\widehat p_i v_i$ and using Chapter 19's TV bound, we get
$$\|F-\widehat F\|_2\le D_V\tanh\!\left(\frac{\max_i e_i-\min_i e_i}{4}\right)+\sum_i\widehat p_i\|\Delta v_i\|_2.$$
A common score error vanishes here. A common value error shifts the entire answer. If quantization also changes which slots we keep, we must measure that change too. Compare key and value precision at the same total bytes.

#### Can a running sum replace a cache?

With scalar keys, approximate $e^{q k}$ by its degree-$m$ Taylor polynomial. At each new token add $a_i k_i^j$ to $s_j$ and $a_i v_i k_i^j$ to $t_j$ for $j=0,\ldots,m$. The approximate answer is
$$\widetilde F(q)=\frac{\sum_{j=0}^m q^j t_j/j!}{\sum_{j=0}^m q^j s_j/j!}.$$
At degree zero this is the mass-weighted average. At degree one we also keep how keys and values vary together. The state size, measured in real numbers, stays fixed as the sequence grows. Precision, the range of logits and the degree matter.

Try one slot with $qk=-1$. At degree one the polynomial $1+qk$ vanishes and the answer is undefined. We need a positive denominator. The following choice of degree keeps every approximate weight positive.

<!-- PROOF_START: A sufficient degree for bounded logits -->
Suppose $|q k_i|\le L$ for all slots and all permitted queries. Taylor's theorem bounds the absolute error by $e^L L^{m+1}/(m+1)!$. Divide by the smallest possible exponential $e^{-L}$ to get the relative bound $\eta=e^{2L}L^{m+1}/(m+1)!$.

If $\eta<1$, every approximate weight before normalization is positive. Its ratio to the original lies between $1-\eta$ and $1+\eta$. Apply the chord bound in Chapter 19 to get
$$\|F-\widetilde F\|_2\le D_V\frac{\eta}{1+\sqrt{1-\eta^2}}.$$
With $L=0.7$ and $m=6$, $\eta$ is about $0.0000663$. For scalar values the state holds 14 numbers. In $d$ key dimensions the analogous construction uses all monomials of total degree at most $m$, or $\binom{d+m}{m}$ terms per sum. That count can exceed the number of original slots.
<!-- PROOF_END -->

#### What a recurrent layer kept

A trained hybrid model poses a different question. In Qwen3.8-27B, each group of four layers has three GatedDeltaNet layers with recurrent state and one layer with full attention. At a cut in the sequence we varied which states could carry a change from the prefix to the suffix. [Study 2](https://localsymmetry.github.io/hidden-information-book/study02.html#counting-the-cases-the-software-checked) describes the precision control for this measurement, called `Gate 3`.

> **Badges:** `[EMPIRICAL]`

The [experiment record](https://localsymmetry.github.io/hidden-information-book/evidence.html) (`KV-HYBRID-CUT-008`) reports 24 WikiText-103 blocks, a cut at 24 and a measured core in FP32. On suffix positions 64 through 127 in a single pass, the recurrent matrices received 83.9% of the measured attribution in block `M_9` and 78.3% in `M_8`. The full-attention cache received 16.1% and 21.5%, respectively.

With the full-attention cache frozen at pass 2 in `M_9`, the shares were 99.99% for the recurrent matrices, 0.00% for the KV path and 0.01% for the third component, labeled `C`. Over three passes, freezing the cache added 0.00247 nats to the loss, about 0.25% in perplexity. The [earlier account of the frozen run](https://github.com/LocalSymmetry/hidden-information-book/blob/d81928ffd05d4227e63eddef6238c370702af100/book/PART_6_KV_CACHE_REDUCTION.md#L131-L133) also reports a `Gate 3` maximum of 0.0027 and an interaction of $1.9\times10^{-5}$. The ledger gives only a summary of the run.

Those percentages describe the effect of one intervention on these blocks. A reader who has to retrieve an arbitrary list of independent values imposes a different memory requirement. How many bits would **any** recurrent state need for that job?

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
- [LocalSymmetry / Gnomon (2026), Evidence ledger](https://localsymmetry.github.io/hidden-information-book/evidence.html). Entry `KV-HYBRID-CUT-008` gives summary measurements for the hybrid intervention. The book does not include a replay of this model run.

---

## Chapter 21 · The Limit: What No Compression Method Can Remove
### *Memory in bytes, error in answers and lower bounds for retrieval*

[Sources and contributions](#sources-and-contributions-for-chapter-21)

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

#### Counting distinguishable answers

Fix a set of possible caches and a set $Q$ of future queries. Each cache specifies a function $F:Q\to\mathbb R^{d_v}$. Denote the family of functions by $\mathcal F_Q$. Measure the distance between two of them by their largest possible disagreement,
$$d_Q(F,G)=\sup_{q\in Q}\|F(q)-G(q)\|_2.$$

A **cover** supplies a list of possible reconstructions. Every function must lie within $\epsilon$ of an entry. The smallest possible list length is the **covering number**. A **packing** supplies a list of functions so far apart that no reconstruction can serve two of them. A cover gives a way to store answers. A packing rules out small memories.

A bit limit constrains how many different functions a decoder can choose. A limit on shared value rows constrains the rank even if their entries have infinite precision. [Attention memory lower bounds](https://proceedings.mlr.press/v291/haris25a.html) also depend on the allowed queries and accuracy.

> **Badges:** `[PROVED]`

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

**Proof.** Each codeword specifies a reconstruction function, so $B$ bits permit at most $2^B$ centers. Conversely, send the index of a covering center. This counts the message alone. It allows a fixed decoder of arbitrary complexity.

For the independent symbols, query $q_i$ puts mass $1-\tau$ on key $i$. Its answer is within $D_V\tau$ of the value at that key. Any two distinct assignments differ at some key. On its query their answers differ by at least $\Delta-2D_V\tau>2\epsilon$. Thus all $A^K$ assignments need distinct messages. This argument applies to recurrent memory as well as to attention.

For the row count, $\widehat Y$ has rank at most $b$. The Eckart–Young theorem gives the singular-value tail. To evaluate it for the orthogonal needles, write $J=\mathbf1\mathbf1^\top/K$, the matrix that replaces every coordinate by the mean. The attention matrix is
$$P=\operatorname{softmax}(sI_K)=J+\lambda(I_K-J),$$
where softmax acts row by row. The mean direction has eigenvalue 1. Each of the $K-1$ directions perpendicular to it has eigenvalue $\lambda$. With $VV^\top=I_K$ we have $YY^\top=PVV^\top P^\top=PP^\top$, so $Y$ has the same singular values as $P$. The tail contains $K-b$ copies of $\lambda$. Divide its squared norm by $K$ and take the square root.

Finally the same calibration data must produce the same prediction under either choice of $\Theta\pm U$. The two true answers differ by $2x^\top U$. By the triangle inequality at least one error is at least half that distance. This last step is `calibration_nullspace_minimax`. $\square$

The rank statement concerns a single fixed bank of values. A decoder that generates new value vectors from each query need not obey this row bound.

For the [recurrent path in Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#a-test-on-five-registers) we can ask how many independent changes can cross the cut. Hold the suffix fixed. Suppose *all* dependence on a continuous prefix input $x$ passes through a state $h(x)\in\mathbb R^r$ and the suffix response is $G(h(x))$. At points of differentiability the chain rule gives
$$D_x(G\circ h)=DG(h(x))\,Dh(x).$$
The product has rank at most $r$. A separate cache carrying information around that state would invalidate the factorization. Counting real coordinates alone does not specify their precision in bits.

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

<!-- PROOF_START: A change that the mean cannot cancel -->
Let $d_i$ be the change at slot $i$ and $u=\sum_i d_i$. The change in answer $i$ is
$$\lambda d_i+\frac{u}{e^s+K-1}.$$
If $u=0$, every changed slot gives a change of at least $\lambda\Delta$. Otherwise, $\sum_i d_i^\top u=\|u\|^2>0$. Pick a slot with positive dot product. Adding the term along $u$ can only increase the length there. Swapping two closest letters makes $u=0$ and attains the bound at both changed slots.
<!-- PROOF_END -->

#### The size of the score gap

Take $K=32$ and keep eight shared values. Predict which will happen first as the score gap $s$ shrinks. Will the rank fall, or will the error bound drop below 0.1?

<!-- EXPLORE:needles -->

At $s=1.7$ the bound is about $0.1062$. At $s=1.6$ it is $0.0952$. The rank stays at 32. To locate the crossing, set $\lambda=0.1/\sqrt{24/32}$ and solve for the gap,
$$s=\log\!\left(\frac{1+31\lambda}{1-\lambda}\right)\approx1.6443.$$
With these orthonormal values, exact recovery requires all $K$ rows for every positive gap. At zero all queries give the mean and one row suffices. A small lower bound leaves one question open. Can we actually reach it?

<!-- PROOF_START: Can a softmax head attain the bound on these queries? -->
Yes, with unrestricted virtual slots on this finite set of $K$ queries. Partition the $K$ original rows into $b$ nonempty groups. Store each group's mean value. At query $q_i=s e_i$, the unnormalized weight of a group of size $m$ is $m$ unless it contains $i$, when it is $m+e^s-1$.

For $s>0$, give the virtual slot mass $m$. Set its key coordinate at each index inside the group to
$$\frac{1}{s}\log\!\left(1+\frac{e^s-1}{m}\right)$$
and every other coordinate to zero. This gives exactly the group weights above. For $K=4$, $b=2$ and $e^s=9$, pair the first two rows and the last two. The first query gives the pairs unnormalized weights 10 and 2.

Let $\Pi$ replace each row of $V$ by the mean of its group. Our answer matrix is $P\Pi V$. Group averaging preserves the overall mean, so $J(I-\Pi)=0$ and
$$Y-\widehat Y=P(I-\Pi)V=\lambda(I-\Pi)V.$$
The matrix $I-\Pi$ is an orthogonal projector of rank $K-b$. Since $VV^\top=I$, the squared Frobenius error is $\lambda^2(K-b)$. This attains the bound. At $s=0$ just store the mean. The construction uses $K$-dimensional keys and exact arithmetic. It makes no promise about packed bytes or queries outside the test set.
<!-- PROOF_END -->

Try the construction on four orthonormal values. A query assigns its own value nine times the weight of any other. If the goal is to limit the largest error on a single query, would you put one value in the first group or two?

<!-- FIG:grouped_queries -->

With pairs, the first row changes from $(9,1,1,1)/12$ to $(5,5,1,1)/12$. The error vector has coordinates $1/3,-1/3,0,0$ in the original value basis, so its length is $\sqrt{2}/3$. Every row has that error.

With a singleton and a triple, the singleton is exact. Each query in the triple gets equal weights $11/36$ on those three values. Its error is $\sqrt{(4/9)^2+2(2/9)^2}=\sqrt{8/27}$. The mean **squared** error is still $(0+3\cdot8/27)/4=2/9$. The two pairs do better on the worst query.

#### Lab I · Four slots for a smooth group, eight for retrieval

The first calculation replaces 120 slots by the four vertices of a tetrahedron. Each column of $S$ below has mean zero, and $S^\top S/4=I$. A Cholesky factor $B$ gives $BB^\top=H$ for this positive definite key covariance. Solving $AB^\top=C$ completes the construction in Chapter 19.

Predict what halving the query step will do to the output error and the log-mass error. Then compare the second calculation, where eight shared rows must answer 32 different retrieval queries.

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

#### A passage and a slot budget

One possible design keeps $K_{\rm needle}$ selected tokens and divides the remaining tokens into $G$ groups. Matching the first-order response of each group separately uses
$$K_{\rm needle}+G+\sum_{g=1}^G\operatorname{rank}(C_g)$$
slots in all. The count can rise if we also preserve key covariance. A low rank at one anchor says little about distant queries.

> **Badges:** `[OPEN]`

For which models, texts and error tolerances can we find such a partition with far fewer slots than tokens? Test the natural-context hypothesis by choosing the partition on the prefix alone. Hold out the questions. At the same packed memory, compare ordinary passages with passages containing many independent names and codes to retrieve. Record average loss, mean loss on the worst 5% of cases, retrieval accuracy and changes of answer at small decision margins. A model can predict most words well and still lose the one code the reader asks for.

#### The price of preserving order

Return to [the two memories in Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#fig-cache_swap). The keys $-1,+1$ and the two possible values $2,6$ are public. Only the assignment of values to keys is unknown. We may store a message before the query arrives. Set $a=\tfrac12\log 3$ and allow every query between $-a$ and $a$.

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

Take just the two histories that opened [Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html). Both contain a \$1,000 purchase and a \$10 purchase. For this pair, knowing which merchant got the larger payment decides whether high-risk spending reached \$500. Here the missing fact is which key holds the larger value. At $q=0$ we can forget it. At $q=+a$ it changes the decision.

Before replacing a record by a summary, write down a question someone might ask tomorrow and find two records that the summary would merge. What would you have to keep to answer that question?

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

## Part VI Practice Problems & Worked Solutions
### *Query changes, calibration, retrieval and packed memory*

The four problems use the methods of [Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html#sources-and-contributions-for-chapter-19), [Chapter 20](https://localsymmetry.github.io/hidden-information-book/ch20.html#sources-and-contributions-for-chapter-20) and [Chapter 21](https://localsymmetry.github.io/hidden-information-book/ch21.html#sources-and-contributions-for-chapter-21). The numerical examples and worked solutions are Gnomon teaching materials.

<!-- PROBLEM_START: 6.1 | ★ Computation | A large span and a small one -->
A query moves by $\delta$. In head A, a group of 512 tokens has logit span $R_g=0.8$ for this move and cross-covariance rank 5 at the anchor. In head B the span is 24.

**(a)** For each head, bound the total variation between the group's original attention weights and its weights after the move. Use $\tanh(R_g/4)$.

**(b)** Now replace each group with virtual slots. Suppose the anchor mass, key mean and key covariance match, and the replacement span equals the original span. Bound the absolute log-mass error in each head.

**(c)** How few unrestricted slots can preserve the first-order response of the group in A, including its mass and key mean? Would this number suffice for part (b) if the key covariance had rank seven? Does the bound for B establish that a few leading tokens carry most of its attention?

<!-- SOLUTION_START: Worked solution to Problem 6.1 -->
**(a)** Head A gives $\tanh(0.2)\approx0.1974$. Head B gives $\tanh(6)\approx0.999988$, close to the largest possible total variation of 1.

**(b)** Equal spans reduce the bound to $R_g^3/(18\sqrt3)$. For A this is $0.8^3/(18\sqrt3)\approx0.01642$. For B it is $24^3/(18\sqrt3)\approx443.41$. The second bound is $30^3=27{,}000$ times the first. This compares upper bounds, so it does not give the ratio of the errors.

**(c)** Matching the first-order response requires $1+5=6$ slots, a reduction in slot count by a factor of $512/6\approx85.3$. A rank-seven key covariance requires at least eight slots since centering six keys leaves rank at most five. Matching the covariance also does not ensure equal spans.

In B the bound is inconclusive. Starting from a tie, both $(24,0,\ldots,0)$ and $(24,24,\ldots,24,0)$ have span 24. The first concentrates attention on one token for a group of 512. The second leaves 511 tokens tied. Measure the mass outside the proposed retained set.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 6.2 | ★★ Proof | A slot that the calibration never reads -->
**(a)** Take two retained values $V_{\rm sel}=(2,5)^\top$. The only calibration row is $X=(1,0)$ with target $Y=(2.4)$ and ridge penalty $\lambda=0.1$. We use idealized masked weights so zeros are possible.

For general $X$, prove that an unconstrained ridge fit centered at zero has no component in $\ker X$, and that a fit centered at $V_{\rm sel}$ keeps the prior component in $\ker X$. Compute both fits for the given data. What does each predict on the new row $(0,1)$? Does the prior-centered fit keep the prior answer on $(1/2,1/2)$?

**(b)** Two slots have masses 2 and 3, values 10 and 20, and the same projected key $k$. Find one replacement that works for every query in the subspace, even alongside other slots. Verify the grouped sum in Theorem 19.1.

<!-- SOLUTION_START: Worked solution to Problem 6.2 -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 6.3 | ★★★ Counterexamples | Which claim does a retrieval test rule out? -->
Use 64 unit-mass keys $k_i=e_i$ and queries $q_i=12e_i$.

**(a)** Take $V=I_{64}$. A proposed cache uses a fixed bank of 16 value vectors. Its designer predicts RMS Euclidean error per query below 0.10. Use Theorem 21.1 to check the prediction. Could a different choice of attention weights make it true with the same bank size?

**(b)** Now each value independently ranges over 1,024 symbols. The stored bits and query alone must suffice to identify the requested symbol without error on every assignment. How many bits must be stored, even if the decoder can be nonlinear?

**(c)** A proposed merging rule compares raw keys on just one query head. Explain how rotary position embeddings (RoPE), grouped-query attention (GQA) and query–key normalization (QK-Norm) affect the test in Theorem 19.1.

<!-- SOLUTION_START: Worked solution to Problem 6.3 -->
**(a)** The tail has $64-16=48$ singular values, each equal to
$$\lambda=\frac{e^{12}-1}{e^{12}+63}\approx0.999607.$$
The lower bound is $\lambda\sqrt{48/64}\approx0.8657$. Any product of a weight matrix with 16 fixed value rows has rank at most 16. Even freely chosen weights cannot attain 0.10 here. The grouped construction in Chapter 21 attains 0.8657 to four decimal places with unrestricted virtual slots.

**(b)** Two assignments differing at index $i$ must have distinct messages because the same decoder receives query $q_i$ in both cases. There are $1024^{64}$ assignments, so a fixed-length code needs at least $64\log_2 1024=640$ bits. Storing the 64 ten-bit indices attains the count for a decoder that can read the addressed index directly. Part (a) concerns one matrix of answers. Part (b) concerns a family of possible memories.

**(c)** A raw key comparison can miss all three of the following issues.

- **RoPE.** Different positions apply different rotations. Compare the effective keys after their position-dependent rotations and use the corresponding rotated queries.
- **GQA.** Every reader of a shared bank must get the required answers. A difference orthogonal to one head's queries can be visible to another.
- **QK-Norm.** Exact Euclidean normalization can constrain queries to a sphere of positive radius. The sphere has no open interior in the ambient space. The necessity argument for sums of exponentials needs a separate justification. For two individual unit-mass exponentials, equality on the whole sphere still forces equal keys because the sphere spans the space.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 6.4 | ★★★★ Design | The missing 21 MiB -->
Budget memory for a 65,536-token session on a model with 48 attention layers. Each has 8 KV heads and 32 query heads. Each key and each value has 128 coordinates.

**(a)** How much KV memory does the original model need in MiB and GiB at two bytes per coordinate?

**(b)** Consider a hypothetical hybrid with 36 recurrent layers and 12 full-attention layers. Keep 8,192 slots per KV head in each attention layer. Each slot stores a 128-coordinate key at eight bits per coordinate and a 64-coordinate value at four bits per coordinate. Compute the key and value payload in MiB. What compression factor would we quote if we counted only that payload?

**(c)** Add one 16-bit bias per query head sharing each slot, a 16-bit key scale and a 16-bit value scale per slot, and 12 MiB of recurrent state across all 36 recurrent layers. Assume no other allocations, indices, padding or workspace. What fraction of an original slot do the biases cost? What fraction of the new payload per slot? Compute the total, the compression factor and the share of packed memory used by the extra components.

**(d)** A colleague proposes setting $K=65{,}536$ in the orthogonal-needle example to prove that this plan must fail in every head. Which hypothesis would you check first?

<!-- SOLUTION_START: Worked solution to Problem 6.4 -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
