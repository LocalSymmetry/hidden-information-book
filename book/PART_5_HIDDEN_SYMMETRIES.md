# Part V · How to Change a Neural Network Without Losing What Matters

Two networks agree on every input. Round their weights to the nearest available value and their predictions can diverge. Even before rounding, changing one stored fact may affect a different answer in each network. In this part we compare networks by what happens when we edit, compress or reuse them.

---

## Chapter 15 · Different Parameters, the Same Computation
### *Changing coordinates before rounding or removing a channel*

[Sources and contributions](#sources-and-contributions-for-chapter-15)

### Which weights would you round?

Two networks return the input $x$ by computing $w_2(w_1x)$. The first uses weights $1{,}000$ and $0.001$. The second uses $1$ and $1$. Suppose the equipment adds $0.05$ to each weight. Predict the larger error before working out the new outputs at $x=1$.

| Weights | New output at $x=1$ | Relative error |
|---|---:|---:|
| $1{,}000,\ 0.001$ | $51.00255$ | $5{,}000.255\%$ |
| $1,\ 1$ | $1.1025$ | $10.25\%$ |

In the first row $1{,}000.05(0.051)=51.00255$. The first weight multiplies the error in the second by a thousand. We specified an *absolute* error. If both weights instead grow by 5%, both networks return $1.1025$. For a third test, return to the original weights and round each to the nearest tenth. The first network now returns zero for every input because $0.001$ rounds to zero. The second still returns $x$. A preference for one coordinate system needs a model of the errors.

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

#### Balancing before rounding or deletion

Consider the vector $v$ entering a linear map $W_2$. Let $P=\mathbb E[vv^\top]$ be its second moment. Measure the cost of an output error $y$ by $y^\top\Gamma y$ for a fixed positive semidefinite $\Gamma$. Then a change $e$ at $v$ costs $e^\top Q e$, where $Q=W_2^\top\Gamma W_2$. In new coordinates,
$$\widetilde P=MPM^\top,\qquad \widetilde Q=M^{-\top}QM^{-1}.$$
A rescaling that makes a signal twice as large divides the cost of a unit error in that coordinate by four. The product $\widetilde P\widetilde Q=M(PQ)M^{-1}$ has unchanged eigenvalues. Order their square roots $\sigma_1\ge\cdots\ge\sigma_d$ from largest to smallest. These are the **Hankel singular values** of this pair of matrices. In a linear dynamical system the two matrices measure how easily one can reach a state and observe it. Here they measure how much a direction varies and how strongly it affects the output.

Two noise models give two costs. For uncorrelated, centered errors, let the variance in each coordinate equal its signal second moment, or give every coordinate the average variance instead. We omit a common scale factor. The respective costs are
$$J_{\rm chan}=\sum_j\widetilde P_{jj}\widetilde Q_{jj},\qquad J_{\rm row}=\frac{\operatorname{tr}(\widetilde P)\operatorname{tr}(\widetilde Q)}{d}.$$
These are continuous models. Chapter 16 will restrict the choice of stored numbers.

The construction combines [balancing in linear systems](https://doi.org/10.1109/TAC.1981.1102568) with [orthogonal equalization](https://proceedings.mlr.press/v80/mianjy18b/mianjy18b.pdf#page=3). We need to know which step to undo if we later decide to remove a channel.

> **Badges:** `[PROVED]`

> **Theorem 15.1 · Balancing and truncation.** Suppose $P,Q$ are positive definite and every invertible real change of coordinates is allowed. Both costs have the same minimum, attained simultaneously.
> $$\min_M J_{\rm chan}(M)=\min_M J_{\rm row}(M)=\frac{1}{d}\left(\sum_{j=1}^d\sigma_j\right)^2.$$
> First choose coordinates in which $\widetilde P=\widetilde Q=\Sigma=\operatorname{diag}(\sigma_j)$. Then mix the coordinates by an orthogonal matrix that makes the new diagonal entries equal. To reduce the width to $r$ instead, drop the last $d-r$ coordinates **before** mixing. The mean squared error in the specified output metric is $\sum_{j>r}\sigma_j^2$.

> **Badges:** `[NUMERICALLY CHECKED]`

**A calculation with two coordinates.** Take $P=\operatorname{diag}(9,1)$ and $Q=I$. The singular values are 3 and 1. Multiplying the first coordinate by $1/\sqrt3$ balances the pair. Then replace the two coordinates by their sum and difference, each divided by $\sqrt2$.

| Coordinates | Diagonal of $\widetilde P$ | Diagonal of $\widetilde Q$ | $J_{\rm chan}$ | $J_{\rm row}$ |
|---|---|---|---:|---:|
| Original | $(9,1)$ | $(1,1)$ | 10 | 10 |
| Balanced | $(3,1)$ | $(3,1)$ | 10 | 8 |
| Balanced and mixed | $(2,2)$ | $(2,2)$ | 8 | 8 |

Suppose we can store just the first coordinate. Should we mix before deleting the second?

<!-- PROOF_START: Compare the two deletion costs -->
Setting coordinate 2 to zero gives cost $\widetilde P_{22}\widetilde Q_{22}$. Before mixing, that is $1\cdot1=1$. After mixing, it is $2\cdot2=4$. Mixing spreads the sensitive direction across both channels. This helps when both are noisy and hurts when one must disappear. Chapter 20 applies the distinction to stored attention values.
<!-- PROOF_END -->

<!-- WORKED:mixing -->

<!-- PROOF_START: Construct the coordinates and prove the bound -->
Factor $Q^{1/2}P^{1/2}=(Q^{1/2}M^{-1})(MP^{1/2})$. Its singular values are the $\sigma_j$. Expand the product as a sum of outer products, one per coordinate. The sum of singular values is a norm, called the nuclear norm. For an outer product this norm is the product of the two vector lengths. The triangle inequality gives
$$\sum_j\sigma_j\le\sum_j\sqrt{\widetilde Q_{jj}\widetilde P_{jj}}.$$
Apply Cauchy–Schwarz first against the all-ones vector, then to the vectors of square roots of the two diagonals. The square of the right side is bounded by both $dJ_{\rm chan}$ and $dJ_{\rm row}$.

Diagonalize $P^{1/2}QP^{1/2}=U\Sigma^2U^\top$. Direct substitution shows that $M_{\rm bal}=\Sigma^{1/2}U^\top P^{-1/2}$ balances the pair. In that basis deleting coordinate $j$ incurs error $\sigma_j^2$, and the costs add because the sensitivity matrix is diagonal. This truncation is optimal among rank-$r$ linear reconstructions. Indeed, a map $B$ of rank at most $r$ leaves cost $\|Q^{1/2}(I-B)P^{1/2}\|_F^2$. The Eckart–Young theorem bounds this below by the same squared singular-value tail.

A normalized Hadamard matrix $H_d$ has entries of magnitude $1/\sqrt d$. When one exists, $M=H_d M_{\rm bal}$ sets every diagonal entry of both transformed matrices to the average singular value. At any width, one can instead rotate two coordinates whose diagonal entries bracket that average. By continuity one entry reaches the average. Leave it fixed and repeat on the remaining coordinates, which have the same average. Either construction attains both bounds.
<!-- PROOF_END -->

An orthogonal change alone preserves both traces and hence $J_{\rm row}$. A diagonal scaling alone preserves each product in $J_{\rm chan}$. The example needs both steps. With singular data the inverses in the proof can fail. Check the supported directions and the output metric before reducing the problem.

Here is a way to use the table when you have a model to compress. Decide whether you will remove a channel or keep both and round their values. The last row is a good candidate for rounding both. The middle row is a good place to remove one. Write down the error you expect before you test the actual rounding rule.

### A check on the answer you saved

Return to the students who wrote 1, 7 and 9. A reader might need the difference between the scores for 1 and 7. A second reader needs 1 against 9. Make one row of each score difference across examples and scale each row to length one.

If the rows point in the same direction, keep a single number for each image. If they point in slightly different directions, one number can no longer reproduce both exactly. The angle tells us what we lose if we try.

<!-- FIG:reader_angle -->

Suppose we can tolerate losing 10% of each row’s squared length. How large an angle permits one shared line?

<!-- PROOF_START: Find the largest angle -->
The line halfway between the two rows is within $\theta/2$ of each. Any other line is at least that far from one of them. Projecting onto the halfway line loses a fraction $\sin^2(\theta/2)$ of each squared length. The limit is therefore $\theta=2\arcsin\sqrt{0.1}\approx36.87^\circ$. At $30^\circ$ one coordinate suffices under this error allowance.
<!-- PROOF_END -->

The diagram also gives a cost for storing both rows exactly when each reader has norm at most one. At $30^\circ$ the two coordinates together need energy 1.5, compared with 2 for saving the scores separately. [Study 5](https://localsymmetry.github.io/hidden-information-book/study05.html#theorem-15-3) derives the curve.

> **Badges:** `[EMPIRICAL]`

In the handwriting test, sharing reduced the median cost from 2 to 1.807. At equal energy, the gain bound improved from 1 to 0.9505. Did that let us guarantee even one more decision against a disturbance of length 0.25? The median was **242 out of 242 for both methods**. We would keep the two direct scores.

### Before and after rounding

For a proposed coordinate change in a trained network, first compare logits *before* rounding on the same inputs. Record the largest absolute logit difference, the mean KL divergence and how often the winning token changes. A discrepancy here calls for checking normalization, position rotations and shared weights, especially whether the output matrix still shares the input embeddings. Passing these tests on a sample cannot establish an algebraic identity on all inputs.

Now round the two models. In the first example, undoing the scale of $1{,}000$ could never restore a weight rounded to zero. [Chapter 16](https://localsymmetry.github.io/hidden-information-book/ch16.html) asks when a rounding rule respects the same changes of coordinates as the network.

#### Sources and contributions for Chapter 15

Balancing two matrices comes from linear systems. We apply it to the second moments of hidden activations and the sensitivity of the output. The example shows why deleting one coordinate and rounding both call for different choices.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [15.1](#theorem-15-1) | [Minimum roundoff](https://doi.org/10.1109/TCS.1976.1084254), [balancing](https://doi.org/10.1109/TAC.1981.1102568) and [equalization](https://proceedings.mlr.press/v80/mianjy18b/mianjy18b.pdf#page=3) | Choose coordinates for noise, then compare the deletion cost before and after mixing |

The companion follows a [shared reader](https://localsymmetry.github.io/hidden-information-book/study05.html), an [edit to one fact](https://localsymmetry.github.io/hidden-information-book/study06.html) and a [bit that must remain writable](https://localsymmetry.github.io/hidden-information-book/study07.html). It then traces [noise through a network](https://localsymmetry.github.io/hidden-information-book/study08.html) and asks what [a command](https://localsymmetry.github.io/hidden-information-book/study09.html) or [a late sign](https://localsymmetry.github.io/hidden-information-book/study10.html) forces the machine to store.

[Source notes for Studies 5–10](https://localsymmetry.github.io/hidden-information-book/study10.html#sources-and-contributions-for-chapter-15) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/15.md)

---

## Chapter 16 · Quantization Is a Discrete Decision Problem
### *Rounding a weight, compensating for the error and deciding where to spend a bit*

[Sources and contributions](#sources-and-contributions-for-chapter-16)

#### What moves when a weight doubles?

A file format offers three values, $-1,0,1$. Round $0.4$ to the nearest one. Now multiply $0.4$ by two, round, then divide the result by two. The first calculation gives zero. The second gives $1/2$. Doubling the weight moved it past the boundary at $0.5$.

What would happen if we doubled the permitted values too?

<!-- FIG:quantizer_grid -->

Try $w=0.25$ and then $w=0.26$. The figure sends ties to zero, so the first two rows agree at $0.25$. On the next step doubling only the weight crosses the boundary. For every $1/4<w\le1/2$, the original grid returns zero and the rescaled calculation returns $1/2$.

A **codebook** $\mathcal C$ lists the vectors a quantizer may store. For a finite nonempty codebook in $\mathbb R^n$ and positive definite matrix $M$, let
$$P_{\mathcal C,M}(w)=\arg\min_{c\in\mathcal C}(w-c)^\top M(w-c).$$
This is the set of all nearest codewords. For an invertible change of coordinates $G$, use $M'=G^{-\top}MG^{-1}$ so that corresponding displacements have equal cost.

[QuaRot](https://arxiv.org/pdf/2404.00456#page=3) exploits compensating rotations in a network. The question here concerns a single rounding operation. Include every tied minimizer in its answer.

> **Badges:** `[PROVED]`

> **Theorem 16.1 · When rounding respects a coordinate change.** The equality
> $$P_{\mathcal C',M'}(Gw)=G P_{\mathcal C,M}(w)$$
> holds for every $w$ if and only if $\mathcal C'=G\mathcal C$.

**Proof.** If every codeword moves with the input, the two lists of costs agree entry by entry because
$$(Gw-Gc)^\top M'(Gw-Gc)=(w-c)^\top M(w-c).$$
Conversely, take $w=c$ for any $c\in\mathcal C$. Its only nearest codeword is itself. The equality then forces $Gc\in\mathcal C'$. For any $c'\in\mathcal C'$ take $w=G^{-1}c'$ and reason in reverse. This gives both inclusions. $\square$

Even with equal sets, a program that returns one value must make corresponding choices at ties. On our three-level grid the reflection $G=-1$ maps the codebook onto itself. Would choosing the larger codeword at each tie respect reflection?

<!-- PROOF_START: Test the two midpoints -->
> **Badges:** `[COUNTEREXAMPLE]`

The larger nearest codeword at $0.5$ is 1. At $-0.5$ it is 0. Reflecting the first answer gives $-1$, so this tie rule breaks the symmetry. Choosing the codeword closest to zero resolves both ties consistently on this grid.
<!-- PROOF_END -->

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

<!-- PROOF_START: Work out the second rounding decision -->
First set $q_1=0$. The new second weight is $0.4+0.99(0.4)=0.796$, so $q_2=1$. The second rounding residual is $-0.204$. The total error is
$$0.0199(0.4)^2+(-0.204)^2=0.0448.$$
Direct rounding leaves $0.4(x_1+x_2)$, with mean square $0.16(2+2\cdot0.99)=0.6368$. For a separate check, the compensated pair leaves $0.4x_1-0.6x_2$, with mean square $0.16+0.36-2(0.4)(0.6)(0.99)=0.0448$.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why the row and column pivots multiply -->
Set $E_{ij}=\delta_{ij}/(V_{ii}U_{jj})$. Each earlier column $j$ contributed $\delta_{ij}U_{jk}/U_{jj}$ to the difference between $b_k$ and the value at rounding. Including the final error at $k$ gives $b-Q_{i,:}=V_{ii}E_{i,:}U$. Each earlier row $a$ contributed $V_{ai}E_{a,:}U$ to the difference between the original row and $b$. Summing gives $W-Q=V^\top E U$. Now $UHU^\top=I$ and $V\Gamma V^\top=I$, so
$$L(Q)=\operatorname{tr}\big((V\Gamma V^\top)E(UHU^\top)E^\top\big)=\|E\|_F^2.$$
The two sets of pivots follow by substituting for $E_{ij}$.
<!-- PROOF_END -->

> **Badges:** `[NUMERICALLY CHECKED]`

On 15 synthetic problems with $24\times32$ weight matrices at 3 bits, we measured a maximum relative discrepancy of $1.26\times10^{-14}$ in double precision. Our quadratic loss was 56% lower than for one-dimensional GPTQ and 84% lower than for rounding to nearest. The identity accounts for the loss of a given sequence of choices. A different sequence could do better.

#### Which layer gets the extra bit?

Every pivot satisfies $0<S_j\le H_{jj}$. Two matrices can have identical diagonal entries and quite different pivots, as the correlation example shows. The product $\prod_j S_j=\det H$ does not determine the sum. A diagonal matrix can have arbitrarily small determinant and still satisfy $\sum_j S_j=\operatorname{tr}H$.

> **Badges:** `[NUMERICALLY CHECKED]`

In one example two layers with identical weights both had trace 64. Their pivot sums were 2.95 and 64. The two allocations below used the same average of 2.5 bits per weight.

| How the layers were priced | Bits for the correlated layer | Bits for the isotropic layer | Measured GPTQ loss |
|---|---:|---:|---:|
| Errors before compensation | 3 | 2 | 4.6586 |
| Errors after compensation | 2 | 3 | 1.0354 |

Reversing the allocation cut the loss by a factor of 4.50 in this example. Equal traces alone would give no reason to choose either allocation.

#### A rotation and a new pivot order

Return to $P=\operatorname{diag}(9,1)$ and $Q=I$ from Chapter 15. Here $Q$ again denotes the downstream metric. In the original basis the two pivots of $P$ sum to 10. A rotation can produce
$$\widetilde P=\begin{pmatrix}7&\sqrt{12}\\\sqrt{12}&3\end{pmatrix}.$$
Check its trace and determinant. The eigenvalues are still 9 and 1, but the pivots are now $7-12/3=3$ and $3$. Their sum is 6. With product 9 they cannot have a smaller sum.

<!-- PROOF_START: The minimum in any dimension -->
For positive definite $P,Q$ under unrestricted invertible changes of coordinates, define
$$J_{\rm comp}=\frac{\operatorname{tr}(\widetilde Q)}{d}\sum_j S_j(\widetilde P).$$
Apply the arithmetic–geometric mean inequality to the eigenvalues of $\widetilde Q$ and the pivots of $\widetilde P$. Their respective products are the two determinants, so
$$J_{\rm comp}\ge d\det(\widetilde P\widetilde Q)^{1/d}=d\det(PQ)^{1/d}.$$
Take $M=RQ^{1/2}$. This makes $\widetilde Q=I$ for every orthogonal $R$. The geometric mean decomposition of Jiang, Hager and Li provides a rotation $R$ giving equal triangular diagonal magnitudes in the required elimination order, hence equal Schur pivots. Both inequalities are then equalities.

Chapter 15's minimum for $J_{\rm row}$ divided by this minimum equals $(\operatorname{AM}(\sigma)/\operatorname{GM}(\sigma))^2$, where the two means use the Hankel singular values. A rotation chosen to equalize pivots after balancing can leave $\widetilde Q$ nonscalar. In that case it misses the second equality condition.
<!-- PROOF_END -->

In this example the lowest cost for the marginal noise models was 8. The compensated model reaches 6 because the second weight is allowed to respond to the first error. The two numbers refer to different procedures.

> **Badges:** `[EMPIRICAL]`

There is a further cost when a continuous repair must be rounded again. In the `PA-AM` test, projecting a ridge correction on the SwiGLU `down_proj` back onto the discrete two-bit GGML codebook raised validation KL from 0.35524 to 0.39048. A local quadratic loss by itself has no way to say how much the final token probabilities will change. In the next chapter an encoder improves reconstruction on every one of 252 tensors. What happens to the model’s predictions?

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

## Chapter 17 · The Token That Was Almost Invisible
### *How calibration weights affect attention, token probabilities and answer choices*

[Sources and contributions](#sources-and-contributions-for-chapter-17)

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

#### The weight of the first token

Look at layers 32 through 35. Away from sequence starts, relative key error before normalization fell from 0.233 to 0.179, and cosine similarity after normalization rose from 0.9697 to 0.9820. At the start of a sequence the cosine similarity fell from 0.982 to 0.849.

There were 13 sequence starts in 32,768 tokens, about 0.04%. That counts tokens. The trace of $H_0$ counts **squared input lengths**. Suppose the root mean square of a starting vector is one tenth that of an ordinary vector, as estimated here. What fraction of the trace belongs to those 13 positions?

<!-- PROOF_START: Compare the two denominators -->
In units where an ordinary vector has squared length one, a starting vector contributes about $0.1^2=0.01$. The share is
$$\frac{13(0.1)^2}{32{,}755+13(0.1)^2}\approx3.97\times10^{-6}\approx0.0004\%.$$
Counting the positions alone overstates their share of the trace by a factor of about 100. The trace share describes the calibration metric. It says nothing directly about attention probabilities.
<!-- PROOF_END -->

A position that repeatedly attracts a large fraction of attention is called an **attention sink**. A single poorly reconstructed key there can affect many later predictions. To see when this happens, hold the query and the values fixed. For a head with scores $q_u^\top k_t/\sqrt d$, probabilities $\alpha_{ut}$ and output $o_u=\sum_{t\le u}\alpha_{ut}v_t$, the derivative for $t\le u$ is
$$\frac{\partial o_u}{\partial k_t}=\frac{\alpha_{ut}}{\sqrt d}(v_t-o_u)q_u^\top.$$
Indeed, increasing one score increases its own weight and takes weight from every other position. The net change points from the current average toward $v_t$. Even a high-weight key has zero first-order effect if $v_t=o_u$, or if its perturbation is perpendicular to the query.

Chapter 10 gives the RMSNorm derivative $DN(k)=I/r(k)-kk^\top/(d\,r(k)^3)$ before learned gains. A tangential change scales by $1/r(k)$. Here the key entering normalization is the *projected* vector, whereas the trace above measures the projection's *input*. A small input norm alone does not determine this amplification.

<!-- PROOF_START: From a local weight change to token KL -->
Let $e=\operatorname{vec}(E)$ and let $z_u$ denote the logits at position $u$. Write $p_u=\operatorname{softmax}(z_u(W))$ for the teacher probabilities. At the teacher logits the gradient of the forward KL vanishes and the Hessian is $F_u=\operatorname{diag}(p_u)-p_up_u^\top$. This follows by differentiating the log of the sum of exponentials. With locally bounded third derivatives and fixed nonnegative weights $w_u$, Taylor expansion gives
$$\sum_u w_u D_{\rm KL}\big(p_u\Vert\operatorname{softmax}(z_u(W+E))\big)=\tfrac12\sum_u w_u(J_u e)^\top F_u (J_u e)+O(\|e\|^3).$$
For a shared linear layer the logit Jacobian satisfies $J_u e=\sum_t B_{ut}Ex_t$, where $B_{ut}$ carries a local output change at $t$ to the logits at $u$ through the rest of the network. The quadratic metric on $e$ is therefore $\sum_u w_u J_u^\top F_u J_u$. Substitution produces cross terms between uses of the same weight. The reconstruction test adds separate squares and ignores those terms. The expansion is local, so at low precision the higher-order remainder also deserves attention.
<!-- PROOF_END -->

#### Giving sequence starts more weight

Collect three groups of input vectors from the calibration tokens. The first group is every position, as before. For the other two, cut the same tokens into 64 pieces of 512 and run each piece with no earlier context. Position 0 of every piece gives 64 starts. Positions 1 through 3 give 192 vectors from the early prefix. In group $g$, compute $H_g=N_g^{-1}\sum_{t\in g}x_t x_t^\top$. Assume each group has positive trace. Scale all three matrices to the trace $\tau$ of the first one, then choose positive weights $\omega_g$ summing to one.
$$H_\omega=\sum_g\omega_g\,\frac{\tau}{\operatorname{tr}H_g}H_g.$$
The mixture has trace $\tau$. Each group receives exactly its assigned share. In particular,
$$\operatorname{tr}(E H_\omega E^\top)=\sum_g\omega_g h_g(e),\qquad h_g(e)=\tau\frac{\sum_{t\in g}\|Ex_t\|^2}{\sum_{t\in g}\|x_t\|^2}.$$
This is trace normalization. How should we choose the shares?

Suppose we can bound the effect of each group on the output we care about. Write $A_g e$ for its contribution to the linearized response. The constant $L_g$ measures how large that response can be relative to the group's reconstruction error.

The choice that minimizes the first factor below has the same form as [Neyman allocation](https://doi.org/10.2307/2342192). The sensitivity constants play the role of stratum weights times standard deviations.

> **Badges:** `[PROVED]`

> **Theorem 17.1 · A bound for a weighted calibration loss.** Suppose $Ae=\sum_g A_g e$ and $\|A_g e\|\le L_g\sqrt{h_g(e)}$. Then
> $$\|Ae\|^2\le\left(\sum_g\frac{L_g^2}{\omega_g}\right)\left(\sum_g\omega_g h_g(e)\right).$$
> If every $L_g>0$, the first factor has unique minimum $(\sum_gL_g)^2$ at $\omega_g=L_g/\sum_j L_j$.

**Proof.** Bound $\|Ae\|$ by the sum of the group norms. Apply Cauchy–Schwarz to the vectors with entries $L_g/\sqrt{\omega_g}$ and $\sqrt{\omega_g h_g(e)}$. For the minimum, apply it again with second vector $\sqrt{\omega_g}$. Equality now requires $L_g/\omega_g$ to be constant. $\square$

Minimizing the first factor need not minimize the whole bound. The theorem also needs the constants $L_g$, and we never measured them. In the experiment we chose the weights $(0.65,0.25,0.10)$ for all positions, starts and early prefix **by hand**. They do not come from Theorem 17.1. The `Gnomon v2.1` encoder also shrank off-diagonal terms by 20%, using
$$H_{\rm reg}=0.80H_\omega+0.20\operatorname{diag}(H_\omega),$$
where $\operatorname{diag}$ keeps just the diagonal in a matrix of the same size. There was a third change. To keep the calculation stable, the encoder adds a fraction of the average diagonal entry to every diagonal entry. This is called **damping**. The fraction was 0.01 in the first encoder and 0.05 in `Gnomon v2.1`.

> **Badges:** `[EMPIRICAL]`

Next we took the stock file and replaced only its keys with keys from the revised encoder. Validation KL on `V` was 0.46996, which is 15.31% below the stock file. An earlier test of this kind had given 0.46670, with WikiText-103 perplexity down 6.46%. We could not recover the exact keys or the damping behind that one, so we use the later figure. Applied across all 36 layers, the block and rank-32 Nyström approximation with Woodbury updates gave KL 0.35524. The full matrix gave 0.32951. Thus the smaller method recovered $(0.55493-0.35524)/(0.55493-0.32951)\approx88.59\%$ of the full matrix's improvement. The reported ratio of full to approximate metric memory ranged from 8.9 to 33.8.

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

#### When can a lower KL hide a wrong answer?

<!-- FIG:fig06_attention_sink -->

> **Badges:** `[EMPIRICAL]` · `[FAILED GATE]`

For `IQ3_XXS` against stock `L`, mean KL fell 25.10% and perplexity fell 3.71%. Yet 30 answers became correct and 48 became incorrect. The accuracy change was $(30-48)/500=-0.036$, a loss of 3.6 percentage points. The plan allowed a loss of at most 0.50 points, so the file failed. The two-sided sign test on the 78 changed answers gives $p=0.0535$. A study can reject a candidate for missing a performance target even when the test does not reach the 5% significance level.

The tie distribution below appears in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). We use it to check when a lower average KL can still hide a changed answer.

> **Badges:** `[PROVED]`

> **Theorem 17.2 · The first tie.** Let $p$ be a positive distribution with unique leader $p_1$ and runner-up $p_2$. The smallest forward KL that allows any competitor to tie or beat the leader is
>
> $$
> \min_{q:\,\exists j>1,\,q_j\ge q_1}D_{\mathrm{KL}}(p\Vert q)
> =p_1\log\frac{2p_1}{p_1+p_2}+p_2\log\frac{2p_2}{p_1+p_2}.
> $$

**Proof.** Suppose rival $j$ ties or beats the leader. Put $s=p_1+p_j$ and $t=q_1/(q_1+q_j)$, so $t\le1/2$. Grouping answers 1 and $j$, the chain rule for KL gives
$$D_{\mathrm{KL}}(p\Vert q)\ge p_1\log\frac{p_1}{st}+p_j\log\frac{p_j}{s(1-t)}.$$
The right side decreases in $t$ up to $p_1/s$, which exceeds $1/2$. The cheapest permitted value is therefore $t=1/2$, at a cost of $p_1\log(2p_1/s)+p_j\log(2p_j/s)$. Its derivative in $p_j$ is $\log(2p_j/s)<0$, so the runner-up is the cheapest rival. Replacing $p_1$ and $p_2$ by their average and leaving every other answer alone attains the bound. $\square$

[Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/study02.html#theorem-14-1) in the companion prices the loss of several ranks at once, in either direction of KL.

The **decision margin** is the winning score minus its nearest rival, whether or not the winner is correct. For $p=(0.52,0.45,0.03)$ the distribution $(0.485,0.485,0.03)$ reaches the tie at just 0.00253 nats. If the logits change by $\delta$, any pairwise margin changes by at most $\max_j\delta_j-\min_j\delta_j\le2\|\delta\|_\infty$. These are tests for one distribution or one decision. The mean token KL in the table was measured on a separate set of texts.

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

> **Theorem 17.3 · Choosing an allocation using a surrogate.** Let $a^*$ minimize the true loss $L$ and let $\widehat a$ minimize the surrogate $\widehat L$ over the same nonempty feasible set $\mathcal A_B$. If $\sup_{a\in\mathcal A_B}|L(a)-\widehat L(a)|\le\epsilon$, then $L(\widehat a)\le L(a^*)+2\epsilon$.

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

#### Lab F · Protecting the first position

Take one input $(0.1,0)$ and 2,500 copies of $(0,1)$. The reference weight is $(1,-1)$. The first candidate $(-1,-1)$ reproduces every ordinary output but reverses the first one. The second candidate $(1,-1.1)$ preserves the first output but changes every ordinary one. The trace share of the first input is about 0.0004%, as in the estimate above. The lab uses two-dimensional inputs so we can follow the entire calculation.

Assign the first coordinate a fraction $\omega$ of the trace. How far must the slider move before rounding changes? Predict the threshold from the two squared errors.

<!-- EXPLORE:sink -->

The two costs are $4\omega$ and $0.01(1-\omega)$. They cross at $\omega=1/401$, about 0.249%. Inside `read_attn` the key has coordinates $(k,s)$, where $k$ is the weighted input and $s$ is the sum of the input coordinates. The score is six times the first coordinate after RMS normalization with zero stabilizer. The function returns the attention share of position zero for every prefix.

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

With the first codeword all 2,501 positions have the same normalized first coordinate. The first position gets exactly $1/2501$ of the last token’s attention. With the second codeword, its share is within 0.005 of the reference. Here the group matrices are diagonal, so the shrinkage step does nothing. In this toy example the change comes entirely from reweighting. In the real model [the mixture also did most of the work](#which-change-helped).

In the original study, the revised encoder used the same calibration tokens and existing `llama.cpp` kernels. The reported `TG128` throughput ratios were close to one for the measured stock comparisons. Reusing this test set to choose another weighting would turn it into development data. A new comparison needs fresh texts and questions.

One key can affect many token predictions. A weight in a looped network can affect the same prediction at several depths. Chapter 18 follows those contributions to see when they add and when they cancel.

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

## Chapter 18 · When a Transformer Thinks Twice
### *The value and cost of a second reading*

[Sources and contributions](#sources-and-contributions-for-chapter-18)

Your model can run the same block again before giving its answer. That saves the space for a second set of weights. It also gives a small rounding error a second chance to reach the output.

Try the three updates below. Each stores the same wrong number. Predict which one will give the **right** answer after two passes.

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

#### Errors from the same weights

Let $e$ be a shared weight perturbation. The Jacobian $J_s$ describes the effect at the final output of changing just the copy used at pass $s$. The chain rule includes all later passes in $J_s$. To first order, the total change is $\sum_{s=1}^T J_s e$. Write $v_s=J_s e$ and assume at least one $v_s$ is nonzero.

When the contributions consistently reinforce one another, we see **coherent error**. The **coherence ratio** compares the actual squared length of this sum with the sum of squares.
$$\mathcal R_T=\frac{\|\sum_s v_s\|^2}{\sum_s\|v_s\|^2}=1+\frac{2\sum_{s<t}\langle v_s,v_t\rangle}{\sum_s\|v_s\|^2}.$$

> **Badges:** `[PROVED]`

The ratio lies in $[0,T]$ by Cauchy–Schwarz. The lower endpoint means complete cancellation. At the upper endpoint every $v_s$ is the same vector. A value of one means the cross terms sum to zero, even if individual terms are large. This is the shared-use calculation of Chapter 17 with a pass index in place of a tensor index.

The ratio is a local prediction. We can check it by rounding the shared weights, running the actual model and comparing the two outputs. [Study 11](https://localsymmetry.github.io/hidden-information-book/study11.html) works through that calculation for 17 weights and 16 indices in Lab G. Here we will price a different error, one that enters afresh at every step.

### How many passes should we run?

We can answer this for a toy model. It takes an error that shrinks with every pass, takes another that grows, and adds them. A best stopping point is therefore built in. The model shows how to find it. It does not tell you how many passes a transformer should run.

Suppose each pass gives another noisy reading of an initial state. If we can discard a reading for free, collecting one more can never increase the best possible estimation error. A required update to a drifting state has a different cost. We will keep the two errors separate.

**Observability** asks whether clean readings determine the starting state. For the linear system $x_{s+1}=Ax_s$ and $y_s=Cx_s$, stack the observations.
$$\mathcal O_T=\begin{pmatrix} C\\CA\\\vdots\\ CA^{T-1}\end{pmatrix},\qquad \ker\mathcal O_{T+1}\subseteq\ker\mathcal O_T.$$
Each extra reading can only remove ambiguities. Once an entire new block of rows adds no direction, the row space is closed under multiplication by $A$. Every future block stays in that space. This is the Krylov plateau. Repeating a reading can still reduce variance.

Take $A=\operatorname{diag}(\rho,1)$ with $\rho>1$, $C=I$, and observations with centered noise of identity covariance across coordinates and times. Write $S_T=\sum_{s=0}^{T-1}\rho^{2s}$. Separately, suppose a drift variable starts at $d_0=0$ and obeys $d_{s+1}=\rho d_s+\sigma\xi_s$ with independent centered unit-variance innovations independent of the observations. Every additional pass requires another drift update. The drift never touches the readings or the estimate. That independence is an assumption, and it is what lets us add the two errors.

The two ingredients are standard. More readings shrink the [error of the initial estimate](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=20). Running the drift update again [propagates its variance](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4). When does the second cost exceed the first saving?

The next theorem is numbered 18.2 because [Theorem 18.1](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) is in the research companion.

> **Badges:** `[PROVED]`

> **Theorem 18.2 · A stopping rule for a toy drift model.** Define risk as the expected squared error of the least-squares estimate of $x_0$ from $T$ observations plus $\mathbb E[d_T^2]$. Then
> $$R_T(\sigma)=\frac1T+\frac1{S_T}+\sigma^2 S_T.$$
> For $\sigma>0$ the earliest minimizing depth $T^\star(\sigma)$ is the first integer $T\ge1$ for which
> $$\sigma^2\ge h_T,\qquad h_T=\frac{1}{S_T S_{T+1}}+\frac{1}{T(T+1)\rho^{2T}}.$$
> Such a depth always exists.

**Proof.** The two observation columns are orthogonal, with squared lengths $S_T$ and $T$. Least squares divides each column's dot product with the observations by its squared length. This gives error variances $1/S_T$ and $1/T$. Expanding the recurrence gives $d_T=\sigma\sum_{s=0}^{T-1}\rho^{T-1-s}\xi_s$. By independence the variances add to $\sigma^2 S_T$.

Now subtract the risk at $T$ from the risk at $T+1$. Using $S_{T+1}-S_T=\rho^{2T}$ gives
$$R_{T+1}-R_T=\rho^{2T}(\sigma^2-h_T).$$
The threshold for $\sigma^2$ decreases strictly to zero. The first nonnegative difference therefore gives the earliest minimum. At equality $T$ and $T+1$ tie. With $\sigma=0$ every difference is negative, so there is no finite minimum. Meanwhile the smallest singular value of $\mathcal O_T$ is $\sqrt T$, which keeps growing. $\square$

<!-- FIG:fig07_loops_horizon -->

**Lab H.** Vary the drift while keeping the observation matrix fixed. Which depth minimizes risk in each row?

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

[Study 12](https://localsymmetry.github.io/hidden-information-book/study12.html) follows the signal in a calculation with a late plus or minus sign. We tried another way to test a loop. This time we gave the simplest comparison method every piece of information our intervention used.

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

[Inspect the 64 comparisons](https://localsymmetry.github.io/hidden-information-book/labs/loop-returns.html#switchTest). [Study 13](https://localsymmetry.github.io/hidden-information-book/study13.html) follows all 72 writes through one question. [Study 14](https://localsymmetry.github.io/hidden-information-book/study14.html) proves what averaging guarantees for log loss and shows why accuracy can still fall.

### A state can remember more than its answer

On one nearly tied question we changed an early state and then restored both displayed answer probabilities on the next two passes. On the fourth pass the winner changed. Matching the display had left something else available to the computation.

[Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html) asks what the next query can still find in a transformer’s memory. We will start with the same two numbers the river gauge saw at noon and at dusk.

#### Sources and contributions for Chapter 18

We combine the variance of an initial estimate with a separate cost for accumulated drift. The tradeoff is assumed, and the theorem locates its minimum. The register and number tests show why measuring a path and measuring its value require different comparisons. We also recount the register test and show that its control fell below guessing.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [18.2](#theorem-18-2) | [Least squares](https://web.stanford.edu/class/ee363/lectures/011_observ.pdf#page=20) and [variance propagation](https://web.stanford.edu/class/ee363/lectures/021_kf.pdf#page=4) | In a toy model with independent drift, the first depth at which another reading costs at least as much as it saves |

[The research companion](https://localsymmetry.github.io/hidden-information-book/study11.html) contains the alternating tables, the two-reader calculations and the full loop experiments. The numbering here and in the companion follows the original seven results.

[Source notes for Studies 11–14](https://localsymmetry.github.io/hidden-information-book/study14.html#sources-and-contributions-for-chapter-18) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/chapter18)

---

## Part V Practice Problems & Worked Solutions
### *Rounding, allocation decisions and repeated use of the same weights*

In each problem state what stays fixed. Is it a coordinate system, the number of stored bits, the table of indices or the number of passes? The choice affects which comparison answers the question.

These problems draw on [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#sources-and-contributions-for-chapter-15), [Chapter 16](https://localsymmetry.github.io/hidden-information-book/ch16.html#sources-and-contributions-for-chapter-16), [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#sources-and-contributions-for-chapter-17) and [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#sources-and-contributions-for-chapter-18). The examples and solutions are Gnomon teaching materials.

<!-- PROBLEM_START: 5.1 | ★ Computation | Which layer needs more bits? -->
**(a)** A layer takes two centered inputs with covariance
$$H_A=\begin{pmatrix}1&0.98\\0.98&1\end{pmatrix}.$$
We round the first weight, leaving $\delta_1=w_1-q_1$. Find the mean squared output error if we leave the second weight alone. Then find the increment $\Delta_2$ to the second weight that minimizes the error. By what factor does this reduce the error when $\delta_1\ne0$?

**(b)** A second layer of the same size has $H_B=I_2$. Compare the traces, the two Schur pivots and their geometric means. What can a rule based on the trace alone tell us about the relative cost of compensated rounding?

**(c)** Model the rounding variance in column $j$ by $v_j=c\,2^{-2b_j}$, with the same $c>0$ throughout. Treat the column rates $b_j$ as continuous and assume the optimum is interior. With $b_1+b_2$ fixed, minimize $S_1v_1+S_2v_2$. At equal average rates, how many times larger is the optimized cost of layer B? If the total bit budget is now shared across the two layers, how many more bits per weight should B receive?

<!-- SOLUTION_START: Worked solution to Problem 5.1 -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.2 | ★★ Proof | When can a local improvement be trusted? -->
**(a)** Let $Q$ round to the nearest point in $\mathcal C=\{-1,0,1\}$. At $w=0.35$ compare $Q(w)$ with $Q(3w)/3$. How would you change the codebook so the two calculations agree for every weight, assuming corresponding tie rules?

**(b)** Two groups have response bounds $L_1=1$ and $L_2=3$. Choose positive weights summing to one. Use Cauchy–Schwarz to minimize $L_1^2/\omega_1+L_2^2/\omega_2$ and prove uniqueness. Compare the minimum with the value for equal shares.

**(c)** Let an allocation $\widehat a$ minimize $\widehat L$ over a finite nonempty set of files under a common byte budget. Suppose $|L(a)-\widehat L(a)|\le\epsilon$ for every feasible file. Prove $L(\widehat a)\le\min_a L(a)+2\epsilon$. Can equality occur?

<!-- SOLUTION_START: Worked solution to Problem 5.2 -->
**(a)** Direct rounding gives $Q(0.35)=0$. Scaling gives $Q(1.05)/3=1/3$. Moving the codebook to $3\mathcal C=\{-3,0,3\}$ moves every decision boundary by the same factor. The second calculation now returns zero. This works everywhere by Theorem 16.1.

**(b)** Apply Cauchy–Schwarz to the two vectors with entries $\sqrt{\omega_g}$ and $L_g/\sqrt{\omega_g}$.
$$\sum_g L_g^2/\omega_g=\left(\sum_g\omega_g\right)\left(\sum_g L_g^2/\omega_g\right)\ge\left(\sum_gL_g\right)^2=16.$$
Equality requires $L_g/\omega_g$ to be the same for both groups. The sum constraint fixes $(\omega_1,\omega_2)=(1/4,3/4)$. Uniform weights give $1/(1/2)+9/(1/2)=20$, 25% above the minimum.

**(c)** Let $a^\star$ minimize $L$. Use the error bound at each of the two files.
$$L(\widehat a)\le\widehat L(\widehat a)+\epsilon\le\widehat L(a^\star)+\epsilon\le L(a^\star)+2\epsilon.$$
For equality, let the true costs be $0$ and $2\epsilon$ and the estimated costs both be $\epsilon$. A tie rule that selects the second file loses exactly $2\epsilon$.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.3 | ★★★ Diagnosis | A tied decision and a table swap -->
**(a)** A teacher assigns probabilities $p=(0.55,0.43,0.02)$ to three answers. Find the nearest distribution in forward KL at which answer 2 ties or beats answer 1. Compute the original log-probability margin and the smallest possible $\ell_\infty$ logit change that closes the margin.

**(b)** A two-pass model reads the same index $q_i$ from two tables, $c^A=\mu+v$ and $c^B=\mu-v$. Give a concrete example in which both passes contribute equally and the second table cannot reduce the best loss. Explain why.

**(c)** In a different linearized fit, keep $\mu$ fixed and write $L(t)=\|r_0+tDv\|^2$. You measure $L(1)=1.40$, $L(-1)=1.00$ and $L(0)=1.15$. Which table order is better? Is that order at unit magnitude the best possible choice if we can scale $v$ freely?

<!-- SOLUTION_START: Worked solution to Problem 5.3 -->
**(a)** Average the two leading probabilities and leave the third alone. Theorem 17.2 gives $q^\star=(0.49,0.49,0.02)$ and
$$D_{\rm KL}(p\Vert q^\star)=0.55\ln(0.55/0.49)+0.43\ln(0.43/0.49)\approx0.0073654\text{ nats}.$$
This is a tie. Transferring an arbitrarily small additional mass from answer 1 to answer 2 gives a strict reversal.

The log-probability margin is $m=\ln(0.55/0.43)\approx0.24613$. Since the difference of two logit changes is at most $2\|\delta\|_\infty$ in magnitude, we need $\|\delta\|_\infty\ge m/2$. Taking $\delta=(-m/2,m/2,0)$ attains the bound, about 0.12307.

**(b)** Let the model return the average of the two table values for each weight. Each output is $(\mu_{q_i}+v_{q_i}+\mu_{q_i}-v_{q_i})/2=\mu_{q_i}$. The offsets cancel, so every choice of $v$ gives the same loss as the tied table $v=0$. No gain is possible. [Theorem 18.1](https://localsymmetry.github.io/hidden-information-book/study11.html#theorem-18-1) in the companion computes the gain for any fixed list of indices.

**(c)** Subtract the two orders. Their difference $0.40=4\langle r_0,Dv\rangle$ is positive, so swapping the tables reduces the loss from 1.40 to 1.00. Averaging the two losses removes the cross term. This gives $\|Dv\|^2=(1.40+1.00)/2-1.15=0.05$. Thus
$$L(t)=1.15+0.20t+0.05t^2=0.95+0.05(t+2)^2.$$
The best setting is $t=-2$. It predicts a loss of 0.95 if that scaling is permitted and the linearized calculation remains applicable.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.4 | ★★★★ Design | Which errors cancel, and when should the loop stop? -->
**(a)** Compute the coherence ratio $\mathcal R_4$ for each sequence of scalar contributions $(1,1,1,1)$, $(1,-1,1,-1)$ and $(1,1,-1,1)$. Does a ratio of one require independent errors?

**(b)** Three targets $w=(0,1,5)$ must use the one-bit indices $q=(0,0,1)$. The odd-pass shares are $a=(0.75,0.25,0.50)$, giving effective weights $\widehat w_i=a_i c^A_{q_i}+(1-a_i)c^B_{q_i}$. Minimize the sum of squared errors first for a tied table $c^A=c^B$, then for separate tables. Which storage costs are equal?

**(c)** In Theorem 18.2 take $\rho=2$ and $\sigma=0.05$. Evaluate the risk for $T=1,\ldots,5$. Use the threshold inequality to prove which depth is best over *all* positive integers.

<!-- SOLUTION_START: Worked solution to Problem 5.4 -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
