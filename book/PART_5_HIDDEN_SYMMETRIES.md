# Part V · How to Change a Neural Network Without Losing What Matters

Two networks agree on every input. Round their weights to the nearest available value and their predictions can diverge. Even before rounding, changing one stored fact may affect a different answer in each network. In this part we compare networks by what happens when we edit, compress or reuse them.

---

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

<!-- PROOF_START: Compare the two deletion costs -->
Setting coordinate 2 to zero gives cost $\widetilde P_{22}\widetilde Q_{22}$. Before mixing, that is $1\cdot1=1$. After mixing, it is $2\cdot2=4$. Mixing spreads the sensitive direction across both channels. This helps when both are noisy and hurts when one must disappear. Chapter 20 applies the distinction to stored attention values.
<!-- PROOF_END -->

<!-- PROOF_START: Construct the coordinates and prove the bound -->
Factor $Q^{1/2}P^{1/2}=(Q^{1/2}M^{-1})(MP^{1/2})$. Its singular values are the $\sigma_j$. Expand the product as a sum of outer products, one per coordinate. The sum of singular values is a norm, called the nuclear norm. For an outer product this norm is the product of the two vector lengths. The triangle inequality gives
$$\sum_j\sigma_j\le\sum_j\sqrt{\widetilde Q_{jj}\widetilde P_{jj}}.$$
Apply Cauchy–Schwarz first against the all-ones vector, then to the vectors of square roots of the two diagonals. The square of the right side is bounded by both $dJ_{\rm chan}$ and $dJ_{\rm row}$.

Diagonalize $P^{1/2}QP^{1/2}=U\Sigma^2U^\top$. Direct substitution shows that $M_{\rm bal}=\Sigma^{1/2}U^\top P^{-1/2}$ balances the pair. In that basis deleting coordinate $j$ incurs error $\sigma_j^2$, and the costs add because the sensitivity matrix is diagonal. This truncation is optimal among rank-$r$ linear reconstructions. Indeed, a map $B$ of rank at most $r$ leaves cost $\|Q^{1/2}(I-B)P^{1/2}\|_F^2$. The Eckart–Young theorem bounds this below by the same squared singular-value tail.

A normalized Hadamard matrix $H_d$ has entries of magnitude $1/\sqrt d$. When one exists, $M=H_d M_{\rm bal}$ sets every diagonal entry of both transformed matrices to the average singular value. At any width, one can instead rotate two coordinates whose diagonal entries bracket that average. By continuity one entry reaches the average. Leave it fixed and repeat on the remaining coordinates, which have the same average. Either construction attains both bounds.
<!-- PROOF_END -->

An orthogonal change alone preserves both traces and hence $J_{\rm row}$. A diagonal scaling alone preserves each product in $J_{\rm chan}$. The example needs both steps. With singular data the inverses in the proof can fail. Check the supported directions and the output metric before reducing the problem.

### Two readers, one protected bank

Return to the [handwriting exercise](https://localsymmetry.github.io/hidden-information-book/ch14.html#the-answer-disappeared-did-the-distinction). An old reader needs to distinguish **1 from 7**. Another needs **1 from 9**. Both distinctions can disappear behind the single word *odd*. If we want to preserve them, should we store two independent scores, a common representation, or nothing extra?

A **bank** is a short vector of features saved at a chosen boundary. A **reader** maps that vector to the desired scores. Width counts coordinates. Energy is the sum of squared feature values in a specified metric. Halving the stored values forces a linear reader to double its weights. It then doubles the effect of any fixed additive error in storage.

#### First decide which layer can supply each distinction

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

#### A width calculation misses the cost of noise

For the next result, let $T_1,T_2$ be real matrices with the same number of columns. They may describe responses on the same examples or maps of the same whitened input. A common bank $F$ must admit two readers $W_i$ satisfying

$$
W_i F=T_i,\qquad \|W_i\|_{\mathrm{op}}\le \ell_i,\qquad \ell_i>0.
$$

In these coordinates the energy is $\|F\|_F^2=\operatorname{tr}(F^\top F)$. The operator norm is the largest gain on a unit input. A disturbance of length $\epsilon$ in the bank changes reader $i$ by at most $\ell_i\epsilon$. Assume arbitrary linear combinations in the accessible target span. Put $A=T_1^\top T_1/\ell_1^2$ and $B=T_2^\top T_2/\ell_2^2$. For a symmetric matrix $D$, write $D_+$ for the matrix obtained by replacing negative eigenvalues by zero. In $\operatorname{tr}(D_+)$ take the positive part first.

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

#### Can sharing save energy without saving a coordinate?

Two unit score rows meet at an angle $\theta$ between $0$ and $\pi/2$. Cap both gains at one. For a positive angle, choose axes in their plane so the first row is $(1,0)$ and the second is $(c,s)=(\cos\theta,\sin\theta)$. Then
$$A-B=\begin{pmatrix}s^2&-cs\\-cs&-s^2\end{pmatrix}.$$
The trace is zero and the determinant is $-s^2(s^2+c^2)=-s^2$. The eigenvalues are therefore $\pm s$. Theorem 15.3 gives a shared energy of $1+\sin\theta$, compared with 2 for separate storage.

At $30^\circ$ the cost is 1.5, yet two coordinates are still necessary. At zero angle the two rows coincide, so one coordinate and one unit of energy suffice. Width can jump while the energy changes continuously.

<!-- FIG:reader_angle -->

Suppose we can tolerate losing 10% of each row’s squared length. How large an angle permits one shared line?

<!-- PROOF_START: Find the largest angle -->
The line halfway between the two rows is within $\theta/2$ of each. Any other line is at least that far from one of them. Projecting onto the halfway line loses a fraction $\sin^2(\theta/2)$ of each squared length. The limit is therefore $\theta=2\arcsin\sqrt{0.1}\approx36.87^\circ$. At $30^\circ$ one coordinate suffices under this error allowance.
<!-- PROOF_END -->

In [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#when-can-two-passes-share-a-smaller-reader) the same calculation will help us fit two readers with several rows.

**Where is the signal stored?** Suppose the final reader can use the first coordinate for free and the only raw feature is $(1,1)$. Both readers want $(0,1)$ with unit gain. Storing the residual would cost 1. Storing the actual available feature costs 2, then the free reader cancels its first coordinate.

There is an exact repair. Let $R$ project off the common free space, $U$ be the allowed raw row space, and $L$ take each vector in $R(U)$ back to its shortest preimage in $U$. Write the residual targets as $T_iR$. If their rows lie in $R(U)$, lift each row by $L$ and apply Theorem 15.3 to $T_iR L^\top$. Project any stored row off $U\cap\ker R$. Its residual stays fixed, its norm cannot increase, and the new row is the unique shortest lift. Linearity makes the same statement true of every reader combination. Conversely, projecting a lifted solution recovers the required residuals. This assumes both tasks have the same free space and can use it without restriction. If each task gets a different free coordinate, the single row $(1,1)$ can supply either coordinate by subtraction.

#### Test the cheaper rival

On the frozen handwriting model in Chapter 14, divide each old score difference by its training root mean square. Storing those two numbers directly costs 2 in mean squared norm. The shared construction cost a median of 1.807 at unit gain. At matched energy 2, its median worst reader gain was 0.9505 instead of 1. We measured the two score errors on fresh images. Neither exceeded $10^{-8}$ in any run.

Did the extra machinery help a decision? For an additive disturbance of length at most 0.25, certify a binary answer only if its signed margin exceeds 0.25 times that reader's gain. Both designs certified a median 242 out of 242 eligible pair decisions. Some images enter both questions. For this use, save the two direct scores. A tighter bound had no median decision benefit.

[The bank lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/protected_bank.py) constructs the factors. [The constrained-storage lab](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/raw_bank.py) checks the lift. The proofs of Theorems 15.2 and 15.3 concern the given score tables. Generalization to fresh images is a separate measurement.

### Which facts can we move separately?

A reader can report the contents of either of two boxes. A third reader reports whether the contents match. All three always answer correctly. You want to replace the first fact and leave the second alone. **What should happen to the third answer?**

If you replace A by B in the pair (A,A), the answer must change from Yes to No. If you replace A by B in (A,C), the answer must stay No. So we need to know how a change combines with the surrounding facts. In [the two-box lab](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html), the comparison followed the last position even when the reported letters changed. Those answers leave open how the decoder computes equality.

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

> **Theorem 15.4 · The unavoidable edit error.** Let $D(P)$ be the span of all measured edit errors over every recipient and donor. With $b_0=\dim M(U\cap V)$ and $u=\dim MU$, for every nonnegative integer $r$,
>
> $$
> \min_{P^2=P,\ \operatorname{rank}P\le r}\dim D(P)
> =\max\{b_0,u-r\}.
> $$
>
> Allowing any fixed linear map of rank at most $r$ gives the same minimum. In particular, exact replacement is possible precisely when $M(U\cap V)=0$ and $r\ge u$.

<!-- PROOF_START: The obstruction and the editor that attains it -->
Subtract the desired vector. In the donor difference, first move from $(a,b)$ to $(c,b)$ and then to $(c,d)$. The measured errors span exactly

$$
D(P)=M(P-I)U+MPV.
$$

Both terms occur separately by keeping one fact fixed. For $w\in U\cap V$, subtract the errors $M(P-I)w$ and $MPw$ to obtain $Mw$ up to sign. Also $MU\subseteq D(P)+\operatorname{im}(MP)$. These facts give the lower bounds.

Choose a basis of $M(U\cap V)$, extend it to a basis of $MU$, and lift the added vectors to $U$. Keep $k=\min(r,u-b_0)$ of the added lifts. Their span is disjoint from $V$. Complete a basis of $U$ with the other added lifts, lifts in the intersection for its image basis, and a basis of $U\cap\ker M$. Project onto the kept lifts, killing all the other basis vectors and all of $V$. This is consistent because the killed part of $U$ contains $U\cap V$. Extend by zero on any remaining complement. The resulting projection has rank $k$ and leaves error span of dimension $u-k$.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why the construction does not depend on the chosen basis -->
The vectors in each component expand entirely in disjoint sets of basis vectors. The component spaces therefore form a direct sum. Its coordinate projections carry out all replacements. Conversely any exact split has zero intersection by Theorem 15.4. A basis chosen from its two sides must restrict to a basis on each side, by the direct sum. No expansion can cross that split. Thus the algorithm respects every admissible split, even when the intermediate graph changes with the basis.
<!-- PROOF_END -->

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

> **Theorem 15.5 · A test that survives loops.** Take a nonzero real tensor on at least three exposed axes and remove the unused directions on each axis. Choose any connected graph on those axes. For each edge $ij$ let $F_{ij}$ be the unfolding with that pair as rows and let $G_{ij}=F_{ij}F_{ij}^\top$. The dimension of the solution space in symmetric matrices $X_i$ of
>
> $$
> (X_i\otimes I-I\otimes X_j)G_{ij}=0
> $$
>
> is the number of finest simultaneous orthogonal blocks. Even a path of pairs suffices.

<!-- PROOF_START: How pairs detect a global block -->
The column spaces of $F$ and $FF^\top$ agree over the reals, since $\|F^\top z\|^2=z^\top FF^\top z$. Each equation therefore tests equality of two actions on the full tensor. Equality propagates along the comparison graph.

Why do we need a third axis? Write $X_i,Y_i$ for two solutions acting on axis $i$, suppressing the action superscripts. On $T$ we can move each action to a different axis. Operators on distinct axes commute. Choose $i,j,k$ distinct. Then
$$X_iY_iT=X_iY_jT=Y_jX_iT=Y_jX_kT=X_kY_jT=X_kY_iT=Y_iX_kT=Y_iX_iT.$$
We removed unused directions, so the unfolding on axis $i$ has full row rank. Thus $X_iY_i=Y_iX_i$. On each axis, simultaneously diagonalize a basis of the symmetric solutions. A nonzero tensor entry can connect only coordinates with identical lists of eigenvalues. Each list gives a block, and the projector onto each block solves the equations. Every solution is scalar on each block, so the number of blocks equals the dimension of the solution space. Any other valid split groups some of those blocks together.
<!-- PROOF_END -->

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

<!-- PROOF_START: Fill the missing corner -->
The first three outputs determine the affine rule $1/2-(x_1+x_2)/10$. It predicts $3/10$ at $11$, short by $1/30$. A fourth feature $x_1x_2$ with coefficient $1/30$ repairs the answer. Setting bit 1 to zero replaces this feature by zero, while setting it to one replaces it by $x_2$. Both writes are linear on the four stored coordinates. The extra product disappears if the reader can divide.
<!-- PROOF_END -->

[Try the fourteen-bit example](https://localsymmetry.github.io/hidden-information-book/labs/one-division.html). You can make two memories agree, change the same bit in both, and compare three ways of answering.

> **Theorem 15.6 · The cost of a linear answer.** Suppose the stored features may be arbitrary real functions of all $n\ge1$ bits. Require each specified write to act by one fixed matrix, exactly, on the stored vector. With one division at readout, $n+1$ features suffice and even an arbitrary readout cannot do better. With a linear readout the exact minimum is $2^n$. A constant feature counts toward the width.

<!-- PROOF_START: What the update matrices force us to keep -->
Store a constant and the bits. Every write is linear in these coordinates and one division gives the answer. To see why fewer cannot suffice, write $\phi$ for any exact code. Each $v_i=\phi(e_i)-\phi(0)$ is nonzero. Resetting coordinate $j$ to zero fixes $\phi(0)$ and every $v_i$ except $v_j$, which it kills. Subtract that reset from the identity to isolate any one coefficient in a linear dependence. Also $\phi(0)$ cannot be zero because a linear write must take it to a distinguishable code. These $n+1$ vectors are therefore independent.

For the linear readout, expand $f$ in products of subsets of bits. The span of the stored feature functions contains $f$ and is closed under every reset. Resetting bit $i$ removes the products containing it. Subtracting this reset keeps just those products. Applying the appropriate choice to every bit isolates any individual term.

The coefficient of a product of $k$ distinct bits is

$$
n\int_0^1 t^{2n-1}(t-1)^k\,dt
=\frac{(-1)^k}{2\binom{2n+k}{k}}.
$$

Indeed, expand $n\int_0^1 t^{2n-1}\prod_i(1+(t-1)x_i)\,dt$. Every coefficient is nonzero. All $2^n$ products are independent and storing them realizes every write. This proves the claim.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why overlapping groups cannot save space -->
Zero resets isolate each stored monomial, as in Theorem 15.6. Writing ones forces all of its subsets to be available too. Products of monomials on bits take unions of their index sets. To get the full term some $d$ available sets must cover all bits. Assign each bit to just one covering set. Its group and every subset of that group are available. The groups share only the empty subset.

A group of size $a$ costs $2^a-1$ beyond the constant. Moving a bit from a group of size $a$ to one of size $b\le a-2$ saves $2^{a-1}-2^b>0$. Thus the minimum requires balanced groups and no extra terms. Conversely, splitting any monomial across the groups realizes it with at most $d$ factors. Finally every function within error less than one of parity has positive correlation with parity. Under uniform independent bits, every term missing even one bit has zero correlation with parity.
<!-- PROOF_END -->

Each layer of binary products can double the degree. For twelve bits the sequence of minimum widths is $4096,127,29,17,13$ at depths zero through four. This counts stored coordinates. Evaluating an arbitrary polynomial on them can still take a great deal of work.

If a particular switch changes much more often than the others, isolating it can be worth the extra storage. The [full argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Depth.md) gives a way to choose the groups from write frequencies. It also asks what changes if we only need correct answers for the next few edits.

### How fragile is one layer?

[Flip a bit in the attention lab](https://localsymmetry.github.io/hidden-information-book/labs/head-gain.html). Begin with eight switches. All three circuits agree on every input. Now let each head make an error of at most one ten-thousandth. Two of the circuits can give the wrong sign.

In the first two circuits each head takes a weighted average. Its query is fixed. Each visible slot reads at most one bit and has value between $-1$ and $1$. Flipping that bit multiplies the slot's positive weight before normalization by at most $\kappa$ in either direction. The list of slots is fixed. The answer is a constant plus a linear combination of head outputs.

If the output weights are $w_j$, errors of size $\delta$ at the head outputs can add up to exactly $\delta\sum_j|w_j|$. Call the sum of absolute weights the **gain**. We are testing the worst error signs and treating the final mixing as exact.

> **Theorem 15.8 · The price of an exact answer.** For $n\ge2$ and a finite $\kappa>1$, the smallest possible gain for exact signed parity in this model is
>
> $$
> G_*=2^{n-1}\prod_{j=1}^{n-1}\left(1+\frac{n}{j(\kappa-1)}\right).
> $$
>
> If each head can choose which bit value to favor at each position, this gain takes at least $2^{n-1}$ heads and that many suffice. With no constraint on gain, $n$ heads suffice and are necessary.

<!-- PROOF_START: How the best single head determines the best layer -->
Let $\chi=(-1)^{\sum_i x_i}$. The largest possible $|\mathbb E[h\chi]|$ for one head under uniform bits is $1/G_*$. To see why, pool the slots that read the same bit. Assign constant slots to any pool. If a bit is absent the correlation vanishes. Call the bit value with the larger pooled weight $x_i=1$, breaking ties either way. Reversing a bit only changes the sign of the correlation. Normalize the lower weights $a_i$ to sum to one. The weight for bit $i$ is then $a_i+d_ix_i$, with $0\le d_i\le(\kappa-1)a_i$.

Write $h=\sum_i N_i(x_i)/D$, where $D=1+\sum_j d_j x_j$ and $|N_i(x_i)|\le a_i+d_ix_i$. Insert $1/D=\int_0^\infty e^{-uD}\,du$ and sum over the bits. In the term for bit $i$, the two possible numerators combine as $N_i(0)-e^{-ud_i}N_i(1)$. Each other bit contributes a nonnegative factor $1-e^{-ud_j}$. Thus for fixed weights the largest magnitude is attained by slot values $+1$ at zero and $-1$ at one. This maximizes each numerator difference and makes all terms nonnegative.

Now add one to the head output. This leaves its parity correlation unchanged because $\mathbb E[\chi]=0$. Its numerator simplifies to $2\sum_i a_i(1-x_i)$. The term for bit $i$ now contributes $2a_i$ times the factors from the other bits. Increasing each $d_j$ to its allowed maximum can only increase those factors. For each $u$ write $g(a)=1-e^{-(\kappa-1)ua}$. Averaging over the $2^n$ inputs gives the bound

$$
2^{1-n}\int_0^\infty e^{-u}\sum_i a_i \prod_{j\ne i}g(a_j)\,du.
$$

Averaging any two masses $a,b$ increases both $g(a)g(b)$ and $a g(b)+b g(a)$, by monotonicity and concavity. At equal masses substitute $y=e^{-(\kappa-1)u/n}$ and write $b=n/(\kappa-1)$. This gives $2^{1-n}b\int_0^1 y^{b-1}(1-y)^{n-1}\,dy$. Repeated integration by parts yields $2^{1-n}\prod_{j=1}^{n-1}j/(j+b)=1/G_*$. Equality gives, up to sign and bit flips, the head with weights $1,\kappa$ and values $+1,-1$.

The whole answer must have correlation one. At minimum gain every head must therefore maximize this correlation in the required direction. Each maximizing head is a translated copy of the same function on the cube, after transferring its sign to the output weight. Every nonconstant Walsh coefficient of that function is nonzero. To cancel all the intermediate interactions, the combined weights on translations $t$ must be of the form $2^{-n}(C+G_*\chi(t))$. At most half can vanish. Choosing $C=G_*$ uses only even flips. The output constant removes the mean.

For the independent head count, clearing the positive denominators gives a polynomial whose degree is at most the number of heads. It has the sign of parity, so its degree is at least $n$. Conversely, $n$ distinct reciprocal functions of the count together with a constant interpolate all $n+1$ answers. The [complete proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/AttentionGain.md) includes the equality conditions and the case of inexact answers.
<!-- PROOF_END -->

At eight bits and $\kappa=3$ the best gain is $42{,}240$. The resulting error can be $4.224$. Now require every position in a head to use the same two weights and values, one slot per bit. The optimum rises to about $2{,}879{,}082$, and eight heads attain it. We can even calculate which eight settings to use. They occur at the alternating peaks and troughs of a rational Chebyshev function.

The difference grows exponentially with the number of bits. At any fixed ratio cap above one, the $n$th root of the ratio of these two optimal gains tends to a number strictly above two. The [design formula and proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Tied.md) give both growth rates. These are optima over all head counts. At a common head budget the comparison is still open here.

#### Can another layer protect the answer?

In a **routed binary tree**, each pair of children sends its signs to a parent. If the signs agree, it should send $+1$. If they disagree, it should send $-1$. Give each parent time to pull its answer close to a sign before it goes any further. An error that stays within the same small interval at every parent stays there all the way to the root.

For example, two fixed-query heads can combine the incoming values $u,v$ into

$$
y=1-2d\,\frac{\tanh(d/2)}{\tanh(1/2)},\qquad d=(u-v)/2.
$$

When $u=v$ this gives $+1$. Opposite signs give $d=\pm1$ and the answer $-1$. Another head can apply $y\mapsto\tanh(y/2)/\tanh(1/2)$. That map fixes both signs and contracts errors near them. Sixteen repetitions return the error to at most $0.01$ even with the same $0.0001$ error budget after every head. The weight ratio stays below three.

<!-- PROOF_START: Where do the two heads and sixteen repetitions come from? -->
Let $A=\tanh(1/2)$ and $m=(u+v)/2$. Give one head scores $(u/2,v/2)$ and the other $(-u/2,-v/2)$. Both use values $(u,v)/1.05$. Their weighted averages are $h_\pm=(m\pm d\tanh(d/2))/1.05$. The combination $1-1.05(h_+-h_-)/A$ is the desired $y$.

If each child is within $0.01$ of its sign, then $|d|\le1.01$. Differentiating $y$ with respect to $d$ gives a slope bounded in magnitude by $2(1.01)/A$. Including both head errors puts $y$ within $0.01(2.02)/A+2.1(0.0001)/A<0.045$ of the right sign.

Use scores $(y/2,-y/2)$ and values $(1,-1)$ for the next head and divide its output by $A$. Within $0.05$ of either sign, the derivative magnitude is at most $1/(2A\cosh^2(0.475))<0.88$. Thus each repetition sends an error $e$ to at most $0.88e+0.0001/A$. After sixteen repetitions the bound is below $0.88^{16}(0.045)+0.0001/(0.12A)<0.01$. Each score has magnitude at most $0.525$, so the ratio of weights is bounded by $e^{1.05}<3$.
<!-- PROOF_END -->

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

> **Theorem 15.9 · Reading one distinction through a stack.** In a linear stack, let $v_j$ be the nonzero state at stage $j$ produced by a unit task input, with suffix map $Q_j$ from there to the final state. Add errors after each stage, including the last, with $\sum_j\|e_j\|^2\le1$. Over arbitrary real task inputs, the smallest worst-case squared error in recovering that input is
>
> $$
> \sum_j\frac{1}{\|v_j\|^2}
> +\min_{w^\top v_L=1}\sum_j
> \left\|Q_j^\top w-\frac{v_j}{\|v_j\|^2}\right\|^2 .
> $$
>
> The first cost is forced by the strength of the signal at each stage. The second is the price of using a single final reader.

<!-- PROOF_START: Why the extra cost is a sum of squares -->
Take any final linear reader $w$ with $w^\top v_L=1$. At each cut $Q_j^\top w$ pairs to one with $v_j$. Its component parallel to $v_j$ is exactly $v_j/\|v_j\|^2$. The remaining component is perpendicular. The squared worst error is $\sum_j\|Q_j^\top w\|^2$ by Cauchy–Schwarz, attained by aligning the collection of errors with the pulled-back readers. Pythagoras gives the displayed expression.

Why can a nonlinear decoder do no better? Put $C=\sum_jQ_jQ_j^\top$. It is positive definite since $Q_L=I$. The minimum over readers is $1/(v_L^\top C^{-1}v_L)$, attained by a multiple of $C^{-1}v_L$. To move a clean final state $a v_L$ to zero, take $e_j=-a Q_j^\top C^{-1}v_L$. Their total squared norm is $a^2v_L^\top C^{-1}v_L$. At the largest allowed $a$, both $a$ and $-a$ can give exactly the same observation. No decoder can guarantee a smaller error on both.
<!-- PROOF_END -->

The extra cost is zero precisely when each map between measured layers sends directions perpendicular to the current signal into directions perpendicular to the next signal. The [matrix version](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Composition.md) treats several facts at once. For a nonlinear model the formula applies to a linearization at one example. A finite change of fact needs its own test.

#### Same blocks, different order

[Move one disturbance through two networks](https://localsymmetry.github.io/hidden-information-book/labs/composition.html). Each block adds or subtracts half of the second coordinate from the first. Both networks have 32 additions and 32 subtractions. They return every input unchanged. On the two inputs $(1,0)$ and $(-1,0)$, the hidden states also agree at every depth across networks.

The first network frequently reverses direction. The second makes long runs. An error arriving in the middle of a run misses the earlier steps that would have canceled its effect.

> **Theorem 15.10 · When two answers can collide.** Let block $j$ send $(x,z)$ to $(x+d_jz,z)$, with $\sum_jd_j=0$ and $s_j=\sum_{i\le j}d_i$. Now bound every coordinate error separately by $\delta$ after every block. Starting from $(1,0)$ and $(-1,0)$, the first error budget at which two runs can end at the same point is
>
> $$
> \delta_*=\frac{1}{L+\sum_{j=1}^L|s_j-t|},
> $$
> where $t$ is any median of the partial sums $s_j$.

<!-- PROOF_START: How to force a collision and prove it is the first -->
The remaining coefficients after block $j$ sum to $-s_j$. Read $x+t z$ at the end. An error at block $j$ therefore enters with coefficients $(1,t-s_j)$. The maximum possible change is $\delta$ times the denominator above. A median minimizes that denominator. Below the threshold the original sign survives.

For the positive input, subtract $\delta_*$ in the first coordinate after each block. In the second coordinate subtract $\delta_*$ at the lower half of the sorted heights and add it at the upper half, ordering tied heights arbitrarily. For odd $L$ use zero at the middle rank. The second-coordinate errors sum to zero. Their effects on the reader all push toward zero. The final state is exactly the origin. Opposite errors take the negative input to the same point.
<!-- PROOF_END -->

<!-- FIG:shear_paths -->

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

Now let every message have expected squared length at most one on clean inputs. Add independent centered noise with covariance $zI$ after every message, including the leaves. The root reports its answer without an extra disturbance. Choose the best possible weights for each tree, requiring the exact clean answer. [Change the noise and watch the best tree change](https://localsymmetry.github.io/hidden-information-book/labs/selectivity.html).

> **Theorem 15.11 · When to finish a pair.** Among all bilinear binary trees on these four inputs, finish both pairs separately when $0<z<(\sqrt{17}-1)/8$. Above this threshold, finish one pair and read the other two bits one at a time. Both arrangements are optimal at the threshold. Their difference in mean squared error, chain minus balanced, is $z(1-z-4z^2)$.

<!-- PROOF_START: How to compare every tree -->
For this task a cut splitting $b$ pairs has rank $r=2^b$ and equal nonzero singular values after probability weighting. Each complete pair contributes a rank-one factor. Each split pair contributes a scaled identity. The [proof for general trees](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) shows that the optimal allocation on such a cut divides the unit power evenly among its $r$ required directions. In coordinates where the clean second moment is the identity, a disturbance then contributes $rz$ times the identity. The two children are independent. Their second moments multiply at a normalized merge, which has orthonormal rows.

So each leaf starts at $q=1+2z$. Multiply the child numbers at a merge and add $rz$, except at the root where we just multiply. Subtract the clean second moment, one, to get the squared error. Joining a matched pair gives $A=q^2+z$. Joining unrelated bits gives $q^2+4z$ and increases the cost. A triple always splits one pair. There are just two shapes, giving best errors $A^2-1$ and $(Aq+2z)q-1$. Subtraction gives the claim.
<!-- PROOF_END -->

<!-- FIG:message_trees -->

For example, at $z=0.1$ the leaf factor is $q=1.2$. Completing a pair gives $A=1.54$. The first tree has error $1.54^2-1=1.3716$. At $z=0.5$, $q=2$ and $A=4.5$. Now the chain gives $(4.5\cdot2+1)2-1=19$, $0.25$ less than the first tree.

The deeper tree has to keep an unfinished comparison alive. What does it gain? Errors from parallel branches can multiply when they meet. An error on an ancestor of another noisy node adds to the earlier error, without multiplying it. Thus any one product of errors uses a set of nodes in which no node is above another. Such a set is called an **antichain**. A chain has fewer places for products of errors to arise, at the cost of carrying the unfinished comparison.

With $m$ pairs the first change happens at a variance asymptotic to $\log(11/6)/(5m)$. Even a small disturbance per message can matter on a large task. A second example in the [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) needs only width two for exact computation. A different tree using width four beats every width-two tree under noise.

#### What can we learn from a network we already have?

Consider two messages $(u,a)$ and $(v,b)$, with $a=b=0$ on every clean input. The reader returns $uv+2ab$. If you change $a$ alone, nothing happens. The same goes for $b$. Change them together and you discover an interaction that none of the clean examples revealed.

> **Theorem 15.12 · The sibling test.** In a bilinear tree computing a nonzero finite task exactly, assume independent, full-support inputs and independent centered isotropic disturbances of positive variance at every nonroot message. For each message, project its clean coordinate functions onto the required task functions using the input probabilities. Call the span of the resulting message vectors its active space. The excess noise cost from reading outside those spaces vanishes exactly when every sibling pair passes one test. Replacing the two messages by arbitrary vectors must give zero output whenever either replacement is perpendicular to its active space, for every clean outside setting.

<!-- PROOF_START: Why testing neighbors can detect distant interactions -->
Expand the output in the added errors. Each product involves branches with no ancestor relation. Different products are orthogonal in expectation because some centered disturbance occurs in only one of them. In each product the part of its coefficient tensor outside the product of the active spaces contributes a separate squared norm, weighted by the corresponding variances.

Vanishing of all those terms implies the sibling test. Conversely, passing each sibling test also places each single-message reader in its active space, by inserting the other sibling's clean value. These readers span the active space by the task rank at that cut. Thus pulling any active reader back through a merge puts it in the tensor product of the two child spaces. Begin with the entire output space and repeat down the tree. Every product coefficient has the required support. The [full derivation](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) gives a second-moment calculation that avoids listing the products.
<!-- PROOF_END -->

An audit can separate three costs. Did the message leave power unused or spend it on an irrelevant function? Did it distribute the remaining power poorly among the necessary functions? Did a later merge read noise from an extra direction? In this model a minimum-width network can remove all three costs at once. Weight sharing, extra paths and nonlinear decisions can change the answer.

#### Which heads can share keys?

A query decides between two visible keys using their score difference. That difference equals the log ratio of the two attention probabilities, with any fixed bias accounted for. What would it cost to have two heads use the same keys?

Pick a reference key $k_0$. A **key contrast** is a difference $k_i-k_0$. In each head $h$, make a table with one row for each possible query $x$ and one column for each contrast $i$, ordered the same way across heads. Enter every dot product before the usual division by $\sqrt d$. Assign positive probabilities $p_h(x)$ to all queries and positive probabilities $p(i)$ to all contrasts, using the same contrast probabilities in every head. The weighted table is
$$M_h[x,i]=\sqrt{p_h(x)p(i)}\,q_h(x)^\top(k_i-k_0).$$
The matrix $M_h^\top M_h$ records how the different comparisons vary together across queries. If we include all pairs instead, the differences must agree with one another. For example, the score for $i$ against $j$ must equal the score for $i$ against 0 minus the score for $j$ against 0.

> **Theorem 15.13 · Sharing keys without an extra noise cost.** Fix width $d$, positive head weights and the product grid just described, with common contrast probabilities. Allow arbitrary query and key tables that preserve the clean scores of these comparisons. Give the query and key difference independent centered isotropic noise with fixed positive variances, common across heads. A group can share keys exactly if its vertically stacked score table has rank at most $d$. Among feasible groups, the optimal average squared error in log attention odds equals the separate optimum exactly when all $M_h^\top M_h$ agree.

<!-- PROOF_START: What is forced on the key side -->
Choose positive head weights $a_h$ summing to one. Stack the tables $\sqrt{a_h}M_h$ vertically to form $M$. Sharing gives $M=QK^\top$ with $d$ columns per factor, so the rank is at most $d$.

Conversely, at rank at most $d$ use a singular value decomposition, padding the factors with zero columns if necessary. Divide the query rows of $Q$ by $\sqrt{a_h p_h(x)}$ and the contrast rows of $K$ by $\sqrt{p(i)}$. With the reference key set to zero, the latter rows give the keys themselves. For an all-pairs table the columns of this $K$ lie in the row space of $M$, so after undoing the weights they obey the same difference identities as the scores. Thus we can again recover the keys from the contrasts against 0.

For query and key-difference variances $z_q,z_k$, the mean squared error is

$$
z_q z_k+\frac{z_k\|Q\|_F^2+z_q\|K\|_F^2}{d}.
$$

This follows by expanding the noisy dot product and averaging the three uncorrelated error terms. The balanced singular value factorization minimizes the numerator. Every minimizing key factor satisfies $KK^\top=\sqrt{z_k/z_q}(M^\top M)^{1/2}$, as shown by [completing squares](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md). A tie with separate heads requires a common factor optimal for each head, forcing equal right Gram matrices. Conversely when the Grams coincide the stack has that same Gram, so the balanced factorization gives a tie.
<!-- PROOF_END -->

[Try three heads](https://localsymmetry.github.io/hidden-information-book/labs/selectivity.html#sharing). One reverses every strict preference of the first head. Those two can share for free under the stated measure. A third head merely swaps which comparison is strong. It has the same singular values as the first and costs more to pair with it.

This is a test for the choice of source. The value read from that source still needs a separate test. The calculation allows arbitrary vectors at the dot product. A fixed position rule or projection layer can restrict which vectors a model can produce. A real quantizer can also change its noise when we change the size of the signal. The [code and proofs](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) include the approximate solution when a clean score table cannot fit.

### Can a task force a residual stream?

Give a machine three numbers, say $(3,5,2)$. A command asks it to double one number and leave the others alone. The machine has two paths. A **shared path** does the same calculation for every command. The other gets to send **one real number** through a continuous encoder that can inspect all three inputs. A decoder turns that number into a correction, which the machine adds to the shared result.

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

<!-- PROOF_START: Why the third command removes every alternative -->
Subtract the answers for commands $i$ and $j$. The shared result cancels. The two codes together tell us both $x_i$ and $x_j$. They have exactly enough coordinates to carry those two blocks.

Fix the other blocks. The map from the two requested blocks to their pair of codes is a continuous injection in dimension $2r$. The invariance of domain theorem says that a continuous injection between open sets of the same Euclidean dimension has open image. Here each code pair therefore has a neighborhood of attainable code pairs. Vary the remaining blocks a little. The resulting code pair is still in the original slice's image. Since the two requested blocks are determined by that code pair, its preimage on the original slice must be the original point. Thus the code pair is unchanged. Connectedness extends this conclusion to every setting of the other blocks.

Now pair $i$ first with $j$ and then with a third index $k$. The code $E_i$ depends only on $(x_i,x_j)$ and only on $(x_i,x_k)$. It must depend on $x_i$ alone. The difference $H(x)-x$ can therefore be calculated from any one block alone. The blocks vary independently, so the difference is constant. The anchor makes it zero. The correction recovers the requested block, proving the last assertion.
<!-- PROOF_END -->

The three commands identify the function computed by the common path in every exact implementation with these resources. An identity function could still be implemented by several operations. Without the anchor, a constant can move between the branches. On a finite input list a lookup table can defeat the dimension argument.

If the small reader is a weighted average of the original blocks, with nonnegative weights summing to one and the same allowed range in every block, try an input where all blocks equal $z$. The reader has to return $z$. Since it depends only on the requested block, it must return that block on every input. When that block lies outside the convex hull of all the others, the entire weight has to land on it. We can identify the retrieved value more often than we can identify the weights.

[The general three-task test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) uses ranks of observable differences to decide whether an arbitrary common function is unique for three feasible linear tasks. It also gives a stability estimate for imperfect doubling.

#### What changes if each block is one bit?

Run all eight binary inputs through the same three commands. Give each branch two possible messages. Subtract the answers to commands 1 and 2. The common calculation cancels, leaving $(x_1,-x_2,0)$. The two messages must identify all four possibilities for $(x_1,x_2)$. There are only four message pairs, so changing $x_3$ cannot change either message.

Repeat with commands 1 and 3. The first message is now independent of $x_2$ as well. It can only rename $x_1$. The same holds for the other two messages. The shared calculation must copy the input, up to a constant offset that disappears if we require $H(0)=0$.

<!-- PROOF_START: Finite alphabets and a bound when some answers are wrong -->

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

<!-- PROOF_END -->

#### What one extra symbol buys

With only commands 1 and 2, take $H(x)=x+P_1x+P_2x$. A branch reads the other block and subtracts it. On the binary cube, command 3 would then require eight different correction values.

With three commands on binary inputs and just **one extra symbol per branch**, take $H(x)=x$ except at $(1,1,1)$ where $H(1,1,1)=(0,0,0)$. Each branch sends its addressed bit on ordinary inputs and symbol 2 on the exception. At symbol 2 the decoder returns $(1,1,1)$ plus a unit vector in the requested coordinate. This gives the correct answer even on the exception. The shared calculation now differs from the identity despite the anchor $H(0)=0$. A branch with two bits of physical storage can implement this example. The [binary check](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/recordings/cube.py) uses the same construction with its exception at the origin. There $H(0)=(1,1,1)$, and the third symbol subtracts that vector.

A vector of 128 floating-point numbers has far more than two possible values. Applying the conclusion to a neural cache would require a separate bound on distinguishable messages. The same program enumerates the necessary two-message condition on all 255 nonempty subsets. Passing that condition alone does not construct decoders.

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

<!-- PROOF_START: Compare two windows sharing all their middle steps -->
Call the difference between the actual step and its intended update its error. We can arrange for any two chosen transitions to be the first and last steps of a word of length $L+1$. Fix the first transition. Set all middle increments to zero except the last middle increment. The first $L$ steps give a continuous map of that free increment within a bounded distance of a translation. To see why this reaches every state, write the map as $z\mapsto z+c+e(z)$, with $\|e(z)\|\le\varepsilon$. For any target $y$, the continuous map $z\mapsto y-c-e(z)$ carries the closed ball of radius $\varepsilon$ about $y-c$ into itself. Brouwer's fixed point theorem gives a point with $z+c+e(z)=y$. Aim it at the start of the chosen last transition.

Subtract the error sums on the two overlapping windows of length $L$. The middle errors cancel. Any two step errors are therefore within $2\varepsilon$ of each other. Comparing one step with the average along a word starting there gives the bound $(2-1/L)\varepsilon$. This settles $L=2$ and shows that varying one increment can reach any next state by the same fixed point argument.

For $L\ge3$ let $h$ be the error on a chosen step from $x$ to $y$, $c$ on a return to $x$ and $t$ on a loop at $x$. The three sums $A=h+(L-1)t$, $B=2h+c+(L-3)t$ and $C=c+(L-1)t$ each come from a legal word of length $L$. Use $Lh=A+(L-1)(B-C)/2$ and the triangle inequality. The [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) constructs examples attaining the bounds.
<!-- PROOF_END -->

At zero error the update must add the requested increment. The task can specify that increment by giving the address of a packet and asking the machine to add or subtract its contents. The theorem uses every starting state and arbitrary real increments. Neither a single prompt nor successful training at one sequence length establishes those hypotheses.

#### What crosses overlapping paths?

Suppose a reader gets two averages of packets $u$ and $v$. The first is $3u/4+v/4$. The second is $u/4+3v/4$. Multiply the first reading by $1.5$ and subtract half the second. The unwanted packet cancels.

Now add disturbances of size at most $0.05$ to the two reads. If each can change separately, the worst error in that calculation is $0.10$. If both inherit the very same disturbance, the two coefficients combine to one and the error is $0.05$.

The rule for a linear graph is to **give each original packet or disturbance one column**. At a merge add the incoming coefficient rows with their local weights. A copied value keeps its column on every path. Only after the paths have met do we measure its effect. A pair of indistinguishable inputs can then certify that a proposed reader is optimal.

For nonlinear merges we can instead ask which possible future answers the entire live state must determine. Advancing a step restricts the list to futures beginning with that step. This one rule explains why the timing of a question matters. To return $x+v_j$ or $x-v_j$ after the sign arrives, the state must support both answers. Their half-sum gives the old register $x$, and their half-difference gives $v_j$. For independently variable $d$-dimensional packets, continuous encoding needs $2d$ coordinates at that cut if the address is known. If any of $n$ addresses could still be requested, it needs $(n+1)d$. Count every bypass and cache that can still supply the answer.

The [composition note](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Channels.md) gives the full rule for finite controls, a test for a prescribed graph and a path bound that does not deteriorate with depth. The rule distinguishes a value traveling along several paths from several independently chosen values.

#### Can two heads do what one cannot?

[Change the number of packets, the allowed weight ratio and the noise](https://localsymmetry.github.io/hidden-information-book/labs/overlap.html#pool). Keep the old register intact. An **addressed read** must deliver a requested packet using only weighted averages of the original vectors. Each packet is free to range throughout the closed unit ball. Within each head the largest weight is at most $R$ times the smallest. Each reading can be disturbed separately by a vector of length at most $\eta$.

> **Theorem 15.16 · The price of reading an address.** Allow arbitrary continuous softmax weights within that ratio budget, even weights depending on packet contents. Let $n\ge2$, $R>1$, $A=R/(R+n-1)$ and $B=1/(1+(n-1)R)$. For one head the smallest worst-case error over all such readings and decoders is
>
> $$\min\left\{1,\frac{1-A+\eta}{A}\right\}.$$
>
> With two or more heads the minimum is
>
> $$\min\left\{1,\frac{\eta(2-A-B)}{A-B}\right\}.$$
>
> The decoder can know the address but receives no extra information about the packets.

<!-- PROOF_START: Why extra heads cannot beat this bound -->
With one head put weight $A$ on the target and divide the result by $A$. With two heads give the target weights $A$ and $B$, sharing the remaining weight equally among the distractors in each. If the readings are $Y_A,Y_B$, the estimate $((1-B)Y_A-(1-A)Y_B)/(A-B)$ cancels the distractors. These constructions give the stated bounds. Guessing zero costs at most one.

For a matching lower bound call the claimed error $t$. Put the requested packet at $tu$ for an arbitrary unit direction $u$. With one head sweep all distractors together from $-u$ to zero. The coefficient along $u$ starts at most $At-(1-A)\le\eta$ and ends nonnegative, so somewhere a disturbance can bring the reading to zero.

With two or more heads put every distractor at $-tu(A+B)/(2-A-B)$. These vectors fit in the ball since $A+B\le1$. Every possible head has target weight between $B$ and $A$. Thus every reading has length at most $t(A-B)/(2-A-B)\le\eta$. All can be erased. Opposite unit directions now give identical observations and opposite targets of length $t$.
<!-- PROOF_END -->

With no noise and a finite ratio greater than one, two heads can recover the exact packet even though neither head puts all its weight on the target. They can do it by subtraction. With noise the price of that subtraction matters. The [proofs and tests](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) cover different budgets per head and specify when optimal heads must take opposite extremes. Actual Transformers also learn value projections and share parameters across positions. Those additional constraints need their own tests.

#### Can we find the shared path without drawing it first?

Give the machine an old value $x$ and three numbers $a,b,c$. Let it fill four cells with any continuous functions of those four numbers. Ask for B. The machine can open two cells. It can choose the second after seeing the first. **Only then** do we tell it whether we want $x+b$ or $x-b$. The other cells are now out of reach.

If $x=10$ and $b=3$, the possible answers are 13 and 7. Their average is 10. Half their difference is 3. So before the sign arrives those two cells must already determine both values.

Draw a dot for each cell and an edge for each pair the machine reads. [Try a star, a chain and a triangle](https://localsymmetry.github.io/hidden-information-book/labs/cells.html). Where did we tell the machine which dot should be the old value?

<!-- FIG:read_graphs -->

> **Theorem 15.17 · Two reads force a star.** Let $x,v_1,\ldots,v_n$ be independently variable real vectors of dimension $d$, with $n\ge2$. A continuous encoder fills $n+1$ cells of $d$ coordinates each. Given $i$, a deterministic reader may inspect at most two cells before learning the sign. Its only data come from those reads. If it always returns $x\pm v_i$ exactly, the pairs are fixed across inputs. After renaming cells, request $i$ always reads cells $0$ and $i$. Cell $0$ depends only on $x$. Cell $i$ can depend only on $(x,v_i)$.

<!-- PROOF_START: How two reads leave only one possible graph -->
The two possible answers recover $(x,v_i)$. Together the requests recover the entire input. By invariance of domain, storage is a homeomorphism onto an open region of the cell space.

Fix an input and one request. Vary all the unread cells slightly, keeping the read values fixed. The reader takes exactly the same steps. Inverting storage gives inputs with the same $(x,v_i)$. At most $(n-1)d$ coordinates can vary independently there. So the reader must open two distinct cells. The dimensions now match. Invariance of domain again says these variations cover a neighborhood within the set of inputs fixing $(x,v_i)$.

Thus the entire read transcript is locally constant on that set. The set is connected, so the transcript is constant there. Why must the *pair of indices* also stay fixed when $(x,v_i)$ changes? For each unread cell we just found a change of the other inputs that moves it. By continuity the same change still moves it at nearby inputs. A read cell could never move that way. Hence all unread cells remain unread nearby. Connectedness gives one pair throughout.

Now a cell shared by two requests can depend only on their common input $x$. No edge can have two shared ends, since then it could never supply its own $v_i$. Choose one private end per edge. These consume $n$ distinct cells. Every other end must be the one remaining cell.
<!-- PROOF_END -->

The graph alone leaves room to mix the stored values. Both $(x,a+x,b+x,c+x)$ and $(2x,a,b,c)$ work. Can the task rule out the mixing? Add a request for $a\pm b$ and one for $b\pm c$, each with the same timing. Every value now appears with at least two different partners. A cell used with two partners can depend only on that one value. The [general proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) shows why the same renaming of cells works across every request. This is one way to design tasks that make individual features identifiable.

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

<!-- PROOF_START: Why a cycle fails and a chain must amplify -->
Any $s$ requests together must approximate $x$ and their $s$ values, by the average and half-difference trick. A cycle gives only $s$ cells. Borsuk–Ulam on the boundary of the product of $s+1$ unit balls gives opposite inputs with identical readings. At least one block has norm one, ruling out error below one. Conversely, choose a root in each tree, store $x$ there and add a tiny multiple of the next packet as you move along each edge. The difference recovers that packet. The parent's accumulated error can be made arbitrarily small on a finite tree.

At zero error a fixed read pair determines $(x,v_i)$. Fixing all other packets gives a continuous injection of the two open balls into a space of the same dimension. The open-image argument of Theorem 15.14 makes those two cells independent of the other packets, first in the interior and then by continuity on the boundary. A cell shared by two requests depends only on $x$. No request can have two shared ends and still recover $v_i$. This leaves disjoint stars. Conversely, store $x$ at each center and the corresponding packet at each leaf.

For the gain bound, change the middle packet between two opposite unit vectors with everything else zero. Each endpoint is used by another request. That other request has exactly enough space for its own two blocks. The [collision argument](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) bounds each endpoint's movement by $2K\varepsilon$. The answer to the middle request must move by at least $2-2\varepsilon$ and can move by at most $2LK\varepsilon$. Rearranging gives the bound.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why one extra step reaches the whole state space -->
Let $f(x)$ be the hidden state after the fixed prefix and $w$ its intended total increment. At zero error $(D-w)f$ is the identity. Hence the image of $f$ is open by invariance of domain and closed as the fixed set of $f\circ(D-w)$. It is the whole state space. The [bounded-error proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Cells.md) shows that $f$ is still onto for any finite uniform error on the full space.

Choose $x$ with $f(x)=s$. The two final predictions are within $\varepsilon$ of $x+w$ and $x+w+v(a)$. Subtraction gives the bound. At zero error the first equation also supplies the inverse of $D$. To see sharpness, add a fixed bias of $2\varepsilon$ in one unit direction at each step and subtract $(2m+1)\varepsilon$ in that direction at the end, where $m$ is the prefix length.
<!-- PROOF_END -->

Put the two experiments together. A command supplies fresh values, selects an address and eventually reveals a sign. At zero error, Theorem 15.19 identifies an additive update in the reader's coordinates. If the machine prepares the step in the cells of Theorem 15.17 before seeing the address and has no other data path, the late sign also identifies which cells it must read. The only addition we specified was in the answers. The internal arithmetic, the encoding of each value and the physical implementation of the reads were left open.

These guarantees concern the stated continuous models. A cache accessible outside the counted cells, a reader that can inspect every key for free, or an experiment limited to a finite set of prompts changes the argument.

#### Which changes can the reader detect?

Think again of the two networks at the start of this chapter. Observing the output for every input told us their product, but it could not tell us the middle scale. In the two-box problem we gained information by transferring one fact and keeping the other fixed. In the cell problem we gained information by withholding the sign. Each experiment placed an extra demand on the same stored state.

For a proposed coordinate change in a trained network, first compare logits *before* rounding on the same inputs. Record the largest absolute logit difference, the mean KL divergence and how often the winning token changes. A discrepancy here calls for checking normalization, position rotations and shared weights, especially whether the output matrix still shares the input embeddings. Passing these tests on a sample cannot establish an algebraic identity on all inputs.

Now round the two models. In the first example, undoing the scale of $1{,}000$ could never restore a weight rounded to zero. [Chapter 16](https://localsymmetry.github.io/hidden-information-book/ch16.html) asks when a rounding rule respects the same changes of coordinates as the network.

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

## Chapter 16 · Quantization Is a Discrete Decision Problem
### *Rounding a weight, compensating for the error and deciding where to spend a bit*

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]` · `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

[Sources and contributions](#sources-and-contributions-for-chapter-16)

#### What moves when a weight doubles?

A file format offers three values, $-1,0,1$. Round $0.4$ to the nearest one. Now multiply $0.4$ by two, round, then divide the result by two. The first calculation gives zero. The second gives $1/2$. Doubling the weight moved it past the boundary at $0.5$.

What would happen if we doubled the permitted values too?

<!-- FIG:quantizer_grid -->

Try $w=0.25$ and then $w=0.26$. The figure sends ties to zero, so the first two rows agree at $0.25$. On the next step doubling only the weight crosses the boundary. For every $1/4<w\le1/2$, the original grid returns zero and the rescaled calculation returns $1/2$.

A **codebook** $\mathcal C$ lists the vectors a quantizer may store. For a finite nonempty codebook in $\mathbb R^n$ and positive definite matrix $M$, let
$$P_{\mathcal C,M}(w)=\arg\min_{c\in\mathcal C}(w-c)^\top M(w-c).$$
This is the set of all nearest codewords. For an invertible change of coordinates $G$, use $M'=G^{-\top}MG^{-1}$ so that corresponding displacements have equal cost.

> **Theorem 16.1 · When rounding respects a coordinate change (`Q.DISC-A`).** The equality
> $$P_{\mathcal C',M'}(Gw)=G P_{\mathcal C,M}(w)$$
> holds for every $w$ if and only if $\mathcal C'=G\mathcal C$.

**Proof.** If every codeword moves with the input, the two lists of costs agree entry by entry because
$$(Gw-Gc)^\top M'(Gw-Gc)=(w-c)^\top M(w-c).$$
Conversely, take $w=c$ for any $c\in\mathcal C$. Its only nearest codeword is itself. The equality then forces $Gc\in\mathcal C'$. For any $c'\in\mathcal C'$ take $w=G^{-1}c'$ and reason in reverse. This gives both inclusions. $\square$

Even with equal sets, a program that returns one value must make corresponding choices at ties. On our three-level grid the reflection $G=-1$ maps the codebook onto itself. Would choosing the larger codeword at each tie respect reflection?

<!-- PROOF_START: Test the two midpoints -->
The larger nearest codeword at $0.5$ is 1. At $-0.5$ it is 0. Reflecting the first answer gives $-1$, so this tie rule breaks the symmetry. Choosing the codeword closest to zero resolves both ties consistently on this grid.
<!-- PROOF_END -->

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

<!-- PROOF_START: Work out the second rounding decision -->
First set $q_1=0$. The new second weight is $0.4+0.99(0.4)=0.796$, so $q_2=1$. The second rounding residual is $-0.204$. The total error is
$$0.0199(0.4)^2+(-0.204)^2=0.0448.$$
Direct rounding leaves $0.4(x_1+x_2)$, with mean square $0.16(2+2\cdot0.99)=0.6368$. For a separate check, the compensated pair leaves $0.4x_1-0.6x_2$, with mean square $0.16+0.36-2(0.4)(0.6)(0.99)=0.0448$.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why the row and column pivots multiply -->
Set $E_{ij}=\delta_{ij}/(V_{ii}U_{jj})$. Each earlier column $j$ contributed $\delta_{ij}U_{jk}/U_{jj}$ to the difference between $b_k$ and the value at rounding. Including the final error at $k$ gives $b-Q_{i,:}=V_{ii}E_{i,:}U$. Each earlier row $a$ contributed $V_{ai}E_{a,:}U$ to the difference between the original row and $b$. Summing gives $W-Q=V^\top E U$. Now $UHU^\top=I$ and $V\Gamma V^\top=I$, so
$$L(Q)=\operatorname{tr}\big((V\Gamma V^\top)E(UHU^\top)E^\top\big)=\|E\|_F^2.$$
The two sets of pivots follow by substituting for $E_{ij}$.
<!-- PROOF_END -->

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

<!-- PROOF_START: The minimum in any dimension (Q.8) -->
For positive definite $P,Q$ under unrestricted invertible changes of coordinates, define
$$J_{\rm comp}=\frac{\operatorname{tr}(\widetilde Q)}{d}\sum_j S_j(\widetilde P).$$
Apply the arithmetic–geometric mean inequality to the eigenvalues of $\widetilde Q$ and the pivots of $\widetilde P$. Their respective products are the two determinants, so
$$J_{\rm comp}\ge d\det(\widetilde P\widetilde Q)^{1/d}=d\det(PQ)^{1/d}.$$
Take $M=RQ^{1/2}$. This makes $\widetilde Q=I$ for every orthogonal $R$. The geometric mean decomposition of Jiang, Hager and Li provides a rotation $R$ giving equal triangular diagonal magnitudes in the required elimination order, hence equal Schur pivots. Both inequalities are then equalities.

Chapter 15's minimum for $J_{\rm row}$ divided by this minimum equals $(\operatorname{AM}(\sigma)/\operatorname{GM}(\sigma))^2$, where the two means use the Hankel singular values. A rotation chosen to equalize pivots after balancing can leave $\widetilde Q$ nonscalar. In that case it misses the second equality condition.
<!-- PROOF_END -->

In this example the lowest cost for the marginal noise models was 8. The compensated model reaches 6 because the second weight is allowed to respond to the first error. The two numbers refer to different procedures.

There is a further cost when a continuous repair must be rounded again. In the `PA-AM` test, projecting a ridge correction on the SwiGLU `down_proj` back onto the discrete two-bit GGML codebook raised validation KL from 0.35524 to 0.39048. A local quadratic loss by itself has no way to say how much the final token probabilities will change. In the next chapter an encoder improves reconstruction on every one of 252 tensors. What happens to the model’s predictions?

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

<!-- PROOF_START: Compare the two denominators -->
In units where an ordinary vector has squared length one, a starting vector contributes about $0.1^2=0.01$. The share is
$$\frac{13(0.1)^2}{32{,}755+13(0.1)^2}\approx3.97\times10^{-6}\approx0.0004\%.$$
Counting the positions alone overstates their share of the trace by a factor of about 100. The trace share describes the calibration metric. It says nothing directly about attention probabilities.
<!-- PROOF_END -->

A position that repeatedly attracts a large fraction of attention is called an **attention sink**. A single poorly reconstructed key there can affect many later predictions. To see when this happens, hold the query and the values fixed. For a head with scores $q_u^\top k_t/\sqrt d$, probabilities $\alpha_{ut}$ and output $o_u=\sum_{t\le u}\alpha_{ut}v_t$, the derivative for $t\le u$ is
$$\frac{\partial o_u}{\partial k_t}=\frac{\alpha_{ut}}{\sqrt d}(v_t-o_u)q_u^\top.$$
Indeed, increasing one score increases its own weight and takes weight from every other position. The net change points from the current average toward $v_t$. Even a high-weight key has zero first-order effect if $v_t=o_u$, or if its perturbation is perpendicular to the query.

Chapter 10 gives the RMSNorm derivative $DN(k)=I/r(k)-kk^\top/(d\,r(k)^3)$ before learned gains. A tangential change scales by $1/r(k)$. Here the key entering normalization is the *projected* vector, whereas the trace above measures the projection's *input*. A small input norm alone does not determine this amplification.

<!-- PROOF_START: From a local weight change to token KL (Q.2-PULLBACK) -->
Let $e=\operatorname{vec}(E)$ and let $z_u$ denote the logits at position $u$. Write $p_u=\operatorname{softmax}(z_u(W))$ for the teacher probabilities. At the teacher logits the gradient of the forward KL vanishes and the Hessian is $F_u=\operatorname{diag}(p_u)-p_up_u^\top$. This follows by differentiating the log of the sum of exponentials. With locally bounded third derivatives and fixed nonnegative weights $w_u$, Taylor expansion gives
$$\sum_u w_u D_{\rm KL}\big(p_u\Vert\operatorname{softmax}(z_u(W+E))\big)=\tfrac12\sum_u w_u(J_u e)^\top F_u (J_u e)+O(\|e\|^3).$$
For a shared linear layer the logit Jacobian satisfies $J_u e=\sum_t B_{ut}Ex_t$, where $B_{ut}$ carries a local output change at $t$ to the logits at $u$ through the rest of the network. The quadratic metric on $e$ is therefore $\sum_u w_u J_u^\top F_u J_u$. Substitution produces cross terms between uses of the same weight. The reconstruction test adds separate squares and ignores those terms. The expansion is local, so at low precision the higher-order remainder also deserves attention.
<!-- PROOF_END -->

#### How can we give sequence starts a larger share?

Split the original calibration tokens into three groups. The body begins at position 4, the start is position 0, and the early prefix consists of positions 1 through 3. In group $g$, compute $H_g=N_g^{-1}\sum_{t\in g}x_t x_t^\top$. Assume each group has positive trace. Scale all three matrices to the body trace $\tau=\operatorname{tr}H_{\rm body}$, then choose positive weights $\omega_g$ summing to one.
$$H_\omega=\sum_g\omega_g\,\frac{\tau}{\operatorname{tr}H_g}H_g.$$
The mixture has trace $\tau$. Each group receives exactly its assigned share. In particular,
$$\operatorname{tr}(E H_\omega E^\top)=\sum_g\omega_g h_g(e),\qquad h_g(e)=\tau\frac{\sum_{t\in g}\|Ex_t\|^2}{\sum_{t\in g}\|x_t\|^2}.$$
This is trace normalization (`Q.2-SINK-A`). How should we choose the shares?

Suppose we can bound the effect of each group on the output we care about. Write $A_g e$ for its contribution to the linearized response. The constant $L_g$ measures how large that response can be relative to the group's reconstruction error.

> **Theorem 17.1 · A bound for a weighted calibration loss (`Q.2-SINK-B`).** Suppose $Ae=\sum_g A_g e$ and $\|A_g e\|\le L_g\sqrt{h_g(e)}$. Then
> $$\|Ae\|^2\le\left(\sum_g\frac{L_g^2}{\omega_g}\right)\left(\sum_g\omega_g h_g(e)\right).$$
> If every $L_g>0$, the first factor has unique minimum $(\sum_gL_g)^2$ at $\omega_g=L_g/\sum_j L_j$.

**Proof.** Bound $\|Ae\|$ by the sum of the group norms. Apply Cauchy–Schwarz to the vectors with entries $L_g/\sqrt{\omega_g}$ and $\sqrt{\omega_g h_g(e)}$. For the minimum, apply it again with second vector $\sqrt{\omega_g}$. Equality now requires $L_g/\omega_g$ to be constant. $\square$

Minimizing the first factor need not minimize the whole bound. In the experiment we chose the weights $(0.65,0.25,0.10)$ for body, start and early prefix without measuring optimal $L_g$. The `Gnomon v2.1` encoder also shrank off-diagonal terms by 20%, using
$$H_{\rm reg}=0.80H_\omega+0.20\operatorname{diag}(H_\omega),$$
where $\operatorname{diag}$ keeps just the diagonal in a matrix of the same size.

With this change restricted to `attn_k`, validation KL on `V` was 0.46670, down 15.90% from 0.55493. WikiText-103 perplexity fell 6.46%. Applied across all 36 layers, the block and rank-32 Nyström approximation with Woodbury updates gave KL 0.35524. The full matrix gave 0.32951. Thus the smaller method recovered $(0.55493-0.35524)/(0.55493-0.32951)\approx88.59\%$ of the full matrix's improvement. The reported ratio of full to approximate metric memory ranged from 8.9 to 33.8.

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

#### When can a lower KL hide a wrong answer?

<!-- FIG:fig06_attention_sink -->

For `IQ3_XXS` against stock `L`, mean KL fell 25.10% and perplexity fell 3.71%. Yet 30 answers became correct and 48 became incorrect. The accuracy change was $(30-48)/500=-0.036$, a loss of 3.6 percentage points. This failed the study's preregistered decision criterion. The separate two-sided sign test on the 78 discordant pairs gives $p=0.0535$. A study can reject a candidate for missing a performance target even when the test does not reach the 5% significance level.

The tie distribution below appears in [Jain et al., Appendix D](https://proceedings.mlr.press/v151/anand-jain22a/anand-jain22a.pdf#page=25). We use it to check when a lower average KL can still hide a changed answer.

> **Theorem 17.2 · The first tie (`Q.KL-FLIP`).** Let $p$ be a positive distribution with unique leader $p_1$ and runner-up $p_2$. The smallest forward KL that allows any competitor to tie or beat the leader is
>
> $$
> \min_{q:\,\exists j>1,\,q_j\ge q_1}D_{\mathrm{KL}}(p\Vert q)
> =p_1\log\frac{2p_1}{p_1+p_2}+p_2\log\frac{2p_2}{p_1+p_2}.
> $$

**Proof.** Apply the arithmetic case of [Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/ch14.html#how-much-loss-buys-a-change-of-rank) with one group containing every answer and one required rival. Here $p$ denotes the original distribution. Only the two largest masses are averaged. $\square$

The **decision margin** is the winning score minus its nearest rival. For $p=(0.52,0.45,0.03)$ the distribution $(0.485,0.485,0.03)$ reaches the tie at just 0.00253 nats. If the logits change by $\delta$, any pairwise margin changes by at most $\max_j\delta_j-\min_j\delta_j\le2\|\delta\|_\infty$ (`Q.MARGIN`). These are tests for one distribution or one decision. The mean token KL in the table was measured on a separate set of texts.

#### Where should we spend the available bytes?

The `Gnomon-RD` allocator used a mixed-integer linear program to distribute bits across tensors. At exactly the `L_IQ2_XS` byte count, its held-out `T` KL rose by a reported 9.16%, from 0.45781 for the uniform `Gnomon v2.1` encoder to 0.49972. The 27B three-tier reallocations also increased KL by 12.9% to 16.9%. The extra true loss incurred by following an approximate objective is called **surrogate regret**. We can bound it when we know how far the approximation can err on every feasible allocation.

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

With the first codeword all 2,501 positions have the same normalized first coordinate. The first position gets exactly $1/2501$ of the last token’s attention. With the second codeword, its share is within 0.005 of the reference. Here the group matrices are diagonal, so the shrinkage step does nothing. The change comes entirely from reweighting.

In the original study, the revised encoder used the same calibration tokens and existing `llama.cpp` kernels. The reported `TG128` throughput ratios were close to one for the measured stock comparisons. Reusing this test set to choose another weighting would turn it into development data. A new comparison needs fresh texts and questions.

One key can affect many token predictions. A weight in a looped network can affect the same prediction at several depths. Chapter 18 follows those contributions to see when they add and when they cancel.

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

<!-- PROOF_START: Solve for the values read on odd and even passes -->
We need $3a+b=0$ and $a+3b=4$. The first equation gives $b=-3a$, so $a=-1/2$ and $b=3/2$. Their midpoint is still $1/2$.

| Target | Odd share | Even share | Tied result | Paired result |
|---|---:|---:|---:|---:|
| $0$ | $3/4$ | $1/4$ | $1/2$ | $-3/8+3/8=0$ |
| $1$ | $1/4$ | $3/4$ | $1/2$ | $-1/8+9/8=1$ |

If both targets split their weight equally between passes, both would see the same midpoint. It is the difference in their use of the two passes that makes this possible.
<!-- PROOF_END -->

For a general linearized model with fixed indices, let $Z_q$ carry the common table to the output, and $D_q$ carry the alternating offsets. Thus $Z_q$ adds the odd and even contributions, and $D_q$ subtracts them. To fit a desired output $y$ we minimize
$$L_q(\mu,v)=\|Z_q\mu+D_qv-y\|^2.$$
Write $P_Z$ for orthogonal projection onto the column space of $Z_q$. Set $r=(I-P_Z)y$ and $D_\perp=(I-P_Z)D_q$.

Which part of $D_q$ can improve the fit? [Frisch and Waugh](https://doi.org/10.2307/1907330) and [Lovell](https://doi.org/10.1080/01621459.1963.10480682) give the regression rule. First remove what the tied table can already fit, both from the target and from the proposed corrections.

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

> **Theorem 18.2 · A stopping rule for this drift model (`U.L4-B`).** Define risk as the expected squared error of the least-squares estimate of $x_0$ from $T$ observations plus $\mathbb E[d_T^2]$. Then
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

At zero drift, 20 is the last grid point. Risk keeps decreasing beyond it. With $\sigma=0.01$ the eighth pass improves the estimate, yet the increase in drift costs more than the gain. The theorem prices that compulsory cost in this model. A transformer with a learned stopping rule needs a separate measurement.

### When can two passes share a smaller reader?

Imagine a block that reads a single stored number on each pass. On the first pass it wants the horizontal coordinate of a point. On the second it wants the vertical coordinate. Keeping only the horizontal coordinate makes the first answer exact and loses the second completely. Storing the projection onto a diagonal splits the loss evenly.

With two unit score rows at a smaller angle $\theta$, a line halfway between them loses $\sin^2(\theta/2)$ of each row's squared length. At least one target line has to be at least $\theta/2$ from any candidate line, so no other line can improve the worse loss. At $30^\circ$ this costs about 6.7%. In [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-sharing-save-energy-without-saving-a-coordinate), even that small angle required two coordinates for *exact* storage. How does the approximation calculation change for readers with several rows?

Let $T_1,T_2$ be two nonzero linear maps on a common Euclidean domain. We choose a shared $k$-dimensional input subspace with orthogonal projector $P$. Once that space is fixed, least squares gives $T_iP$ for each map. Attach equal importance to each reader by defining

$$
A_i=\frac{T_i^\top T_i}{\|T_i\|_F^2},\qquad
e_i(P)=\frac{\|T_i(I-P)\|_F^2}{\|T_i\|_F^2}=1-\operatorname{tr}(PA_i).
$$

#### A width test for two readers

[Tantipongpipat and colleagues](https://papers.nips.cc/paper_files/paper/2019/file/2201611d7a08ffda97e3e8c6b667a1bc-Paper.pdf#page=2) ask how much variance a projection can retain for the group it serves least well. Give their two groups the data matrices $T_1/\|T_1\|_F$ and $T_2/\|T_2\|_F$. Their captured fractions are exactly $1-e_i(P)$.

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

<!-- PROOF_START: Check the two angular tolerances -->
Each reader alone can reach error $4/25$. With unrestricted energy the shared bisector reaches $1/5$. Yet with both constraints the required cosine is $37/40$, larger than the best common cosine $2/\sqrt5$. The minimum shared energy is $9/20$. To see it, substitute the bisector cosine into the one-variable fit. The smaller permissible length is $3/(2\sqrt5)$. Storing $(3/5,3/10)$ and using two unit weights hits both limits exactly. For the first reader the error vector is $(2/5,-3/10)$ and for the second it is $(0,1/2)$. Both have squared length $1/4$.
<!-- PROOF_END -->

**Return to the digit scores.** On the same ten frozen-trunk fits, we asked a follow-up question about the two training score rows, each normalized to root mean square one. Could a single channel with mean squared energy 1 and unit reader gains keep both relative squared errors below 10%? The optimal worst error ranged from 18.16% to 23.91% across fits, with median 20.48%. At energy $1/4$ the median rose to 35.83%. These are training-table approximation errors. A wrong score can still give the right digit choice. [Run the angle test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/one_channel.py) to inspect the boundary.

### Does the model use the extra pass?

Suppose a later pass can read a message written by an earlier one. If we erase the message, which answers get worse? We tried this with a task in which each instruction swaps two registers. The final answer depends on their order.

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

#### What must stay available until the sign arrives?

In [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-we-find-the-shared-path-without-drawing-it-first) a sign revealed at the last moment told us which cells a machine had to read. Glimmer has many more paths than that machine. We can still use the late sign to test what reaches the answer. If we change what it can read, will it use the change in **two different calculations**?

Work out the inner sum and stop.

$$
(125+421)\ \square\ 189
$$

In a moment we will fill the square with a minus or a plus. The sum is 546, so the two answers should be 357 and 735. Now borrow part of the attention cache from a second calculation beginning with $484+229$. If the borrowed information replaces 546 by 713 and leaves 189 alone, what should the two answers be?

We used Muse Glimmer 1.5 30B with its weights frozen. In one group at one block, we could replace the **keys** that help decide which positions get attention, the **values** those positions contribute, or both. The other layers still had the original expression. After processing the last operand, 189, we copied the same cache for the two possible signs.

<!-- EXPLORE:signs -->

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

<!-- PROOF_START: Why can borrowing the keys undo the change? -->

For a single attention read at a fixed query, write $A_0,A_1$ for the two rows of attention weights and $V_0,V_1$ for the two arrays of values. The part of a joint edit missed by adding the two separate effects is

$$
A_1V_1-A_1V_0-A_0V_1+A_0V_0=(A_1-A_0)(V_1-V_0).
$$

That product can have either sign along the direction the next layer needs. On the fresh sample the mean first-token logit margin for the substituted answer over the original was $-78.18$ unedited, $-73.06$ with keys, $49.01$ with values and $-6.64$ with both. The mixed difference of these downstream margins is about $-60.77$. This includes later nonlinear computation. It is a different measurement from the identity for a single read.

<!-- PROOF_END -->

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

[Check the recorded pairs](https://localsymmetry.github.io/hidden-information-book/records.html#glimmer-before-the-sign). The first pair gives a test for any proposed summary of this cache. A summary that answers $546-189$ correctly can still fail on $546+189$. For example, storing only the difference 357 leaves the same record for $500-143$. Yet the sums are 735 and 643. At the moment the cache is compressed, which questions are still possible?

### What should we measure on each pass?

Glimmer borrowed a value from a second calculation. Suppose the same model has to supply its own second reading. A change early in the calculation can now change the input to the very rule that made it. How would we tell whether that helped?

Try a question you can check by inspection.

> Which number is larger? A: 16 B: 25

Ouro-1.4B read the question four times. Each time it used the same 24 transformer blocks. We added a rank-one adapter at the last down projection. A knob controls the strength of the change on each pass. All four start at half strength. Turn the first knob up a little. Does the final answer move toward A or B?

Find the outlined cell in Figure 18.3. It is the colon just before the answer, on the first pass. Its negative contribution moves the score toward B, the correct answer. Now compare it with the sum for that pass.

<!-- FIG:signed_writes -->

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

> **Theorem 18.5 · One key across passes.** Use $G$ equally weighted groups. Within group $g$, the correct signs are $y_{gi}=\tau_g\chi_i$. Each view has a known sign $\chi_i\in\{-1,1\}$. The unknown sign $\tau_g\in\{-1,1\}$ stays fixed across runs. Each group may choose its orientation independently. Let $d_{jg}$ be the change from run $j-1$ to run $j$ in the group's mean aligned final margin $\operatorname{mean}_i(\chi_i m_{gi})$. Let $C$ be the change from the first run to the last in the equally weighted average of the group means of $\phi(m)$ for pair loss or of $\phi(m)-\log M$ for full loss. The largest possible change in mean loss is
>
> $$
> W=C+\frac{1}{2G}\sum_{g=1}^G\left|\sum_j d_{jg}\right|.
> $$

<!-- PROOF_START: Why the absolute value comes last -->
For each view, $q=1/(1+e^{-m})$. Taking the negative logarithm of $q$ or $1-q$ gives the pair loss above. Multiplying the chosen conditional probability by $M$ gives the full loss.

At a fixed key the change in either mean loss is

$$
C-\frac{1}{2G}\sum_g\tau_g\sum_j d_{jg}.
$$

The intermediate margins cancel. The first and last runs suffice for this comparison. The runs between them tell us where the changes occurred. For each group choose the sign opposite to its total, with either choice at zero. This attains the displayed maximum. If two groups must share a sign, add their signed contributions before taking the absolute value. With other restrictions on the keys, maximize over the allowed signs in the preceding line. The displayed sum of absolute values is then an upper bound.
<!-- PROOF_END -->

On 32 fitting pairs we first added three separate worst cases. The upper bound for the change in mean full loss was about **+74.4 millionths of a nat** per view. Keeping the same key gave **−609.9 millionths**. A negative worst case means the mean loss fell for every compatible key. It says nothing about whether every choice was correct.

<!-- PROOF_START: Try it with one bit of memory -->
Suppose you remember only that the first increment for 16 and 25 was at least $1/400$. When the next is at most $-1/400$, how much can you subtract from the separate bound?

For opposite signs, $|a|+|b|-|a+b|=2\min(|a|,|b|)$. Even if we charge the last change separately, we can subtract at least $1/(400G)$. For $G=32$ that is 78.125 millionths. The one bit settles the sign of the bound in this example. It saves memory in the proof. We still had to obtain the measurements.
<!-- PROOF_END -->

#### If we put the probabilities back, what survives?

Now try a different intervention. On the question with B 89 and A 91, reduce the probability of both letters after pass one, keeping their odds fixed. At each of the next two exits, adjust the last hidden vector until the two probabilities agree with the clean values to five decimal places. Leave pass four alone.

[Run the two resets](https://localsymmetry.github.io/hidden-information-book/labs/loop-returns.html#memory). The clean final margin is $-0.002681$. The changed margin is $+0.000256$. Both are near ties. Across 256 prompts and four interventions per prompt there were only two flips. One suffices to rule out a predictor given just the prompt and the two restored pairs at that precision.

To look for what crossed the gap, record two readings $y=(m,D)$, where $D$ is the log sum of the other tokens' exponentiated logits relative to the midpoint of the two answer logits. Together $m,D$ determine both probabilities. At each normalized exit make two independent small changes at the last position. Put the changes down the columns and the later readings down the rows of a table.

[Read the response table](https://localsymmetry.github.io/hidden-information-book/labs/loop-returns.html#returnTable). On this question the derivative of the final margin with respect to $D$ at exit one was $0.02609$. With both resets it was still $0.01234$. The hidden state can carry information that the two readings miss.

<!-- PROOF_START: How to read through two resets -->
Let $S_{ts}$ be the two by two block of derivatives of reading $t$ with respect to the two pulses at $s$, with later pulses held fixed. Assume each local block $S_{ss}$ is invertible. Put $T_{ts}=S_{ts}S_{ss}^{-1}$. This expresses the pulse in units of the local readings.

For the sequence $v$ of local changes, $\delta y=Tv$. The matrix $T$ is lower triangular in blocks with identity blocks on the diagonal. Write $B=I-T^{-1}$. Then

$$
\delta y_t=v_t+\sum_{s<t} B_{ts}\,\delta y_s.
$$

Hold $\delta y_2$ and $\delta y_3$ at zero by adjusting the pulses at those exits, and set $v_4=0$. What remains at exit four is $B_{41}\delta y_1$. On the 256 recorded linear response tables, predicting every future reading under arbitrary pulses required 2, 4, 4 and 2 stored scalars after the respective exits, including the current readings. The [illustrated note](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/paper/Composition.pdf) gives the rank calculation. A prediction of just one final score can need less.
<!-- PROOF_END -->

### Can the last pass do the job alone?

Give the last pass a fair chance. Fix the state that reaches the final write. We can run the output calculation once with that write off and once with it fully on. Could a mixture of the two predictions do better than a write at half strength?

Ask for the smaller number, B 41 or A 48. At half strength the model gives A a 50.99% share among the two letters. It prefers the wrong one. Keep that share fixed and try to put more probability on **both** letters.

<!-- FIG:probability_chord -->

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

> **Theorem 18.6 · When the endpoint mixture wins.** Fix the incoming state. Suppose the logits are twice continuously differentiable in the strength of the last write on $[0,1]$ and the derivative of $m=z_A-z_B$ never vanishes. Set $r_j=z_j-(z_A+z_B)/2$. Regard each $r_j$ as a function of $m$. If
>
> $$
> \sum_j P_j\left(r_{j,mm}+r_{j,m}^2-\frac14\right)<0
> $$
>
> at every strength, then for each interior strength we can mix the two endpoints to keep the A/B odds and strictly increase both answer probabilities.

<!-- PROOF_START: How the curvature depends on the other tokens -->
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
<!-- PROOF_END -->

The test is sufficient. A single chord can lie below a curve that bends both ways. Also, each input can require its own mixing weight.

For the 8,448 recorded inputs to this last write, we bounded $|r_{j,mm}|+r_{j,m}^2$ by less than $0.207901$ for every one of the 49,150 outside tokens. That is below $1/4$ on the whole final interval. The calculation starts from coefficients derived from rounded states. Varying the earlier writes continuously would change those states. A bound over that larger set remains open.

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

[Inspect the 64 decisions](https://localsymmetry.github.io/hidden-information-book/labs/loop-returns.html#switchTest). The switch used the loop on **none of 16** pairs with different wording and **3 of 16** three-digit pairs. It also had to evaluate both paths. If the eight versions are available, the clean average is the method to beat. If we have only one question, we still need to find out whether the model can produce the useful second reading itself.

#### When can a different choice win?

Imagine that after aligning two views, A has probability 0.80 in the first and 0.45 in the second. You want to use one prediction on both. If A is correct, matching the old mean log loss requires giving A at least $\sqrt{0.80\cdot0.45}=0.60$. If B is correct, it needs at least $\sqrt{0.20\cdot0.55}\approx0.332$. You can split the remaining 0.068 as you please. Even if B gets all of it, A still wins.

Divide the geometric means by their sum and you get the familiar **logarithmic pool**. [Chun and Shachter, Example 2](https://arxiv.org/pdf/1202.3710v1#page=5), show that this choice saves the same amount on every answer. [Neyman and Roughgarden, Theorem 4.1](https://arxiv.org/pdf/2102.07081v2#page=15), show that it maximizes the smallest saving. What if we only require the saving to be nonnegative and want to know who can win?

> **Theorem 18.7 · Room to change the winner.** Let $p_i(k)>0$ be the aligned conditional probabilities of $K\ge 2$ possible answers in view $i$. Set $g_k=\exp(\operatorname{mean}_i\log p_i(k))$ and $R=1-\sum_k g_k$. One probability vector $s$ used in all views protects the old mean log loss for every answer exactly when $s_k\ge g_k$ for all $k$. If $a$ is the unique largest component of $g$, another answer $b$ can win outright exactly when
>
> $$
> g_a-g_b<R.
> $$

<!-- PROOF_START: Where can the remaining probability go? -->
For answer $k$ the old mean loss is $-\log g_k$. The new loss is $-\log s_k$. The geometric mean is at most the arithmetic mean, so $\sum_k g_k\le1$. Each allowed prediction therefore has the form $s=g+R u$ for some probability vector $u$. Give all the remaining probability to $b$ to maximize its advantage. Equality in the displayed test only permits a tie.

The normalized geometric mean $g/\sum_k g_k$ gives the same change $\log\sum_k g_k$ in mean loss for every key. Any different prediction puts less than that share on at least one key, so its worst saving is smaller. For two answers, normalizing the geometric means gives exactly the average of the aligned log odds, converted back to a probability. Keeping each view's answer mass fixed gives the same changes in full loss.
<!-- PROOF_END -->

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

<!-- FIG:mass_room -->

The same test works when every view loses a different amount. Fix the old and new masses $M_i,M'_i>0$ of the answer set in each view before choosing $s$. Let $\rho$ be the geometric mean of $M'_i/M_i$, capped at one, and set $Z=\sum_k g_k$. To protect both mean losses on every possible answer we need

$$
\rho s_k\ge g_k\quad\text{for every }k.
$$

<!-- PROOF_START: Why cap the ratio at one? -->
On answer $k$ the change in mean full loss is $\log g_k-\log s_k-\operatorname{mean}_i\log(M'_i/M_i)$. The conditional change leaves out the last term. If mass rises on the geometric average, the conditional comparison is stricter. If it falls, the full comparison is stricter. Taking the smaller of one and the geometric mean ratio enforces both.

Summing gives $Z\le\rho$. This is sufficient too. All feasible predictions have the form

$$
s=\frac{g}{\rho}+\left(1-\frac{Z}{\rho}\right)u
$$

for a probability vector $u$. At $\rho=Z$ only the logarithmic pool remains. To make $b$ beat the original winner $a$, give the rest to $b$. The sharp condition is $g_a-g_b<\rho-Z$.
<!-- PROOF_END -->

There are two separate questions to ask before spending another pass.

1. **Can any common prediction work?** We need $\rho\ge Z$.
2. **Can it change the winner?** We need enough left to cover the lead, $g_a-g_b<\rho-Z$.

At 99% retention, 38 of the 64 main pairs passed the first test. At 95%, only 25 versus 36 did. At 90%, none did. These are hypothetical reductions applied to recorded scores. No extra model run is involved. The [interval check](https://github.com/LocalSymmetry/gnomon-public/blob/main/results/loop-composition/code/mass_room.py) covers all the slider settings.

The two resets give us a question to carry into the next chapter. Two states agree on everything we have read so far. Which future question might still tell them apart?

[Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html#what-can-a-future-query-see) asks that question about the queries a transformer can send to its stored keys and values.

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

- [LocalSymmetry, What comes back on the next pass?](https://github.com/LocalSymmetry/gnomon-public/tree/main/results/loop-composition) gives the signed measurements, the stored response tables and checks of the finite comparisons. [Ouro in four passes](https://localsymmetry.github.io/hidden-information-book/records.html#ouro-in-four-passes) has a short replay.
- [Glimmer with a delayed sign](https://localsymmetry.github.io/hidden-information-book/records.html#glimmer-before-the-sign). The 144 paired outputs cover 24 related families. The edit uses a second expression supplied by the experimenter.
- [LocalSymmetry / Gnomon Research Series (2026), Hidden Information, public evidence register](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/docs/evidence.json). LOOP-PQ4-27B-006 records file sizes, the 64-page packing audit, KL ratios against tied rounding, and the held-out loss comparison with a fitted tied table over 24 blocks. The 17-weight witness is a separate calculation.
- [LocalSymmetry / Gnomon (2026), One-channel feasibility](https://github.com/LocalSymmetry/hidden-information-book/blob/870efa9c80b694ef38335d9cb574a9194f291002/labs/one_channel.py). Computes the joint width, error and energy constraint for two scalar readers.

**Evidence available.** The paired-codebook comparison has a [summary record](https://localsymmetry.github.io/hidden-information-book/evidence.html). The two $\alpha$ values are the experiment's setting labels. The summary does not give enough implementation detail to reconstruct them. The [reader measurements](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/reader_geometry.json) contain the fitted error summaries. Replicating the geometry scan, side-channel ablations and reader fits requires the original runs or factors. The signs experiment includes the recorded pairs.

---

## Part V Practice Problems & Worked Solutions
### *Rounding, allocation decisions and repeated use of the same weights*

In each problem state what stays fixed. Is it a coordinate system, the number of stored bits, the table of indices or the number of passes? The choice affects which comparison answers the question.

These problems draw on [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#sources-and-contributions-for-chapter-15), [Chapter 16](https://localsymmetry.github.io/hidden-information-book/ch16.html#sources-and-contributions-for-chapter-16), [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html#sources-and-contributions-for-chapter-17) and [Chapter 18](https://localsymmetry.github.io/hidden-information-book/ch18.html#sources-and-contributions-for-chapter-18). The examples and solutions are Gnomon teaching materials.

<!-- PROBLEM_START: 5.1 | ★ Computation | Which layer needs more bits? -->
**(a)** A layer takes two centered inputs with covariance
$$H_A=\begin{pmatrix}1&0.98\\0.98&1\end{pmatrix}.$$
We round the first weight, leaving $\delta_1=w_1-q_1$. Find the mean squared output error if we leave the second weight alone. Then find the increment $\Delta_2$ to the second weight that minimizes the error. By what factor does this reduce the error when $\delta_1\ne0$?

**(b)** A second layer of the same size has $H_B=I_2$. Compare the traces, the two Schur pivots and their geometric means. What can a rule based on the trace alone tell us about the relative cost of compensated rounding (`Q.2b`)?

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
**(a)** Let $Q$ round to the nearest point in $\mathcal C=\{-1,0,1\}$. At $w=0.35$ compare $Q(w)$ with $Q(3w)/3$. How would you change the codebook so the two calculations agree for every weight, assuming corresponding tie rules (`Q.DISC-A`)?

**(b)** Two groups have response bounds $L_1=1$ and $L_2=3$. Choose positive weights summing to one. Use Cauchy–Schwarz to minimize $L_1^2/\omega_1+L_2^2/\omega_2$ and prove uniqueness. Compare the minimum with the value for equal shares (`Q.2-SINK-B`).

**(c)** Let an allocation $\widehat a$ minimize $\widehat L$ over a finite nonempty set of files under a common byte budget. Suppose $|L(a)-\widehat L(a)|\le\epsilon$ for every feasible file. Prove $L(\widehat a)\le\min_a L(a)+2\epsilon$. Can equality occur (`Q.RD`)?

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
**(a)** A teacher assigns probabilities $p=(0.55,0.43,0.02)$ to three answers. Find the nearest distribution in forward KL at which answer 2 ties or beats answer 1. Compute the original log-probability margin and the smallest possible $\ell_\infty$ logit change that closes the margin (`Q.KL-FLIP` and `Q.MARGIN`).

**(b)** A two-pass model reads the same index $q_i$ from two tables, $c^A=\mu+v$ and $c^B=\mu-v$. Give a concrete example in which both passes contribute equally and the second table cannot reduce the best loss. Explain this using Theorem 18.1 (`U.L3-A`).

**(c)** In a different linearized fit, keep $\mu$ fixed and write $L(t)=\|r_0+tDv\|^2$. You measure $L(1)=1.40$, $L(-1)=1.00$ and $L(0)=1.15$. Which table order is better? Is that order at unit magnitude the best possible choice if we can scale $v$ freely?

<!-- SOLUTION_START: Worked solution to Problem 5.3 -->
**(a)** Average the two leading probabilities and leave the third alone. Theorem 17.2 gives $q^\star=(0.49,0.49,0.02)$ and
$$D_{\rm KL}(p\Vert q^\star)=0.55\ln(0.55/0.49)+0.43\ln(0.43/0.49)\approx0.0073654\text{ nats}.$$
This is a tie. Transferring an arbitrarily small additional mass from answer 1 to answer 2 gives a strict reversal.

The log-probability margin is $m=\ln(0.55/0.43)\approx0.24613$. Since the difference of two logit changes is at most $2\|\delta\|_\infty$ in magnitude, we need $\|\delta\|_\infty\ge m/2$. Taking $\delta=(-m/2,m/2,0)$ attains the bound, about 0.12307.

**(b)** Let the model return the average of the two table values for each weight. Each output is $(\mu_{q_i}+v_{q_i}+\mu_{q_i}-v_{q_i})/2=\mu_{q_i}$. Hence $D_q=0$, so $D_\perp^\top r=0$ for every residual. No gain is possible.

**(c)** Subtract the two orders. Their difference $0.40=4\langle r_0,Dv\rangle$ is positive, so swapping the tables reduces the loss from 1.40 to 1.00. Averaging the two losses removes the cross term. This gives $\|Dv\|^2=(1.40+1.00)/2-1.15=0.05$. Thus
$$L(t)=1.15+0.20t+0.05t^2=0.95+0.05(t+2)^2.$$
The best setting is $t=-2$. It predicts a loss of 0.95 if that scaling is permitted and the linearized calculation remains applicable.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.4 | ★★★★ Design | Which errors cancel, and when should the loop stop? -->
**(a)** Compute the coherence ratio $\mathcal R_4$ for each sequence of scalar contributions $(1,1,1,1)$, $(1,-1,1,-1)$ and $(1,1,-1,1)$. Does a ratio of one require independent errors?

**(b)** Three targets $w=(0,1,5)$ must use the one-bit indices $q=(0,0,1)$. The odd-pass shares are $a=(0.75,0.25,0.50)$, giving effective weights $\widehat w_i=a_i c^A_{q_i}+(1-a_i)c^B_{q_i}$. Minimize the sum of squared errors first for a tied table $c^A=c^B$, then for separate tables. Which storage costs are equal (`U.L3-B`)?

**(c)** In Theorem 18.2 take $\rho=2$ and $\sigma=0.05$. Evaluate the risk for $T=1,\ldots,5$. Use the threshold inequality to prove which depth is best over *all* positive integers (`U.L4-B`).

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
