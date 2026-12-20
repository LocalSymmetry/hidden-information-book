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

<!-- PROOF_START: The obstruction and the editor that attains it -->
Subtract the desired vector. In the donor difference, first move from $(a,b)$ to $(c,b)$ and then to $(c,d)$. The measured errors span exactly

$$
D(P)=M(P-I)U+MPV.
$$

Both terms occur separately by keeping one fact fixed. For $w\in U\cap V$, subtract the errors $M(P-I)w$ and $MPw$ to obtain $Mw$ up to sign. Also $MU\subseteq D(P)+\operatorname{im}(MP)$. These facts give the lower bounds.

Choose a basis of $M(U\cap V)$, extend it to a basis of $MU$, and lift the added vectors to $U$. Keep $k=\min(r,u-b_0)$ of the added lifts. Their span is disjoint from $V$. Complete a basis of $U$ with the other added lifts, lifts in the intersection for its image basis, and a basis of $U\cap\ker M$. Project onto the kept lifts, killing all the other basis vectors and all of $V$. This is consistent because the killed part of $U$ contains $U\cap V$. Extend by zero on any remaining complement. The resulting projection has rank $k$ and leaves error span of dimension $u-k$.
<!-- PROOF_END -->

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

Now try sliding the distinction between zero and one along a single internal edge, as we did for trees. A candidate matrix $Z$ would have to satisfy $ZM_0=xM_0$ and $ZM_1=yM_1$. Both matrices are invertible. Hence $Z=xI=yI$ and the local test sees only one block. It missed the cancellations around the triangle.

> **Theorem 15.5 · A test that survives loops.** Take a nonzero real tensor on at least three exposed axes and remove the unused directions on each axis. Choose any connected graph on those axes. For each edge $ij$ let $F_{ij}$ be the unfolding with that pair as rows and let $G_{ij}=F_{ij}F_{ij}^\top$. The dimension of the solution space in symmetric matrices $X_i$ of
>
> $$
> (X_i\otimes I-I\otimes X_j)G_{ij}=0
> $$
>
> is the number of finest simultaneous orthogonal blocks. Even a path of pairs suffices.

<!-- PROOF_START: How pairs detect a global block -->
The column spaces of $F$ and $FF^\top$ agree over the reals. Each equation therefore tests equality of the two actions on the full tensor. Equality propagates along the comparison graph. As in the determinant test above, the common actions form a commuting algebra. Its joint eigenspaces give the finest blocks and each block projector belongs to the algebra. Every solution is a scalar on each block. This proves the dimension formula.
<!-- PROOF_END -->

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

A group of size $a$ costs $2^a-1$ beyond the constant. Moving a bit from a group of size $a$ to one of size $b\le a-2$ saves $2^{a-1}-2^b>0$. Thus the minimum requires balanced groups and no extra terms. Conversely, splitting any monomial across the groups realizes it with at most $d$ factors. Finally every function within error less than one of parity has positive correlation with parity. Every term missing even one bit has zero correlation.
<!-- PROOF_END -->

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

<!-- PROOF_START: How the best single head determines the best layer -->
Let $\chi=(-1)^{\sum_i x_i}$. The largest possible $|\mathbb E[h\chi]|$ for one head under uniform bits is $1/G_*$. To see the key step, orient each bit toward the larger pooled weight, normalize the lower weights $a_i$ to sum to one, and write the reciprocal denominator as an integral of exponentials. The alternating sum factors across the bits. Its magnitude is largest for opposite endpoint values and the full allowed weight change. The resulting bound is

$$
2^{1-n}\int_0^\infty e^{-u}\sum_i a_i \prod_{j\ne i}g(a_j)\,du,\qquad g(a)=1-e^{-(\kappa-1)ua}.
$$

Averaging any two masses $a,b$ increases both $g(a)g(b)$ and $a g(b)+b g(a)$, by monotonicity and concavity. At equal masses the integral is $1/G_*$ by substitution. Equality gives, up to sign and bit flips, the head with weights $1,\kappa$ and values $+1,-1$.

The whole answer must have correlation one. At minimum gain every head must therefore maximize this correlation in the required direction. Each maximizing head is a translated copy of the same function on the cube, after transferring its sign to the output weight. Every nonconstant Walsh coefficient of that function is nonzero. To cancel all the intermediate interactions, the combined weights on translations $t$ must be of the form $2^{-n}(C+G_*\chi(t))$. At most half can vanish. Choosing $C=G_*$ uses only even flips. The output constant removes the mean.

For the independent head count, clearing the positive denominators gives a polynomial whose degree is at most the number of heads. It has the sign of parity, so its degree is at least $n$. Conversely, $n$ distinct reciprocal functions of the count together with a constant interpolate all $n+1$ answers. The [complete proof](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/AttentionGain.md) includes the equality conditions and the case of inexact answers.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why the extra cost is a sum of squares -->
Take any final linear reader $w$ with $w^\top v_L=1$. At each cut $Q_j^\top w$ pairs to one with $v_j$. Its component parallel to $v_j$ is exactly $v_j/\|v_j\|^2$. The remaining component is perpendicular. The squared worst error is $\sum_j\|Q_j^\top w\|^2$ by Cauchy–Schwarz, attained by aligning the collection of errors with the pulled-back readers. Pythagoras gives the displayed expression.

Why can a nonlinear decoder do no better? Put $C=\sum_jQ_jQ_j^\top$. It is positive definite since $Q_L=I$. The minimum over readers is $1/(v_L^\top C^{-1}v_L)$, attained by a multiple of $C^{-1}v_L$. To move a clean final state $a v_L$ to zero, take $e_j=-a Q_j^\top C^{-1}v_L$. Their total squared norm is $a^2v_L^\top C^{-1}v_L$. At the largest allowed $a$, both $a$ and $-a$ can give exactly the same observation. No decoder can guarantee a smaller error on both.
<!-- PROOF_END -->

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

<!-- PROOF_START: How to force a collision and prove it is the first -->
The remaining coefficients after block $j$ sum to $-s_j$. Read $x+t z$ at the end. An error at block $j$ therefore enters with coefficients $(1,t-s_j)$. The maximum possible change is $\delta$ times the denominator above. A median minimizes that denominator. Below the threshold the original sign survives.

For the positive input, subtract $\delta_*$ in the first coordinate after each block. In the second coordinate subtract $\delta_*$ at the lower half of the sorted heights and add it at the upper half, splitting ties as needed. The second-coordinate errors sum to zero. Their effects on the reader all push toward zero. The final state is exactly the origin. Opposite errors take the negative input to the same point.
<!-- PROOF_END -->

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

<!-- PROOF_START: How to compare every tree -->
For this task a cut splitting $b$ pairs has rank $r=2^b$ and equal nonzero singular values after probability weighting. Each complete pair contributes a rank-one factor. Each split pair contributes a scaled identity. The [proof for general trees](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md) shows that the optimal allocation on such a cut divides the unit power evenly among its $r$ required directions. In coordinates where the clean second moment is the identity, a disturbance then contributes $rz$ times the identity. The two children are independent. Their second moments multiply at a normalized merge, which has orthonormal rows.

So each leaf starts at $q=1+2z$. Multiply the child numbers at a merge and add $rz$, except at the root where we just multiply. Subtract the clean second moment, one, to get the squared error. Joining a matched pair gives $A=q^2+z$. Joining unrelated bits gives $q^2+4z$ and increases the cost. A triple always splits one pair. There are just two shapes, giving best errors $A^2-1$ and $(Aq+2z)q-1$. Subtraction gives the claim.
<!-- PROOF_END -->

The deeper tree has to keep an unfinished comparison alive. What does it gain? Errors from two parallel branches can multiply at their meeting point. A new error added above an earlier one never multiplies that earlier error directly. The best choice depends on the price of carrying the unfinished comparison and the price of multiplying errors.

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

Attention gives us a different, very concrete pairing. A query decides between two visible keys using their score difference. That difference equals the log ratio of the two attention probabilities, with any fixed bias accounted for. What would it cost to have two heads use the same keys?

Make a table $M_h$ for each head. Each row is a possible query and each column compares two keys in the same order across heads. Enter the dot product of the query with the key difference, before the usual division by $\sqrt d$. Weight rows and columns by the square roots of their probabilities. Use the same column probabilities in every head. The matrix $M_h^\top M_h$ records how the different comparisons vary together across queries.

> **Theorem 15.13 · Sharing keys without an extra noise cost.** Fix width $d$, positive head weights and the product grid just described, with common contrast probabilities. Allow arbitrary query and key tables that preserve the clean scores of these comparisons. Give the query and key difference independent centered isotropic noise with fixed positive variances, common across heads. A group can share keys exactly if its vertically stacked score table has rank at most $d$. Among feasible groups, the optimal average squared error in log attention odds equals the separate optimum exactly when all $M_h^\top M_h$ agree.

<!-- PROOF_START: What is forced on the key side -->
With positive head weights summing to one, stack the tables after multiplying each by the square root of its head weight. Call this matrix $M$. Sharing means $M=QK^\top$ with $d$ columns per factor. The rank condition follows from factorization. For query and key-difference variances $z_q,z_k$, the error is

$$
z_q z_k+\frac{z_k\|Q\|_F^2+z_q\|K\|_F^2}{d}.
$$

This follows by expanding the noisy dot product and averaging the three uncorrelated error terms. The balanced singular value factorization minimizes the numerator. Every minimizing key factor satisfies $KK^\top=\sqrt{z_k/z_q}(M^\top M)^{1/2}$, as shown by [completing squares](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Selectivity.md). A tie with separate heads requires a common factor optimal for each head, forcing equal right Gram matrices. Conversely when the Grams coincide the stack has that same Gram, so the balanced factorization gives a tie.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why the third command removes every alternative -->
Subtract the answers for commands $i$ and $j$. The shared result cancels. The two codes together tell us both $x_i$ and $x_j$. They have exactly enough coordinates to carry those two blocks.

To justify the word “exactly,” fix the other blocks. The map from the two requested blocks to their pair of codes is a continuous injection in dimension $2r$. By invariance of domain its image is open. Vary the remaining blocks a little. The resulting code pair is still in the original slice's image. Since the two requested blocks are determined by that code pair, its preimage on the original slice must be the original point. Thus the code pair is unchanged. Connectedness extends this conclusion to every setting of the other blocks.

Now pair $i$ first with $j$ and then with a third index $k$. The code $E_i$ depends only on $(x_i,x_j)$ and only on $(x_i,x_k)$. It must depend on $x_i$ alone. The difference $H(x)-x$ can therefore be calculated from any one block alone. The blocks vary independently, so the difference is constant. The anchor makes it zero. The correction recovers the requested block, proving the last assertion.
<!-- PROOF_END -->

This is a place where architecture and interpretation meet. The task tells us how to build a shared path and a small reader. The same proof tells us what we will find inside **every** exact implementation with these resources. An identity function could still be implemented by several operations. Without the anchor, a constant can move between the branches. On a finite input list a lookup table can defeat the dimension argument.

If the small reader is a weighted average of the original blocks, with nonnegative weights summing to one and the same allowed range in every block, try an input where all blocks equal $z$. The reader has to return $z$. Since it depends only on the requested block, it must return that block on every input. When that block lies outside the convex hull of all the others, the entire weight has to land on it. We can identify the retrieved value more often than we can identify the weights.

[The general three-task test](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) uses ranks of observable differences to decide whether an arbitrary common function is unique for three feasible linear tasks. It also gives a stability estimate for imperfect doubling.

##### What changes if each block is one bit?

Run all eight binary inputs through the same three commands. Give each branch two possible messages. Subtract the answers to commands 1 and 2. The common calculation cancels, leaving $(x_1,-x_2,0)$. The two messages must identify all four possibilities for $(x_1,x_2)$. There are only four message pairs, so changing $x_3$ cannot change either message.

Repeat with commands 1 and 3. The first message is now independent of $x_2$ as well. It can only rename $x_1$. The same holds for the other two messages. The shared calculation must copy the input, up to a constant offset that disappears if we require $H(0)=0$.

<!-- PROOF_START: Finite alphabets and a bound when some answers are wrong -->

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

<!-- PROOF_END -->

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

<!-- PROOF_START: Compare two windows sharing all their middle steps -->
Call the difference between the actual step and its intended update its error. We can arrange for any two chosen transitions to be the first and last steps of a word of length $L+1$. Fix the first transition. Set all middle increments to zero except the last middle increment. The first $L$ steps give a continuous map of that free increment within a bounded distance of a translation. Such a map reaches every state by Brouwer's fixed point theorem. Aim it at the start of the chosen last transition.

Subtract the error sums on the two overlapping windows of length $L$. The middle errors cancel. Any two step errors are therefore within $2\varepsilon$ of each other. Comparing one step with the average along a word starting there gives the bound $(2-1/L)\varepsilon$. This settles $L=2$ and shows that varying one increment can reach any next state by the same fixed point argument.

For $L\ge3$ let $h$ be the error on a chosen step from $x$ to $y$, $c$ on a return to $x$ and $t$ on a loop at $x$. The three sums $A=h+(L-1)t$, $B=2h+c+(L-3)t$ and $C=c+(L-1)t$ each come from a legal word of length $L$. Use $Lh=A+(L-1)(B-C)/2$ and the triangle inequality. The [companion](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/boundary/Overlap.md) constructs examples attaining the bounds.
<!-- PROOF_END -->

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

> **Theorem 15.17 · Two reads force a star.** Let $x,v_1,\ldots,v_n$ be independently variable real vectors of dimension $d$, with $n\ge2$. A continuous encoder fills $n+1$ cells of $d$ coordinates each. Given $i$, a deterministic reader may inspect at most two cells before learning the sign. Its only data come from those reads. If it always returns $x\pm v_i$ exactly, the pairs are fixed across inputs. After renaming cells, request $i$ always reads cells $0$ and $i$. Cell $0$ depends only on $x$. Cell $i$ can depend only on $(x,v_i)$.

<!-- PROOF_START: How two reads leave only one possible graph -->
The two possible answers recover $(x,v_i)$. Together the requests recover the entire input. By invariance of domain, storage is a homeomorphism onto an open region of the cell space.

Fix an input and one request. Vary all the unread cells slightly, keeping the read values fixed. The reader takes exactly the same steps. Inverting storage gives inputs with the same $(x,v_i)$. At most $(n-1)d$ coordinates can vary independently there. So the reader must open two distinct cells. The dimensions now match. Invariance of domain again says these variations cover a neighborhood within the set of inputs fixing $(x,v_i)$.

Thus the entire read transcript is locally constant on that set. The set is connected, so the transcript is constant there. Why must the *pair of indices* also stay fixed when $(x,v_i)$ changes? For each unread cell we just found a change of the other inputs that moves it. By continuity the same change still moves it at nearby inputs. A read cell could never move that way. Hence all unread cells remain unread nearby. Connectedness gives one pair throughout.

Now a cell shared by two requests can depend only on their common input $x$. No edge can have two shared ends, since then it could never supply its own $v_i$. Choose one private end per edge. These consume $n$ distinct cells. Every other end must be the one remaining cell.
<!-- PROOF_END -->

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

<!-- PROOF_START: Why a cycle fails and a chain must amplify -->
Any $s$ requests together must approximate $x$ and their $s$ values, by the average and half-difference trick. A cycle gives only $s$ cells. Borsuk–Ulam on the boundary of the product of $s+1$ unit balls gives opposite inputs with identical readings. At least one block has norm one, ruling out error below one. Conversely, choose a root in each tree, store $x$ there and add a tiny multiple of the next packet as you move along each edge. The difference recovers that packet. The parent's accumulated error can be made arbitrarily small on a finite tree.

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

<!-- FIG:fig06_attention_sink -->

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

<!-- EXPLORE:sink -->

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

<!-- FIG:fig07_loops_horizon -->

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

<!-- EXPLORE:signs -->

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

<!-- PROOF_START: Why can borrowing the keys undo the change? -->

For a single attention read at a fixed query, write $A_0,A_1$ for the two rows of attention weights and $V_0,V_1$ for the two arrays of values. The part of a joint edit missed by adding the two separate effects is

$$
A_1V_1-A_1V_0-A_0V_1+A_0V_0=(A_1-A_0)(V_1-V_0).
$$

That product can have either sign along the direction the next layer needs. On the fresh sample the mean first-token logit margin for the substituted answer over the original was $-78.18$ unedited, $-73.06$ with keys, $49.01$ with values and $-6.64$ with both. The mixed difference of these downstream margins is about $-60.77$. This includes later nonlinear computation. It is a different measurement from the identity for a single read.

<!-- PROOF_END -->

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

<!-- PROBLEM_START: 5.1 | ★ Computation | Schur Complements & Compensation-Shadow Inversion -->
**(a) Exact 2×2 Schur Complement Reduction:** Two correlated inputs $(x_1, x_2)$ have covariance $H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$. Suppose weight $w_1$ is rounded with error $\delta_1$. Compute:
1. The uncompensated Round-To-Nearest (RTN) squared output error $H_{11}\delta_1^2$;
2. With $\delta_1=w_1-q_1$, find the optimal increment in $w_2+\Delta_2$, the surviving linear residual variance $S_1 = H_{11} - H_{12}^2 / H_{22}$, and the exact factor by which error drops!

**(b) Compensation-Shadow Inversion (`Q.2b`):** Now compare Layer A ($H_A = \begin{pmatrix} 1 & 0.98 \\ 0.98 & 1 \end{pmatrix}$) against an isotropic Layer B ($H_B = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$).
1. Compute $\operatorname{Tr}(H_A)$ and $\operatorname{Tr}(H_B)$: how does a naive RTN / `imatrix` bit allocator divide bits between them?
2. Compute the Schur pivots $(S_1, S_2)$ and their geometric mean $\sqrt{\det(H)} = \sqrt{S_1 S_2}$ for both layers. Assume a continuous high-rate model $v_j=c\,2^{-2b_j}$ with the same $c$ throughout, an interior optimum and freely adjustable column rates at fixed total bits. Under the optimized two-column surrogate ($2\sqrt{\det(H)}\sqrt{v_1 v_2}$), how many times larger is Layer B's error than Layer A's at equal bits, and how many **extra bits per weight** ($\frac{1}{2}\log_2(\mathrm{GM}_B / \mathrm{GM}_A)$) should Layer B receive over Layer A?

<!-- SOLUTION_START: Show Worked Solution (Problem 5.1) -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.2 | ★★ Whiteboard Proof | `Q.DISC-A` Counterexample, `Q.2-SINK-B` Optimal Weights & `Q.RD` Regret -->
**(a) 1D Discrete Gauge Counterexample (`Q.DISC-A`):** Let $\mathcal{C} = \{-1, 0, +1\}$ with nearest-point encoder $Q(w) = \arg\min_{c\in\mathcal{C}}|w - c|$, weight $w = 0.35$, and scalar gauge $G = 3$. Compute $Q(w)$ vs. $G^{-1} Q(Gw)$ to verify directly why fixed-codebook discrete projection violates gauge equivariance.

**(b) Optimal Stratum Weights (`Q.2-SINK-B`):** *(Whiteboard proof, $\le 5$ lines)* Given two strata with sensitivity constants $L_1 = 1, L_2 = 3$ and normalized weights $\omega_1 + \omega_2 = 1$ ($\omega_g > 0$), use Cauchy–Schwarz on $\left(\sum_g \omega_g\right)\left(\sum_g \frac{L_g^2}{\omega_g}\right)$ to prove that the downstream bound prefactor $\frac{L_1^2}{\omega_1} + \frac{L_2^2}{\omega_2}$ is uniquely minimized at $\omega_g^\star = \frac{L_g}{L_1 + L_2}$. Evaluate the prefactor at $\omega^\star$ vs. uniform $\omega = (0.5, 0.5)$.

**(c) Uniform Surrogate Regret (`Q.RD`):** *(Whiteboard proof, $\le 4$ lines)* Suppose an allocator chooses $\widehat a \in \arg\min_{a \in \mathcal{A}_B} \widehat L(a)$ using a noisy surrogate satisfying $|L(a) - \widehat L(a)| \le \epsilon$ for all $a \in \mathcal{A}_B$. Prove $L(\widehat a) \le \min_{a \in \mathcal{A}_B} L(a) + 2\epsilon$.

<!-- SOLUTION_START: Show Worked Solution (Problem 5.2) -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.3 | ★★★ Debugging Clinic | When Lower KL Loses Accuracy (`Q.KL-FLIP`) & When Paired Codebooks Give Zero Gain -->
**(a) Exact Argmax-Flip KL Threshold (`Q.KL-FLIP` & `Q.MARGIN`):** A teacher model outputs 3-way answer probabilities $p = (0.55, 0.43, 0.02)$.
1. Using Theorem 17.2 (`Q.KL-FLIP`), compute the **exact smallest forward KL divergence** $D_{\mathrm{KL}}(p \| q)$ that allows competitor 2 to tie or beat leader 1, and write down the exact achieving distribution $q^\star$.
2. Compute the teacher's log-probability margin $m = \ln(p_1 / p_2)$ and use `Q.MARGIN` ($|\Delta m| \le 2\|\delta\|_\infty$) to find the smallest $\ell_\infty$ logit perturbation capable of closing that margin.

**(b) When Equal-Index Paired Codebooks Do Nothing (`U.L3-A`):** A developer implements paired codebooks $c^A_q = \mu_q + v_q,\; c^B_q = \mu_q - v_q$ on a 2-pass loop, expecting a guaranteed win over tied quantization (`TIED_FIT16`).
1. Construct a concrete scenario where **every** weight has identical sensitivity across odd and even passes ($a_i = \frac{1}{2}$ for all $i$), and show via Theorem 18.1 (`U.L3-A`, $D_\perp^\top r = 0$) that paired codebooks yield **literally zero gain** over tied quantization!
2. Suppose instead an experiment measures $L(+v) = 1.40$ and table-swapped $L(-v) = 1.00$ (with tied $L(0) = 1.15$). Using the exact swap identity $L(1) - L(-1) = 4\langle r_0, Dv\rangle$, what sign error occurred in $v$, and what happens if you simply negate $v \mapsto -v$?

<!-- SOLUTION_START: Show Worked Solution (Problem 5.3) -->
**(a) `Q.KL-FLIP` & `Q.MARGIN`:**  
1. The tie distribution averages the top two masses while leaving $p_3$ untouched: $q^\star = \left(\frac{0.55+0.43}{2}, \frac{0.55+0.43}{2}, 0.02\right) = \mathbf{(0.49, 0.49, 0.02)}$. By Theorem 17.2:
   $$D_{\mathrm{KL}}(p \| q^\star) = 0.55\ln\!\left(\frac{0.55}{0.49}\right) + 0.43\ln\!\left(\frac{0.43}{0.49}\right) \approx 0.063532 - 0.056167 = \mathbf{0.007365\text{ nats}}!$$
   The displayed distribution ties the leading answers. An arbitrarily small additional transfer from the leader to its rival gives a strict flip while staying below `0.0074` nats.
2. The teacher margin is $m = \ln(0.55 / 0.43) \approx \mathbf{0.2461\text{ nats}}$. Since $|\Delta m| \le 2\|\delta\|_\infty$, a logit perturbation of just **$\|\delta\|_\infty = m / 2 \approx \mathbf{0.1231}$** (`-0.1231` on choice 1, `+0.1231` on choice 2) closes the margin completely!

**(b) Paired Codebook Null Regime & Swap Diagnostic:**  
1. When every weight has $a_i = \frac{1}{2}$ (identical pass-1 and pass-2 Jacobians), the effective weight is $\widehat w_i = \frac{1}{2}(\mu_{q_i} + v_{q_i}) + \frac{1}{2}(\mu_{q_i} - v_{q_i}) = \mu_{q_i}$ — the differential vector $v$ cancels out of the objective identically ($D_q = 0 \implies D_\perp^\top r = 0$)! By `U.L3-A`, $L_{\mathrm{tied}}^\star - L_{\mathrm{paired}}^\star = \|P_{D_\perp} r\|^2 = \mathbf{0}$. For strict improvement the residualized differential columns must correlate with the tied residual. Non-collinearity alone is insufficient.
2. From $L(+v) - L(-v) = 1.40 - 1.00 = +0.40 = 4\langle r_0, Dv\rangle > 0$, the differential table $v$ was applied with the **wrong sign** (resonating constructively with the tied residual $r_0$ instead of cancelling it!). Simply swapping tables ($v \mapsto -v$) drops loss immediately from `1.40` (worse than tied `1.15`!) down to **`1.00`** (strictly beating tied `1.15`!).
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 5.4 | ★★★★ Systems Challenge | Coherent Resonance $\mathcal{R}_4$, 3-Weight Paired Cancellation & Finite Optimal Depth $T^\star(\sigma)$ -->
**(a) Coherent Resonance Ratio $\mathcal{R}_4$:** Compute $\mathcal{R}_4 = \|\sum_{s=1}^4 v_s\|^2 / \sum_{s=1}^4 \|v_s\|^2$ for three 4-pass scalar perturbation trajectories:
1. Tied constructive resonance: $(+1, +1, +1, +1)$;
2. Alternating destructive cancellation: $(+1, -1, +1, -1)$;
3. Mixed resonance: $(+1, +1, -1, +1)$.

**(b) Mini 3-Weight, 2-Level Paired Witness (`U.L3-B`):** You must quantize three target weights $w = (0, 1, 5)$ using one 1-bit index per target with **two** possible values $q_i \in \{0, 1\}$, with odd-pass weights $a = (0.75, 0.25, 0.50)$ and effective weight $\widehat w_i = a_i c^A_{q_i} + (1 - a_i) c^B_{q_i}$. Assigning $q = (0, 0, 1)$:
1. Compute the minimum squared error $L_{\mathrm{tied}}^\star = \sum_i (\widehat w_i - w_i)^2$ for ANY tied 2-level table ($c^A = c^B = \mu$).
2. Construct the exact paired table $(c^A, c^B)$ achieving **$L_{\mathrm{paired}}^\star = 0$** using the exact same 1-bit index stream $q = (0, 0, 1)$!

**(c) Exact Finite Optimal Depth $T^\star(\sigma)$ (`U.L4-B`):** In Theorem 18.2 with growth factor $\rho = 2.0$ and compulsory drift $\sigma = 0.05$ ($\sigma^2 = 0.0025$), recall $S_T = \frac{\rho^{2T} - 1}{\rho^2 - 1}$ and $R_T(\sigma) = \frac{1}{T} + \frac{1}{S_T} + \sigma^2 S_T$. Evaluate $S_T$ and $R_T(0.05)$ for $T = 1, 2, 3, 4, 5$, find the exact optimal depth **$T^\star(0.05)$**, and verify it against the closed-form threshold inequality $\sigma^2 \ge \frac{1}{S_T S_{T+1}} + \frac{1}{T(T+1)\rho^{2T}}$.

<!-- SOLUTION_START: Show Worked Solution (Problem 5.4) -->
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
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
