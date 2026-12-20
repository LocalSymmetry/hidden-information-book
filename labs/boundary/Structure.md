# What has to stay together?

*Mathematical companion to [Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#which-facts-can-we-move-separately). Gnomon, 20 December 2026. Research proofs, open to correction.*

A tensor with many exposed indices can be studied before anyone chooses an input side. A split of the **axes**, a split of the **values inside every axis**, and a split of **what can be edited independently** are different questions. This note gives a finite test for each. Restricted alphabets, positivity, and arithmetic can change an answer.

## 1. Split the axes

Given a nonzero real array $T$, a split of its axes $A|A^c$ is a product split exactly when the corresponding matrix $F_A$ has rank one. Test all its two-by-two minors or find one nonzero pivot and check every bordered minor through it. The pivot method costs linear work in the number of entries for a specified split.

**Structure.** The product splits determine a unique finest partition into factors. For two splits $A|A^c$ and $B|B^c$, write $T=X_A\otimes Y_{A^c}$. The second flattening has rank equal to the product of the ranks of $X$ across $A\cap B$ and $A\setminus B$ and $Y$ across $B\setminus A$ and $(A\cup B)^c$, by the Kronecker product rule. Both ranks must be one. Refine repeatedly. Empty intersections are omitted.

If all entries are strictly positive we can find that partition without trying every split. In $\log T$, join two variables if some two-variable rectangle has nonzero alternating sum at some fixed setting of the other variables. Equivalently use cross-products in $T$. For a disconnected pair the first difference in one variable is unchanged by changing the other. Telescope from a fixed baseline to see that the log table is a sum over connected components. Conversely a product split never crosses such an edge. This log argument requires positivity. The same additive argument works for signed scores directly, under an additive model. See [Kuo, Sloan, Wasilkowski and Woźniakowski](https://web.maths.unsw.edu.au/~fkuo/pubs/preprint/ksww09-decomp.pdf) on anchored decompositions.

**Costs of a rank approximation.** Normalize $\|T\|_F=1$. The squared best rank-one residual at a cut is $1-\sigma_1^2$. For two crossing cuts, set $\eta=\sqrt{2-2\sigma_1(F_{AB})}$. Write $s_X$ for the decreasing vector of singular values at cut $X$, with zero padding. Then

$$\|s_{AC}-\operatorname{sort}(s_A\otimes s_C)\|_2\le3\eta.$$

The unit leading outer product for $AB|CD$ is at distance $\eta$. Its crossing spectrum factors. Each of the three spectra changes by at most $\eta$ in Euclidean distance by the singular-value perturbation inequality of Mirsky. Products of unit vectors cost the sum of the two deviations, and sorting can only reduce Euclidean distance. This gives a compatibility check for independently estimated spectra. See [Krämer](https://arxiv.org/abs/1701.08437) for feasible singular values in tensor trains.

## 2. Split the values inside each axis

Let $T\in\bigotimes_{i=1}^d V_i$ be real, $d\ge3$, with fixed Euclidean metrics. First restrict to **mode supports**, the column spaces of the one-leg unfoldings. A tensor is *concise* if all those spaces have full dimension. The zero tensor is handled separately. A block decomposition here means

$$
V_i=\bigoplus_{\alpha=1}^b V_{i\alpha},\qquad
T=\sum_{\alpha=1}^b T_\alpha,\qquad
0\ne T_\alpha\in\bigotimes_i V_{i\alpha},
$$

orthogonal on **every** leg. This is stronger than an orthogonal list of vectors in the full product space. It also differs from CP decomposition, which asks for rank-one terms.

**Prior foundations.** [Riedel](https://arxiv.org/abs/1310.4473) proves uniqueness of maximal local orthogonality for multipartite pure states. [Huang, Lu, Ye and Zhang](https://arxiv.org/abs/2110.07915) study centers of multilinear forms. See also the three-leg symmetry algebra in [Jelisiejew, Landsberg and Pal](https://arxiv.org/abs/2205.05713). We give the real linear equations because we need their exact behavior at a network boundary.

Let $X_i^{(i)}$ denote acting on the $i$-th leg only. Form the linear operator

$$
\mathcal L_T(X_1,\ldots,X_d)=
\big((X_i^{(i)}-X_1^{(1)})T\big)_{i=2}^d,\qquad X_i=X_i^\top.
$$

**Block count.** Its nullity equals the number of finest blocks. In particular the determinant of $\mathcal L_T^\top\mathcal L_T$ restricted to the perpendicular complement of the common identity tuple is positive precisely when there is one block. Use a basis of that complement, or an exact rank calculation. The empty determinant is one.

**Proof.** For two solutions $X,Y$ choose three distinct legs $i,j,k$. Suppress the action superscripts. We have

$$
X_iY_iT=X_iY_jT=Y_jX_iT=Y_jX_kT
=X_kY_jT=X_kY_iT=Y_iX_kT=Y_iX_iT.
$$

Conciseness gives $[X_i,Y_i]=0$. Also $X_iY_iT=X_iY_jT=Y_jX_jT=X_jY_jT$. Thus the solutions form a unital algebra of commuting symmetric tuples. Simultaneously diagonalize a basis on each leg. A nonzero tensor entry can only connect coordinates with the same joint eigenvalues, by the equations. Every joint eigenvalue list occurs on every leg, by conciseness. Each list gives one block. The tuple of coordinate projectors onto that list solves the equations. Conversely each solution is scalar on each such block. Therefore the dimension of the algebra is exactly the number of lists. Any competing orthogonal block projection belongs to it and is a union of those blocks. This proves uniqueness as subspaces up to naming. $\square$

A generic linear combination separates different joint eigenvalues with probability one under a continuous density. Exact algebraic subspaces may require field extensions even for integer data. For a matrix with only two legs, the third leg in the proof is missing. The identity matrix already admits many different matched orthonormal bases.

## 3. Compute the split before contracting a tree

**Tree composition theorem.** Take a tree of real cores with ordinary pairwise index contractions. Every internal edge must separate two nonempty sets of external legs. There must be at least three external legs. All dimensions are positive. Every local unfolding with a single leg as rows must have full row rank. Include *all* external ports. To count the finest external orthogonal blocks, solve one system.

1. Put one symmetric variable $X_i$ on each external leg.
2. Put an unrestricted square matrix $Z_e$ at one end of each internal edge. Use $Z_e^\top$ at the other end.
3. At each core, require that applying the assigned matrix on any one incident leg gives the same tensor as applying the assigned matrix on any other one.

The nullity equals the global block count. Restriction from local solutions to external tuples is a linear bijection. In particular, a change of basis inside a bond need not preserve its Euclidean metric.

**Proof.** Cutting any edge gives two maps from the bond coordinates into the exterior tensor spaces of the two components. Both maps are injective. Orient each branch away from the cut. Each step applies an injective one-leg unfolding followed by a tensor product of injective maps. The same argument proves global conciseness at each exterior leg.

The local identities give global ones by sliding an action along the unique path between two ports. At a contraction a matrix slides to its transpose. Conversely cut an internal edge and write the global unfolding as $F=LR^\top$, with both factors full column rank. For exterior actions on opposite sides the global equations give
$$
XLR^\top=LR^\top Y^\top .
$$
Here $X,Y$ include identities on all other exterior factors on their side. Applying a right inverse of $R^\top$ shows $XL=LZ$ for a unique $Z$. Cancellation then gives $YR=RZ^\top$. The same $Z$ works for all choices of legs on the two sides by the global equations and injectivity. Assign the bond actions using the transpose convention above. At any vertex, comparison between any two incident directions now gives the same global tensor. The maps from that vertex's incident bonds out to their branches are injective, so the local core tensors agree as well. This supplies the unique lift. $\square$

**Why pruning matters.** Attaching a closed one-dimensional leaf to a copy tensor leaves the global tensor unchanged. Treating that artificial port as another required transfer direction forces a scalar. Contract terminal branches with no exposed leg and recheck the ranks before running the test. On a tree, rank-deficient edges can be compressed using the actual flattening supports. On a cycle the proof by deleting one edge no longer applies.

**A determinant without the exponential array.** If the local matrix of constraints is $L$, let $\iota$ be the common identity in its variable coordinates. Then $\det(L^\top L+\iota\iota^\top)>0$ exactly in the one-block case. Indeed its nullspace is $\ker L\cap\iota^\perp$. Count variables by
$$
D=\sum_{i\ {\rm external}}d_i(d_i+1)/2+\sum_{e\ {\rm internal}}r_e^2.
$$
The raw number of rows is $\sum_v(\deg v-1)\prod_{\ell\ni v}d_\ell$, counting open legs in the degree. A dense solve is polynomial in those quantities. Exact ranks are preferable to determinants in software. In floating point avoid squaring the condition number via normal equations.

There is also a linear-in-vertices algorithm for bounded local dimensions and degree. For each rooted branch, pass the linear subspace of parent-leg actions extendable through that branch. Intersect child conditions with the local equations and project onto the parent leg, transposing at each bond. At the root solve the remaining constraints. A fixed action on any one leg determines the actions on the other legs uniquely by conciseness, so projecting introduces no hidden multiplicities. Back-substitution recovers a basis. This is arithmetic complexity. Rational bit sizes may grow.

**Verification.** [tree_blocks.py](tree_blocks.py) implements the sparse rational system for binary ports. It compares with explicit expansion in 45 small cases. For a chain of 98 three-way copy cores with 100 exposed binary indices the tensor has $2^{100}$ entries, but the system has 688 unknowns. It returns two blocks. An invertible shear on one internal leg and the inverse transpose on its partner still give two. Imposing internal symmetry incorrectly gives one. An unmatched shear gives one. These cases check the distinction between latent gauges and external metrics. Such a chain has an unusually short description, so this is a representation example, not a timing comparison against a dense algorithm.

Tree ranks, local gauges and symmetry transfer have a long history. See [Ye and Lim, Theorem 8.8](https://arxiv.org/pdf/1801.02662), [Shi, Duan and Vidal](https://arxiv.org/abs/quant-ph/0511070), [Singh and Vidal](https://arxiv.org/abs/1307.1522) and [Molnar et al.](https://arxiv.org/abs/1804.04964). The local linear system and its application here are direct derivations. Priority is open.

### Numerical separation

Use Frobenius norms on the blocks of the expanded external system. For a perturbation $E$ of $T$ and a unit tuple, summing $\|(X_i^{(i)}-X_1^{(1)})E\|_F^2$ gives an upper bound $2(d-1)\|E\|_F^2$. Hence a least singular value on $\iota^\perp$ larger than $\sqrt{2(d-1)}\,\|E\|_F$ certifies absence of a split throughout the ball, in those same dimensions. For the local system compare the least singular value on $\iota^\perp$ with the operator norm of the perturbation of the local constraint matrix. The comparison certifies the global conclusion only while the hypotheses of the tree composition theorem hold. In particular, preserve full row rank at every one-leg unfolding of every core. A sufficient check is to keep each core perturbation in Frobenius norm strictly below the smallest singular value of each such unfolding of that core. The nonzero singular values of the local system can change with the internal gauges. Small values alone do not establish an exact split.

**What goes wrong at a rank drop?** Join two cores along a bond of dimension three. Each has two binary exterior ports. Write $E_{ij}=e_i e_j^\top$. In order along the bond, take the slices

$$
A(t)=(E_{00},E_{11},tE_{01}),\qquad B=(E_{00},E_{11},E_{01}).
$$

The two exterior actions on $B$ must agree on every slice. The first two slices force matching diagonal matrices. The third forces the two diagonal entries to agree. The three slices of $B$ are independent, so the bond action is the same scalar times the identity. On $A(t)$ the first two slices now force both exterior actions to be that scalar too. The local nullity is one even at $t=0$.

For $t\ne0$ every one-leg unfolding has full row rank and the global tensor has one block. At zero the bond unfolding of $A(0)$ drops from rank three to rank two. The contraction becomes $e_0^{\otimes4}+e_1^{\otimes4}$, which has two blocks. The local constraint matrix varies continuously and its least singular value on the identity complement stays positive near zero. That local gap alone misses the split.

## 4. A spectrum for the editing question

In [Theorem 15.4](https://localsymmetry.github.io/hidden-information-book/ch15.html#which-facts-can-we-move-separately) the two groups of facts generate spans $U,V$ of changes in a measured vector. Take columns of $A,B$ to be example changes spanning the groups, scaled by square roots of nonnegative weights, keeping enough nonzero weights to span them. Put $X=AA^\top,Y=BB^\top$. With no rank or projection requirement, the measured error scatter for trying to pass the first changes and suppress the second is

$$
M\big((P-I)X(P-I)^\top+PYP^\top\big)M^\top.
$$

Its minimum in positive semidefinite order is $M\Omega M^\top$ where

$$
P_* = X(X+Y)^\dagger,\quad
\Omega=X-X(X+Y)^\dagger X.
$$

Complete the square. The excess is $M(P-P_*)(X+Y)(P-P_*)^\top M^\top$. Here $\Omega$ is the [Anderson–Duffin parallel sum](https://www.sciencedirect.com/science/article/pii/0022247X69902005) with range $U\cap V$. For a direct check, with $D=[A\ B]$ it equals $[A\ 0]\Pi_{\ker D}[A\ 0]^\top$. The image of $\ker D$ under $[A\ 0]$ is precisely the set of vectors $Aa=-Bb$. Thus the count of positive eigenvalues after measuring is exactly $\dim M(U\cap V)$. The eigenvalues weight the shared error directions by this intervention design. The minimizing linear map may be non-idempotent. With $X=Y=I$ it is $I/2$.

**Compatible group edits on a prescribed hierarchy.** With identity reader let $E=\sum U_i$ and $B_S=U_S\cap U_{S^c}$. For every cluster $S$ of a rooted tree on the factors there are projections $P_S$ with kernel $U_{S^c}$ on $E$ and range $L_S\subseteq U_S$. They attain minimum error dimension $\dim B_S$ and the least rank among its minimizers. They commute, nest on ancestor paths, and annihilate each other across disjoint branches.

Choose $L_S$ bottom up as a complement of $B_S$ in $U_S$ containing the private spaces of its children. If a sum of child vectors in $L_C$ belongs to $U_{S^c}$, then each child vector lies in $U_{C^c}$ by subtracting all the others. Hence every one is zero. This proves the necessary directness and allows the extension. Project along $U_{S^c}$. Nested ranges and reverse-nested kernels prove the claims. Simultaneous compatibility for arbitrary crossing clusters fails. With three distinct lines in the plane the three two-factor groups would require three distinct rank-one kernels, impossible for commuting projections on a two-dimensional space.

[boundary.py](boundary.py) constructs the optimal edit for a chosen split with identity reader and finds the finest linear partition over rational data. The cut function is standard subspace connectivity. See [Jeong, Kim and Oum](https://drops.dagstuhl.de/storage/00lipics/lipics-vol107-icalp2018/LIPIcs.ICALP.2018.80/LIPIcs.ICALP.2018.80.pdf). The edit criterion concerns a full Cartesian grid. If donor and recipient configurations are missing, those directions can be unobserved.
