# Which blocks survive a loop?

Take a real tensor with $d\ge3$ exposed indices, each on a finite Euclidean space. A block means a summand using its own perpendicular subspace **on every exposed index**. We want the finest split into such blocks. This is a question about common structure across all the exposed connections. It is different from computing tensor rank or disentangling named causes.

## A three-site failure

Use the same pair of matrix slices at three sites of a ring,

$$
A=\begin{pmatrix}1&1\\0&1\end{pmatrix},
\quad B=\begin{pmatrix}1&0\\-1&1\end{pmatrix},
\quad
T_{ijk}=\operatorname{tr}(M_i M_j M_k),\qquad M_0=A,\ M_1=B.
$$

Both slices are invertible and independent. Each local unfolding has full row rank. The two constant words have trace two. The six mixed words have trace zero by cyclicity and the identities $\operatorname{tr}(A^2 B)=\operatorname{tr}(AB^2)=0$. Thus the exterior tensor has exactly two blocks, $2e_0^{\otimes3}+2e_1^{\otimes3}$.

Can we apply the [local tree equations](Structure.md) unchanged? Any solution slides between exterior ports, so must act there by a common diagonal matrix with entries $x,y$. To slide even onto the left bond of one core requires $ZA=xA$ and $ZB=yB$, up to transpose convention. Invertibility forces $x=y$. By local full rank this scalar determines all actions. The unmodified local test counts **one** block. Even the length-two products $A^2,AB,BA,B^2$ span all two-by-two matrices. The complementary path matters.

### The discrepancy can be arbitrarily large

On a triangle with $b$ physical labels and bonds of dimension $b$, take two sites with slices $D_i=E_{ii}$. For any partition $\mathcal P$ of those labels, use a third site with

$$
C_i=E_{ii}+\sum_{j>i,\ j\text{ in the same part as }i} E_{ij}.
$$

All local one-leg unfoldings have full row rank. For the last core, the diagonal certifies physical independence and $\sum_i C_i$ is invertible. The output is always the same $b$-way copy tensor, since $\operatorname{tr}(D_iD_j C_k)=\mathbf1\{i=j=k\}$. The two copy sites force diagonal bond actions with the same entries $x_i$ throughout. The third site requires exactly $x_i=x_j$ within parts. Every partition can therefore be forced on the local test while the exterior has all $b$ blocks. These examples have nonnegative entries.

Conversely, under local **and global** full one-leg ranks on such a ring, the external restrictions of local solutions always form the functions constant on some partition of the finest blocks. They are a unital subalgebra of the exterior action algebra $\mathbb R^b$. Indeed common actions on any three-leg core commute on each leg by the three-leg calculation in [Structure](Structure.md), which uses no symmetry for the commutation step. Thus their products still respect transposes across bonds and symmetry on the exterior. Full local rank gives uniqueness from a single leg. Group the $b$ coordinates that agree on every member of this subalgebra. A generic linear combination separates the distinct groups, and polynomial interpolation gives every group indicator.

Global support needs checking. Replacing the last slices by $E_{i,\sigma(i)}$ retains local full rank for any permutation $\sigma$, but only its fixed points survive contraction. A derangement gives the zero tensor.

## A repair using only pairs

First remove unused directions by restricting each leg to the column space of its unfolding. Handle zero separately. Take any connected comparison graph $G$ on the exterior indices. This graph can be a path even if the network producing $T$ has many loops.

Let $F_{ij}$ be the unfolding with indices $i,j$ on the row side. Define the two-leg reduced Gram $G_{ij}=F_{ij}F_{ij}^{\top}$. Off-diagonal entries matter. For each edge impose the linear equations in symmetric matrices $X_i$,

$$
(X_i\otimes I-I\otimes X_j)G_{ij}=0.
$$

**Pair test.** These Grams determine the count and subspaces of the finest simultaneous orthogonal blocks. In particular, $d-1$ pairs forming a spanning tree suffice. No assumption on the internal graph or simplicity of the local spectra is needed.

**Proof.** The range of $F F^\top$ is the range of $F$ over the reals. Each equation says exactly that the two individual actions agree on the whole tensor. By connectedness all actions agree. By the [block-count argument](Structure.md), the symmetric solutions commute and simultaneously diagonalize. Their joint eigenspaces on each leg are the finest block subspaces and their dimension as a solution space is the block count. This recovers the spaces in the labelled coordinates. Recovering the contents of each block is a different task. For instance changing relative signs between copy blocks can leave all pair Grams unchanged.

For a quick computational shortcut define $L_G$ by stacking these linear equations, and let $\iota$ encode the common identity. Then

$$
\det(L_G^\top L_G+\iota\iota^\top)>0
\quad\Longleftrightarrow\quad
\text{there is one block}.
$$

Compute rank instead of a determinant in software. In exact arithmetic one can avoid choosing orthonormal bases for the supports. For a leg with $t_i$ unused dimensions, the action from support to its complement must vanish, since it equals an action elsewhere. Symmetry kills the reverse block as well. Subtract $\sum_i t_i(t_i+1)/2$ from the unrestricted nullity. The zero tensor is assigned zero blocks.

**Sparse elimination.** On each edge the relation between supported actions is a partial linear isomorphism. If two solutions have the same action on one end, their difference kills the tensor on the other end and hence vanishes there. Thus a root action propagates uniquely whenever it extends. One may propagate a basis of possible root actions through a spanning tree and impose remaining edge constraints on the root. Equivalently, on a path eliminate from left to right in a banded linear system. Bounded exterior dimensions give linear arithmetic in the size of the comparison graph **once the Grams are known**. The cost of obtaining Grams can dominate everything.

## A linear algorithm on a ring

For each site with slices $M^{(i)}_a$ define a transfer matrix

$$
D_i=\sum_a M^{(i)}_a\otimes M^{(i)}_a .
$$

Trace the cyclic product with $D_i,D_{i+1}$ replaced by $M^{(i)}_a\otimes M^{(i)}_c$ and $M^{(i+1)}_b\otimes M^{(i+1)}_d$. The result is $G_{i,i+1}[(a,b),(c,d)]$. Expand the sums to see two copies with every other physical label identified. All adjacent environments come from prefix and suffix products. No transfer matrix has to be invertible.

At fixed physical and internal dimensions this takes $O(d)$ arithmetic operations including the path solve. Rational bit lengths can grow. Neither this cost nor the contraction formula assumes a spatially local intervention in an actual decoder.

[ring.py](ring.py) uses integer contractions and rational elimination. It checks 65 cases against explicit arrays, including zero and rank-deficient examples. Two more tests use 100 binary sites each. A copy ring has two blocks. The shear ring above extended to 100 sites has one. Both skip the $2^{100}$ array.

## How to compose an entire arc

There is also a version which lets a segment carry a joint boundary. For a nonempty proper cyclic interval $I$, let $H_I$ be the span of its ordered matrix products and let $I^c$ denote its complementary interval. Form

$$
Q_I=H_I/\{a\in H_I:\operatorname{tr}(ac)=0\ \text{for every }c\in H_{I^c}\}.
$$

Two representatives become equal exactly when all available completions give the same response. The dimension is the rank of this trace pairing, hence the actual rank of the interval unfolding. It is at most the product of the two end-bond dimensions. Complementary quotients pair nondegenerately.

For adjacent intervals $I,J$ with proper union, multiplication descends to a surjection

$$
Q_I\otimes Q_J\longrightarrow Q_{I\cup J}.
$$

Indeed, if $a$ is discarded then $\operatorname{tr}((ab)c)=\operatorname{tr}(a(bc))=0$ for every remaining completion. Use cyclicity for a discarded $b$. Products span the target. Associativity follows from matrix multiplication. Close the final pair by the trace pairing. This is a quotient **relative to the available surroundings**. Allowing new completions may require retaining more directions.

A common exterior action descends uniquely to every $Q_I$. Apply it to one site inside the interval. The output class is independent of which site was chosen because all exterior actions agree after contraction against every completion. If the input class is zero, move the action onto a complementary site to see that its image still pairs to zero. This proves well-definedness even for linear relations among words. The induced actions intertwine the interval products in either argument and are adjoints across the closing pairing. Conversely those identities on a binary tree of merges let any leaf action slide to the same final scalar. This explains exactly why the two boundary bonds may have to be treated together.

**A short sufficient certificate.** If the circle splits into three nonempty arcs each spanning its full rectangular matrix space, only one exterior block is possible. The three quotient spaces are full since products of two full spaces span all compatible matrices. Write $U(A)B=AV(B)=W(AB)$ for the induced actions. With matrix units $A=E_{ij}$ and $B=E_{k\ell}$ the first equality forces $U(E_{ij})$ to be supported on row $i$, $V(E_{k\ell})$ on column $\ell$, and their matching coefficients to depend only on $j,k$. Thus $U(A)=AZ$ and $V(B)=ZB$ for one matrix $Z$. For $j\ne k$ the product $AB=0$ forces $Z_{jk}=0$. For $j=k$ the product is independent of $j$, so all diagonal entries coincide. All three actions are scalar, and the same holds on every supported exterior leg.

**Background.** [Riedel, Section III](https://arxiv.org/pdf/1310.4473) gives a graph construction when local spectra are nondegenerate. [Huang, Lu, Ye and Zhang](https://arxiv.org/abs/2110.07915) develop the multilinear center. For graph-dependent ranks see [Ye and Lim, Section 8](https://arxiv.org/pdf/1801.02662). For ring algorithms see [Mickelin and Karaman](https://arxiv.org/abs/1807.02513) and [Batselier](https://arxiv.org/abs/1811.03813). The transfer contraction is the familiar two-copy calculation. The specific examples, proofs and comparison with the tree test are presented for review without a priority claim.

[What a small spectral gap means](Stability.md) · [Back to the research programme](README.md)
