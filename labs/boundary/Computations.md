# Which determinant answers the question?

*Research companion to [What has to stay together?](Structure.md). Unless specified, all arrays are finite, real, and noiseless. Algorithms count arithmetic operations. Bounds for compact input depend on the representation. An explicit table of exponential size is never free.*

## 1. How much passes through a cut?

Across any bond separator of joint dimension $D$ write the unfolding as $F=LR^\top$. Dot the two sides with themselves to form the $D\times D$ Grams $G_L=L^\top L$ and $G_R=R^\top R$. Sylvester's determinant identity gives

$$\det(I+tFF^\top)=\det(I_D+tG_RG_L).$$

The positive eigenvalues of the small product are the squared nonzero singular values of the unfolding, with multiplicity. Its spectral polynomial's degree gives the exact rank. In finite precision prefer orthogonalization of the two factors and the SVD of their small interface. The nonsymmetric product can be poorly conditioned.

Consider a trivalent contraction tree grouping $N$ tensor sites, each with exterior dimension at most $p$. Let $D$ bound the product of bond dimensions crossing any tree edge. All directed Gram messages are available in two passes. At a junction group the original graph's bonds between the three pairs of regions into bundles of sizes $a,b,c$. For example, the outgoing message has entries

$$G_{12}[ij,i'j']=\sum_{h,h'}G_1[ih,i'h']G_2[jh,j'h'].$$

Here the free bundles have dimensions $a,b$ and the summed bundle has dimension $c$. Work is at most $(abc)^2=(ab)(bc)(ca)\le D^3$. With explicit local tables this gives $O(N(pD^2+D^3))$ work and $O(ND^2)$ message storage, including dense elimination for the ranks of the small products over the reals. The rank identity also follows by restricting $G_R$ to the range of $L^\top$ and using $\ker G_R=\ker R$. This bound is for the cuts of the chosen contraction tree. See [O'Gorman](https://arxiv.org/abs/1906.00013) on graph congestion and [Shi, Duan and Vidal](https://arxiv.org/abs/quant-ph/0511070) on tree canonicalization.

**A crossing cut can be hard even on a chain.** With binary encoded integers $a_i,b$, define the site matrices
$$A_i(x_i,y_i)=\mathbf1\{x_i=y_i\}\begin{pmatrix}1&a_i x_i\\0&1\end{pmatrix}.$$
Use the boundary row $(1,-b)$ and column $(0,1)^\top$. Every whole-site chain cut has rank at most two. The matrix with row $x$ and column $y$ is diagonal, with diagonal $\sum_i a_i x_i-b$. It is singular exactly when Subset Sum has a solution. Its nullity counts all subsets of the given sum. Thus singularity is NP-hard and computing that rank exactly is #P-hard under subtraction from $2^n$. This is a direct reduction on compact descriptions, not a hardness result for a supplied dense matrix. See [Faliszewski and Hemaspaandra](https://arxiv.org/pdf/0801.4585) on counting reductions and [Schuch et al.](https://arxiv.org/abs/quant-ph/0611050) on general tensor contractions.

### A small witness, even across an inconvenient cut

With a **multilinear oracle** on $d$ open legs, take $k$ independent product vectors on each side. Query $M_{ab}=x_a^\top F y_b$ in $k^2$ scalar calls. A nonzero determinant proves rank at least $k$. If rank is at least $k$, a nonzero minor can be selected by coordinate product probes. Hence the determinant polynomial in all local coordinates is nonzero, of total degree $kd$. Independent coordinates uniform in a finite set $S\subset\mathbb Q$ give a false negative probability at most $\min(1,kd/|S|)$ by the Schwartz–Zippel lemma. A zero result alone proves nothing.

If each random product vector has identity second moment and the probes are independent, then
$$
\mathbb E\det(M)^2=(k!)^2 [t^k]\det(I+tFF^\top).
$$
In the Cauchy–Binet expansion, the expectation of the product of two $k$-minors from the same probe matrix is $k!$ for identical row sets and zero otherwise. Expand both determinants and use independence across columns and identity second moment within each column. Apply this on both sides. The surviving sum of squared minors of $F$ is the stated coefficient. The variance can be large. This is an identity, not a sample guarantee.

Orthonormalize the selected spaces and first suppose the compressed entries are exact. Write $C=Q_X^\top FQ_Y$. Then $\sigma_j(C)\le\sigma_j(F)$, and the squared residual of that orthogonal compression is $\|F\|_F^2-\|C\|_F^2$. Add its square root to $\sigma_j(C)$ for an upper bound, with zero padding. The norm of the full tensor needs a separate calculation or upper bound. If $\|\widehat C-C\|_F\le\delta$, use $\max(0,\sigma_j(\widehat C)-\delta)$ as the lower bound. For the upper bound replace $\sigma_j(C)$ by $\sigma_j(\widehat C)+\delta$ and $\|C\|_F$ in the residual by $\max(0,\|\widehat C\|_F-\delta)$.

**Oracle warning.** Feeding a sum of embeddings into a nonlinear transformer does not in general evaluate the multilinear extension of a table of discrete runs. Establish that access separately or pay to evaluate the cells. With arbitrary unqueried cells a single changed value can invalidate a universal claim.

## 2. Is a family of controls capable of full rank?

Let $A(z)=\sum_{i=1}^p z_i A_i$. Existence of a scalar contraction of rank at least $k$ is equivalent over the reals to some $k$-minor being a nonzero polynomial. All such minors are homogeneous of degree $k$. Set $z_1=1$ and test the points $(1,\alpha)$ with $\alpha$ a nonnegative integer tuple of length $p-1$ and total at most $k$. These $\binom{k+p-1}{p-1}$ evaluations suffice. In the basis $\prod_i\binom{x_i}{\beta_i}$ the evaluation matrix is triangular with diagonal one when indices are ordered by total degree. Homogeneity recovers the original polynomial. One rank computation tests all the minors at a point.

Use the Cartesian product of the corresponding grids for independent multilinear controls. This can be large. Draw each coordinate independently and uniformly from a finite set $S$ of reals. For the linear pencil the probability of missing a fixed nonzero degree-$k$ minor is at most $k/|S|$. With $m$ multilinear controls the total degree can reach $mk$, giving the bound $\min(1,mk/|S|)$. Already the scalar product $uv$ vanishes on three of the four pairs in $\{0,1\}^2$. Replacing the legal product probes by their full linear span changes the problem. For example $uv^\top$ always has rank at most one, yet its linear span contains the identity. Replacing scalar controls by matrix controls also changes the problem. See [Ivanyos et al. on Edmonds' problems](https://arxiv.org/abs/1307.6429), [Ivanyos, Qiao and Subrahmanyam](https://arxiv.org/abs/1512.03531) and [Derksen and Makam](https://arxiv.org/abs/1606.06701).

**Sharp shortcut under a separability promise.** Suppose
$$A(u_1,\ldots,u_m)=P\,\operatorname{diag}_{a=1}^n\left(\prod_{j=1}^m \ell_{aj}(u_j)\right)Q$$
with $P,Q$ invertible and every linear form nonzero. Let $u_j$ have dimension $p_j$, and $D=\sum_j(p_j-1)$. Use $u_j(t)=(1,t,\ldots,t^{p_j-1})$ for the same $t$ in each mode. The determinant is a product of nonzero polynomials of total degree at most $nD$. Among any $nD+1$ distinct values at least one gives an invertible anchor. This is optimal for a **fixed nonadaptive list**. For any list of at most $nD$ tests, assign each to a pair $(a,j)$ with at most $p_j-1$ assigned there. Each form can annihilate its assigned vectors without vanishing identically. Every test fails. This extends the moment-curve hitting idea in [Koiran and Skomra](https://arxiv.org/abs/1912.02021).

At an anchor, replacing one control at a time by a basis complement takes $D$ more evaluations. Right normalization by the anchor inverse gives simultaneous conjugates of diagonal matrices of ratios. Their joint eigenspaces separate distinct signatures. Since the anchor and complements span each space, those ratios determine the normalized forms. Reconstruct the predictions at mixed probes and test them. Without the promise, $xz-y^2$ vanishes along $(1,t,t^2)$ despite being a nonzero determinant.

**The polynomial can miss coupling.** The diagonal pencil $\operatorname{diag}(x,y,z)$ and its sum with $zE_{12}$ both have determinant $xyz$. Their real tensor ranks are three and four. In the second case the slice at $(1,1,1)$ is $I+E_{12}$. A three-term rank-one expression with this invertible slice would have invertible left and right factors, hence commuting right-normalized slices. But $E_{11}-E_{12}$ and $E_{22}$ have commutator $-E_{12}$. Four displayed terms suffice. See [Koiran](https://arxiv.org/abs/2006.02374).

## 3. What if we have only three binary legs?

For the chapter's example $T_\pm=e_{000}+2e_{011}+3e_{101}\pm6e_{110}$, each cut's two integral Smith factors are the same for both signs. In bit order they are $(1,3),(1,2),(1,1)$, by the gcds of entries and two-minors. Yet the real and rational tensor ranks differ. In the following decomposition the coefficients of the three single indices must multiply pairwise to $6,3,2$. With the first index most significant,
$$
T_+=\tfrac12\sum_{s=\pm1}(e_0+3s e_1)\otimes(e_0+2s e_1)\otimes(e_0+s e_1).
$$
For $T_-$ subtract $12e_{110}$ to obtain an upper bound of three terms. A two-term expression would force the two-dimensional first-mode slice space to contain a nonzero rank-one matrix. Its determinant $2x^2+18y^2$ rules that out over the reals. The argument depends on the field.

**A cycle obstruction.** The tensor $M=\sum_{i,j,k\in\{0,1\}}e_{ij}\otimes e_{jk}\otimes e_{ki}$ is a triangle with bond two and physical dimension four. The tensor $D=\sum_{\ell=1}^4 e_\ell\otimes e_\ell\otimes H e_\ell$ with $H$ two diagonal copies of the unnormalized two-by-two Hadamard matrix has the same three mode Grams $2I_4$. A triangle representation of $D$ at bond two would be obtained by applying three four-by-four maps to $M$. They would be invertible by the mode ranks. Yet contracting the first leg of $M$ against a matrix $X$ gives, up to permutations, two copies of $X$, with even rank. The tensor $D$ admits a rank-one slice by picking one coordinate. This contradiction explains why local bond capacities alone cannot certify a cycle. Compare [Landsberg, Qi and Ye](https://arxiv.org/abs/1105.4449).

## 4. What if a message has to be a real-world symbol?

Let $M_{x,(j,y)}$ be a table of answer probabilities, with each question block summing to one. A finite message is a factorization $M=H[R_1\ \cdots\ R_m]$ with every factor row stochastic. Its minimal width is the fewest points of the product of answer simplices whose convex hull contains the rows. This follows immediately by reading each row of $H$ as mixture weights. Compare the established models of [Harrigan, Rudolph and Aaronson](https://arxiv.org/abs/0709.1149).

Take all eight three-bit strings as inputs and ask for any of the three bits. Ordinary rank is four, since the columns span the constant and the bits. Nonnegative rank is six, the cube slack-matrix result of [Fiorini et al.](https://arxiv.org/abs/1111.0444). Stochastic width is eight, because the rows are distinct vertices of a cube. Even with each bit error less than $1/6$, each input has some message with total error on its three bits below $1/2$. Its three majority bits must equal that input. Eight different messages are necessary.

If ordinary and nonnegative ranks agree, the third width agrees as well. In a minimal nonnegative factorization the left factor then has full column rank. All reader blocks must have the same vector of row sums because they send the left factor to the all-ones column. Absorb that positive vector into the left factor and divide the right rows. Drop unused zero rows first.

### A sparse test for stable meaning

Let a bipartite graph record tested pairs of encoders $H_i$ and readers $R_j$, with the same $n$ labels and exactly $n$ symbols. Assume every diagonal entry of $H_iR_j$ on a tested edge is at least $1-e_{ij}>1/2$. Assume the factors really are shared across the named contexts.

**Connectedness fixes one common permutation.** In a reader every column must have a row giving that answer probability above one half. These rows are distinct and exhaust the $n$ symbols. For a given encoder, interpolate linearly between any two successful readers. Success stays above one half, and the row assignment is locally constant by strict inequalities. It must agree at the endpoints. This propagates across a connected graph.

**Sharp bound for a missing pair $(i,j)$, $n\ge2$.** Let $b_\ell$ be the smallest tested error bound incident to reader $\ell$ and $u_i=\min_{\ell\sim i} e_{i\ell}/(1-b_\ell)$. Then each diagonal entry of the untested product is at least $(1-u_i)(1-b_j)$. Indeed in the common labelling the diagonal of $R_\ell$ is at least $1-b_\ell$, so every off-target row gives the desired answer at most $b_\ell$. This forces $H_i(s,s)\ge1-u_i$. Multiply the two correct-path probabilities.

For equality use identities everywhere except the following rows. Set encoder $i$ row one to $(1-u_i,u_i)$ on the first two symbols. At each neighboring reader $\ell$, replace row two by $(b_\ell,1-b_\ell)$. At reader $j$ replace row one by $(1-b_j,b_j)$. Every edge bound holds. The missing product's first diagonal attains the bound. Uniform $e$ therefore gives $1-2e$ independent of path length. This is a worst case under upper bounds.

One spare symbol breaks the square conclusion. Two encoders for two labels use states $(1,2)$ and $(3,2)$ respectively. Reader one decodes the three symbols as $(1,2,1)$, reader two as $(2,2,1)$. Three pairings are perfect and one fails on label one. Background includes [Ding and Rhee](https://doi.org/10.35834/mjms/1404997113) on exact stochastic inverses and [Zhao, Hu and Risteski](https://proceedings.mlr.press/v119/zhao20b.html) on transfer along translation graphs. These tests cannot certify a model with hidden bypasses.
