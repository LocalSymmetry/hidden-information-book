# When does a small gap certify a nearby split?

An exact block can disappear under a tiny perturbation. We want a question whose answer specifies how much tensor mass must be moved. Throughout, $T$ has Frobenius norm one, $d\ge3$ finite real Euclidean ports restricted to their supports, and a connected comparison graph on the ports. Give edges conductances $c_{ij}>0$ and vertices weights $\pi_i>0$ summing to one.

## A measurable gap

For a tuple of real symmetric actions $X_i$, write $X_iT$ for action on port $i$. Define

$$
E(X)=\sum_{\{i,j\}}c_{ij}\|X_iT-X_jT\|^2,\qquad
V(X)=\min_{s\in\mathbb R}\sum_i\pi_i\|X_iT-sT\|^2,\qquad
\lambda=\min_{V(X)>0}\frac{E(X)}{V(X)} .
$$

The quotient by common scalars is finite dimensional with positive definite denominator. This is a generalized eigenvalue problem. The cross term is $\operatorname{tr}((X_i\otimes X_j)G_{ij})$ with the two-port Gram of [Rings](Rings.md). One-port Grams suffice for the other terms. Use the original squared residuals, **not** the squared norm of an equation multiplied by its Gram. These have equal null spaces but different scales.

By the exact test, $\lambda=0$ exactly when a nontrivial common orthogonal split exists. Define two graph constants

$$
K=\max_{S}\sum_{i\in S,j\notin S} c_{ij},
\qquad
R=\max_{z\ \mathrm{nonconstant}}
\frac{(\max_i z_i-\min_i z_i)^2}{\sum_{\{i,j\}}c_{ij}(z_i-z_j)^2}.
$$

Here $K$ is maximum cut weight and $R$ the effective resistance diameter, in the variational convention displayed. Using total edge weight in place of $K$ is cheaper and weakens the lower bound. Any upper bound on $R$, including the maximum path resistance along a fixed spanning tree, is safe in the upper bound.

## A two-sided guarantee

For orthogonal projections $P_i$, let $a=\|(\bigotimes_i P_i)T\|^2$, $b=\|(\bigotimes_i(I-P_i))T\|^2$, and $\delta=1-a-b$. The sum of these two projected tensors is the closest tensor supported on those two blocks, with squared distance $\delta$. Let $\mu=\sum_i\pi_i\|P_iT\|^2$. Then $a\le\mu\le a+\delta$.

**Obstruction.** Every choice satisfies

$$
\delta\ \ge\ (\lambda/K)\mu(1-\mu).
$$

**Rounding.** Some choice has $0<\mu\le1/2$ and

$$
\delta\le (2\sqrt{R\lambda}+R\lambda)\,\mu .
$$

Whenever the coefficient on the right is below one, both retained tensors are nonzero. Their squared masses are at least $\mu-\delta$ and $1-\mu-\delta$. The estimate also works with the measured Rayleigh quotient of any nonconstant candidate in place of $\lambda$ for rounding. A trial quotient is an upper bound on the minimum and cannot be substituted into the obstruction.

**Proof.** Diagonalize the action on each port. Draw a tuple of coordinate labels with probability equal to the squared tensor entry in this product basis. Evaluate the corresponding real eigenvalues $z_i$ on that draw. The energy is the expected graph energy of $z$, and $V$ is the variance of the pooled eigenvalue after also drawing a port with law $\pi$. For projections the marks are bits. Only a mixed draw incurs energy and it costs at most $K$. Since $V=\mu(1-\mu)$ this proves the obstruction.

For the converse take a minimizing tuple and subtract a median of the pooled marks. Split into positive and negative parts. Their squared masses sum to at least $V$, while their energies sum to at most $E$ by the scalar inequality for two real numbers. Choose a nonnegative part $g$ with $M=\mathbb E\sum_i\pi_i g_i^2>0$ and $E(g)\le\lambda M$. Each threshold $t>0$ selects the spectral projections $g_i^2>t$. The pooled selected mass $\mu(t)$ is at most half. Layer lengths give

$$
\int_0^\infty \mu(t)\,dt=M,\qquad
\int_0^\infty \delta(t)\,dt
=\mathbb E(\max_i g_i^2-\min_i g_i^2).
$$

For each draw let $r=\max_i g_i-\min_i g_i$ and $m=\sum_i\pi_i g_i^2$. The range of the squares is at most $r^2+2r\sqrt m$. By definition of $R$, $\mathbb E r^2\le R E(g)$. Cauchy–Schwarz and averaging over thresholds give the claim. There are only finitely many distinct projections. This is a spectral sweep in the spirit of [Cheeger's inequality, Spielman Lecture 11](https://cs.yale.edu/homes/spielman/561/lect11-18.pdf). The event measured here is disagreement anywhere across one tensor entry.

**What must be contracted?** The gap needs only pair Grams. Computing the exact discarded mass for a particular threshold can require a further network contraction. On a bounded-width ring, insert the local projectors in the two-copy calculation. Alternatively sample $t$ from density $\mu(t)/M$ using only one-port data. The expected ratio $\delta/\mu$ is bounded by the same expression. This is an expectation, not a deterministic certificate for one draw. For any proposed split the pair-only bound $\delta\le E(P)/k$ is deterministic, where $k$ is the minimum nontrivial cut capacity. Every mixed draw costs at least $k$.

## If both pieces need appreciable mass

A small gap alone permits tiny sectors. For any $0<\eta<1/2$, the normalized tensor $\sqrt{1-\eta}\,e_0^{\otimes d}+\sqrt\eta\,e_1^{\otimes d}$ has zero gap. On every one-port unfolding it is just $\sqrt\eta$ from rank one. A tensor with two simultaneous orthogonal blocks of squared mass at least $m$ has distance at least $\sqrt m$ from rank one in every such unfolding, because removing the leading singular direction leaves at least one block's worth of squared mass. Thus a nearby balanced split cannot be inferred even after rotating all bases.

A usable additional hypothesis is an interval of real thresholds of length $\ell>0$ throughout which the pooled mass above the threshold lies in $[m,1-m]$. Use the original real marks, without squaring. Integrating mixed mass over this interval costs at most $\mathbb E(\max z_i-\min z_i)\le\sqrt{R E(X)}$. Some split therefore has

$$
\delta\le\sqrt{R E(X)}/\ell,\qquad
\min(a,b)\ge m-\sqrt{R E(X)}/\ell .
$$

One-port Grams and the actual eigenvalues give the interval. A broad interval and a low measured residual together certify a useful approximate split.

## The square root cannot be replaced uniformly by a higher power

Fix any connected graph and its positive weights. Choose vertices $u,v$ attaining resistance diameter and a potential $h$ between zero and one with $h_u=0,h_v=1$ and energy $1/R$. The extrema and scaling follow directly from the definition of $R$.

Take $2N-1$ equally weighted product-basis entries, $N\ge2$. The labels at $u,v$ are $(j,j)$ for $1\le j\le N$ and $(j,j+1)$ for $1\le j<N$. Give each remaining port a distinct label for each entry. Use tensor amplitudes $1/\sqrt{2N-1}$. These unfoldings have full single-port rank. On entry $(j,j+s)$ give port $i$ the mark $j+s h_i$. This is a valid one-port assignment even at the endpoints. Energy is less than $1/(2R)$ and the pooled variance is at least $(N^2-1)/24$ from the straight entries alone. Hence $R\lambda=O(N^{-2})$.

**Even rotating the projectors cannot remove the last mixed entry.** Assign $p_j$ to the $j$th diagonal entry of the projection on $u$ and $q_j$ to the one on $v$. The endpoint Gram is diagonal because a third port has distinct labels. Endpoint disagreement is contained in full disagreement, so the sum of $p+q-2pq$ along the path $q_1,p_1,q_2,p_2,\ldots,q_N,p_N$ is at most $(2N-1)\delta$.

Both lists have entries in $[0,1]$ with integer sums equal to their ranks. Both ranks are in $1,\ldots,N-1$ if both retained blocks have positive mass. Holding $q$ fixed, the sum of edge costs is affine in $p$. Put ones on the required number of smallest coefficients and zeros elsewhere. This cannot increase cost. Then do the same for $q$. The resulting binary labeling cuts at least one edge of a connected path. Therefore $\delta\ge 1/(2N-1)$ for **every** such rotated split.

Equality holds. Select the endpoint labels at most $k$ with $1\le k<N$, and on other ports select the entries whose initial index $j$ is at most $k$. Only $(k,k+1)$ is mixed. The two squared masses are $(2k-1)/(2N-1)$ and $(2N-2k-1)/(2N-1)$. Taking $k$ near $N/2$ balances them. For the rounded split at large $N$, both blocks survive and $\mu\le1/2$, so $2\sqrt{R\lambda}+R\lambda\ge 2/(2N-1)$. This proves the square-root order.

**A graph consequence.** More generally, encode edges of a weighted bipartite graph as endpoint labels and give a third port distinct edge labels. Use amplitudes equal to square roots of normalized edge weights. At fixed endpoint ranks the minimum endpoint disagreement over orthogonal projections equals the minimum cut weight over binary vertex selections of those two sizes. The same two affine minimizations prove it. If the minimizing cut has internal edges on both sides, assign the third labels to their common side whenever endpoints agree. This realizes the cut weight as total mixed mass with both blocks present. A continuous rotation buys no reduction in that setting.

**Limits.** This concerns Frobenius mass in declared metrics. A rare input may still experience a large error. A comparison graph is a chosen test, not the neural connectivity diagram. A near split need not be semantically meaningful. [Numerical checks](check_gap.py) illustrate the sweep and tiny-sector control.
