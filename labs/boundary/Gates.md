# Can a second operation protect the answer?

[Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#can-another-layer-protect-the-answer) · [Checks](check_gates.py) · [One layer](AttentionGain.md)

There are two different tests. Can a single gate introduce an interaction involving every bit? Can a circuit keep that interaction large enough to read after many operations? The second test rules out some striking answers to the first.

## 1. Which scalar gates escape a fixed degree?

For a continuous real function $\sigma$ on a nondegenerate interval, the coefficient of $x_{[n]}$ in $\sigma(b+h\sum_i x_i)$ is

$$
\Delta_h^n\sigma(b)=\sum_{j=0}^n(-1)^{n-j}\binom nj\sigma(b+jh).
$$

There is a choice with nonzero coefficient for **every** $n\ge1$ exactly when $\sigma$ is nonpolynomial on that interval. The choices may depend on $n$.

Here is the continuous one-dimensional version of the [Fréchet finite-difference criterion](https://www.sciencedirect.com/science/article/pii/S0022247X06012546). A polynomial of degree below $n$ has zero differences of order $n$. Conversely suppose all those differences vanish. For $n=1$ the function is constant. For $n\ge2$ interpolate on $n$ equally spaced points including the endpoints of a compact subinterval. On any equally spaced refinement containing those points the sampled sequence satisfies the zero-difference recurrence, so equals a polynomial of degree at most $n-1$ in the grid index, by interpolating the first $n$ values and propagating. The polynomial in the original variable is determined by the original $n$ points. The refinements are dense. Continuity proves agreement throughout the subinterval. Nested intervals exhaust the domain, giving one polynomial.

Thus a sigmoid, SiLU, exact GELU or an inverse square-root normalization coordinate can produce an exact target at width $n+1$ which takes width $2^n$ with linear decoding under both linear writes. The $n+1$ lower bound even for arbitrary decoding follows because a full term makes every bit essential. Any colliding pair differing at a bit could be written to every surrounding context, making that bit inessential. The vectors $\phi(0)$ and $\phi(e_i)-\phi(0)$ are then independent by the reset argument in [Writes](Writes.md).

This says little about a noise margin. On a fixed sampling interval of length $B$, an $L$-Lipschitz gate gives a top Walsh coefficient at most $L|h|/2\le LB/(2n)$ by pairing neighboring inputs. The coefficient can be much smaller.

## 2. Building a reusable two-input operation

Represent a bit by $+1$ or $-1$. Products give signed parity. In a routed binary tree there are $n-1$ pair computations and depth $\lceil\log_2 n\rceil$ with balanced splitting. Caching the children permits recomputation of just one path after a leaf edit. This uses nonlinear local updates to intermediates. It does not make them a linear write code. Equivalently, keep only the editable leaves and recompute the tree at readout.

For robustness take two inputs within $r$ of their intended signs. We want exact corner values and a neighborhood mapped back into itself even with bounded perturbation. Induction gives the same guarantee at every depth.

**Multiplication and gated units.** A bare product of $n$ values $1+r$ diverges from one. Instead form $z=uv$ and restore with $(3z-z^3)/2$. For $r=.05$ the product error is at most $e=2r+r^2=.1025$. Expanding at either sign bounds the restored error by $(1.5+e/2)e^2<.017$. An additional output error of $.02$ is harmless. This budget applies after a full pair block. For SiLU and exact GELU one has $\sigma(t)-\sigma(-t)=t$ by symmetry of the logistic or Gaussian CDF. Two gated channels $\sigma(u)v-\sigma(-u)v$ therefore give an exact product on all real inputs. See [Shazeer](https://arxiv.org/abs/2002.05202) for the architecture.

**Scalar activation without a multiplicative path.** Set $q=(u+v)/2$. The polynomial $p(q)=-1+4q^2-2q^4$ has the required signs at $0,\pm1$ and zero derivative at all three points. For $r=1/16$, the corner error is bounded by $2(2+r)^2r^2<.54r$ since $1-p=2(1-q^2)^2$ near $\pm1$ and $p+1=4q^2-2q^4$ near zero. Any continuous nonpolynomial activation on the real line, with biases, admits a finite shallow approximation on $[-1-r,1+r]$ by [Leshno, Lin, Pinkus and Schocken](https://www.sciencedirect.com/science/article/pii/S0893608005801315). Average the approximant at $q,-q$ to get $g$, then use

$$
-1+2\frac{g(q)-g(0)}{g(1)-g(0)}.
$$

As $g$ tends uniformly to $p$ this tends uniformly to $p$ and has exact corners. Choose final approximation error below $r/4$ and permit an additional output perturbation $r/8$. A polynomial activation of degree at least two recovers a quadratic by repeated first differences, hence $q^2$ by affine correction, and then $q^4$ by another squaring. The existence argument gives no small width guarantee for a particular nonpolynomial activation.

**RMS normalization.** With stabilizer $\xi\ge0$ and unit gain, feed $(1,\sqrt{15(1+2\xi)}\,q)$ to two-coordinate [RMSNorm](https://arxiv.org/abs/1910.07467) using the mean square plus $\xi$. Multiply the first coordinate by $\sqrt{(1+2\xi)/2}$ to get $h(q)=(1+15q^2)^{-1/2}$. The single normalized operation with affine output

$$
F(q)=-1+\frac83(1-h(q))
$$

has the exact corners. Its derivative has magnitude $40|q|/(1+15q^2)^{3/2}$. At $|q|\le.01$ this is at most $.4$. At $.99\le|q|\le1.01$ it is below $.7$. Thus $r=.01$ tolerates an additional output error $.002$ per block. The constant coordinate matters. A normalized pair with no scale reference need not distinguish different magnitudes.

On an open subset of $\mathbb R^2$, exact multiplication is a stronger demand. Any finite composition of affine maps, ordinary SiLU, exact GELU and RMSNorm with strictly positive stabilizers, including sums and concatenations, is real analytic and globally Lipschitz for fixed weights. The scalar derivatives are bounded, and the radial normalization has bounded Jacobian. Agreement with $uv$ on an open set would force agreement on all of $\mathbb R^2$ by analytic continuation, contradicting global Lipschitz continuity. This restriction excludes explicit products and attention.

## 3. Repeated attention at the same value and score scales

**Theorem E.** A routed circuit of fixed-query softmax heads with scores bounded in magnitude by $.525$ and values bounded by one computes parity exactly in the clean case. Independent additive errors up to $10^{-4}$ after every scalar head keep its output within $.01$ of the correct sign, at any tree depth. It uses $18(n-1)$ scalar head evaluations and at most $17\lceil\log_2 n\rceil$ sequential attention stages. The ratio of any two allowed weights is at most $e^{1.05}<3$.

**Construction.** Start with exact signs. At a pair, let $u,v$ each be within $.01$ of the respective clean sign. Set $a=1/2$, $A=\tanh a$, $d=(u-v)/2$. Two heads each see just these two children. Use scores $\pm a u,\pm a v$ with one common sign per head and values $u/1.05,v/1.05$. The exact head outputs satisfy

$$
h_\pm=\frac{(u+v)/2\ \pm\ d\tanh(ad)}{1.05},
\qquad y=1-\frac{1.05}{A}(h_+-h_-)=1-2d\tanh(ad)/A.
$$

At $d=0$ the answer is one. At $d=\pm1$ it is minus one. On $|d|\le1.01$ the derivative magnitude is at most $4a(1.01)/A$ using $|\tanh x|\le |x|$. Including the two head errors, the deviation from the intended sign is bounded by

$$
.01\,4a(1.01)/A + 2.10\cdot 10^{-4}/A < .045 .
$$

Then apply $y\mapsto g(y)=\tanh(ay)/A$ sixteen times. Each application uses two slots with scores $ay,-ay$, constant values $+1,-1$, and an exact division by the fixed $A$ after the head error. These slots are two local views of the same scalar. The clean map fixes both signs. On either radius-$.05$ interval the derivative is bounded by $a/(A\cosh^2(.95a))<.88$. Hence each step sends an error $e$ to at most $.88 e+10^{-4}/A$, preserving that interval. After sixteen steps the bound is at most

$$
.88^{16}(.045)+\frac{10^{-4}}{.12A}<.01.
$$

This establishes the induction and the score and value bounds. $\square$

At eight bits the tree needs 126 head evaluations and 51 sequential stages in this construction. A flat minimum-gain layer with a free constant uses the 128 even translates of [Theorem B](AttentionGain.md) as heads, each reading all eight positions, and admits an error of 4.224 with the same per-head output perturbation. The tree pays for fixed routing, repeated evaluation and local duplication. Both use exact affine mixing. They have different communication graphs and latencies. These counts are upper bounds for the tree, with no optimality claim.

**With changing queries.** A shorter construction uses query $u$, keys $+2v,-2v$ and values $+1,-1$, with output divided by $\tanh 2$. This realizes $\tanh(2uv)/\tanh 2$. For child errors at most $.1$, logit errors $.02$, value errors $.01$ and final normalized error $.01$, its signed output is between $(\tanh 1.6-.01)/\tanh 2-.01$ and $1.01/\tanh 2+.01$. Both lie in $[.9,1.1]$. This version permits larger logits, changing queries and two views of a child.

## 4. When depth is necessary

The next bound uses a related perturbation argument to [Hahn, Lemma 5](https://aclanthology.org/2020.tacl-1.11.pdf). Here the graph may be sparse, and we sum worst single-bit differences over all bits at a fixed site. For a state $u$ set

$$
I(u)=\sum_i\sup_{x,x'\text{ differing only at }i}\|u(x)-u(x')\|.
$$

Start with unary states of norm at most one, so $\max I\le2$. At each site the query comes from the old local state. A head reads a fixed list of $m$ old states, with scores bounded by $B$, values of norm at most one, and pairwise differences satisfying

$$
|\Delta s_j|\le L_q\|\Delta u_{\rm local}\|+L_k\|\Delta u_j\|,
\qquad \|\Delta v_j\|\le L_v\|\Delta u_j\|.
$$

For the local output map assume differences are bounded by $R$ times the local state difference plus a nonnegative weighted sum of the head differences with total weight at most $G$. Use fixed coefficients uniform over inputs at that site. A final scalar projection is included in the last stage, or has norm at most one.

Interpolate the two lists of scores and values linearly. Along that segment, the softmax weights satisfy $p_j\le e^{2B}/m$, and the head $H=\sum p_jv_j$ has derivative

$$
\sum_j p_j\big(\Delta v_j+(v_j-H)\Delta s_j\big).
$$

Use $\sum p_j=1$ for the local query term and the pointwise bound for all slot terms. Integrate, take each bit supremum and sum. The maximum $I$ grows per stage by at most

$$
C=R+G\big[2L_q+e^{2B}(L_v+2L_k)\big].
$$

If the final scalar at one site approximates parity uniformly within $\epsilon<1$, flipping any bit changes it by at least $2(1-\epsilon)$. Thus $C^L\ge n(1-\epsilon)$ after $L$ stages. At fixed constants with $C>1$ and fixed error below one, logarithmic depth is necessary. The routed tree realizes that order with bounded constants. A product of stage-specific bounds works too.

This does not lower-bound depth for arbitrary transformers. For instance, [Kozachinskiy, Steifer and Wałęga, Theorem 8](https://arxiv.org/pdf/2602.05896) give a four-layer construction in another regime. Constants growing with length, nonlocal readouts and input-dependent routing must be analyzed on their own terms.

## 5. Which routes can carry an edit through noise?

Assume communication between sites is exclusively through the heads above. All other maps are deterministic and local. Each head output may suffer any vector error of norm at most $\delta$ before local mixing. There is no Lipschitz restriction on that mixing. The following gives a sufficient test for an edit that can be hidden.

Start by marking the sites changed in the input. At every stage keep them marked. At an unmarked site and a head with $m$ visible slots, let $r$ count slots at marked sites, including repeats. For scores in $[-B,B]$ on both trajectories set

$$
p_{\max}(r,m)=\frac{r e^{2B}}{m-r+r e^{2B}} .
$$

Mark the receiving site in the next stage if **some** head has $p_{\max}>\delta$. Use only the previous marks to decide additions. For $r=0$ the bound is zero.

**Claim.** If the readout site stays unmarked, there are admissible perturbations on the two runs making their readouts identical. For two inputs of opposite parity, this rules out a robust parity predictor with uniform error below one.

**Proof.** Inductively arrange equality at all unmarked sites. At such a receiver the query agrees. All unmarked slots have identical scores and values, hence a common conditional mixture. The two masses $p,p'$ assigned to marked slots are bounded by $p_{\max}$. The two mixtures share at least $1-\max(p,p')$ of the common component. Since values have norm at most one, their distance is at most $2\max(p,p')$, also valid if all slots are marked. Whenever $p_{\max}\le\delta$, the midpoint of the outputs is within both permitted error balls. Choose it independently for each head at each site that will remain unmarked. The local states there stay identical. $\square$

**Dense special case.** One changed token, a separate readout and at most one visible copy of the changed token per head imply no spread at any depth if every such head has at least $m$ slots and $\delta\ge e^{2B}/(m-1+e^{2B})$. A short local neighborhood can avoid this obstruction. The test gives a necessary route for reliable communication. A mark alone never proves that the network uses it.

**Using one clean trace.** Keep the original trajectory exact. Suppose a bound $\gamma$ on each changed slot's logit increase is valid along the alternate trajectory at an unchanged receiver. If the clean mass on marked slots is $p$, their new mass is at most $p'=e^\gamma p/(1-p+e^\gamma p)$ for $\gamma\ge0$. The same argument permits forcing the alternate head all the way to the clean value when $2p'\le\delta$. Replace the midpoint test by this stricter test for a one-sided certificate. A clean attention map without a valid change bound cannot certify this. Alternatively actually run the edited trajectory and cancel only observed head differences of norm at most $\delta$. An unchanged readout then gives a concrete witness for that input pair and error model.

The checks in [check_gates.py](check_gates.py) cover the scalar budgets, corner identities and routing examples. None of these arguments identifies the mechanism used by a trained language model. For that, a useful next experiment changes one fact, preserves the others, and asks separately for the changed fact and every dependent answer.
