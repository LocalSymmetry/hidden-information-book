# Composition when paths overlap

*Hidden Information · Technical companion to Chapter 15 · 20 December 2026*

[The task that forces both branches](Overlap.md) · [Interactive lab](https://localsymmetry.github.io/hidden-information-book/labs/overlap.html) · [Runnable checks](check_overlap.py)

A tree has a simplifying property. Two disjoint branches can be varied independently. In a directed acyclic graph, one computed value can reach two readers. If we pretend the readers can receive arbitrary independent copies, we may count states the computation cannot reach. If we minimize their messages separately, the two designs may ask one writer to do incompatible things.

We give three precise ways to handle this. The first keeps the local wiring and solves a simultaneous factorization problem. The second optimizes the entire state crossing each cut with free communication inside a stage. The third gives a path test for routing under limited gain. Section 4 returns to noise when a random value is reused.

## 1. One writer, several readers

Let a finite input space be a full product over named variables. For a variable set $S$, write $\mathcal A_S$ for its real scalar functions. Every node $v$ has a width limit $d_v$ and depends on a source set $S_v$. For each edge $e=u\to v$ the reader gets up to $r_e$ linear combinations of the writer's coordinates. An interior node applies an arbitrary multilinear map of its incoming vectors, with one argument per edge. Local required outputs are linear reads at their indicated nodes. Source nodes can emit any basis in a given available feature space, subject to their width. If a constant or independent bypass is needed it must be supplied explicitly.

For an interior node define the map

$$
\mu_v:\bigotimes_{e=u\to v}\mathcal A_{S_u}\longrightarrow \mathcal A_{S_v},
\qquad
(\mu_v\bigotimes_e f_e)(x)=\prod_e f_e(x_{S_u}) .
$$

Repeated inputs are evaluated at the same setting. Thus when a variable appears twice, only the diagonal of the two formal copies is observed.

### Theorem 1. An exact backward rule for the given graph

Visit nodes in reverse topological order.

1. Form $D_v$ as the sum of the subspace spanned by the required local outputs and the subspaces $D_e$ already requested by its outgoing edges.
2. At an interior node choose a **single linear lift** $L_v:D_v\to\bigotimes_{e=u\to v}\mathcal A_{S_u}$ with $\mu_v L_v(f)=f$ for all $f\in D_v$.
3. For each incoming edge $e$, set $D_e$ to the span of all contractions of $L_v(D_v)$ against arbitrary linear functionals on the other factors. This is its minimal required space in that argument.

A realization exists exactly when choices can be made with $\dim D_v\le d_v$, $\dim D_e\le r_e$ and each source demand contained in its available feature space.

**Proof.** In an actual realization each requested function is a linear combination of emitted functions. Choose such expressions for a basis. Expanding through one multilinear map gives a lift into the tensor product of the actual incoming function spaces. Its contractions demand only functions that these edges carry. Reverse induction proves necessity.

Conversely let each node emit a basis of $D_v$. Its outgoing edges can read the requested bases by linear combinations. Each lifted tensor belongs to the tensor product of its argument supports, as seen by expanding in bases extending those supports. Use its coefficients for the multilinear merge. Applying $\mu_v$ evaluates every repeated input consistently, giving the required basis functions. Forward induction proves sufficiency. $\square$

For disjoint inputs the lift is unique. We recover the classical minimal tensor spaces of [Falcó, Hackbusch and Nouy](https://arxiv.org/abs/1810.01262). With shared variables the free choices differ by elements of $\ker\mu_v$. This is a feasibility criterion, not a promise of an efficient general solver. [Peng, Gray and Chan](https://arxiv.org/abs/2209.07410) use copy tensors for repeated variables in arithmetic circuits. For arbitrary finite-alphabet encoders there is a related exact language of partitions and common refinements in [Gadouleau](https://arxiv.org/abs/1209.6558). See also [Appuswamy et al.](https://arxiv.org/abs/0912.2820) and the [counterexamples and corrections of Huang et al.](https://arxiv.org/abs/1501.01084) on general network cuts.

### A shortcut and its failure

Suppose two writers see $(a,b)$ and $(a,c)$ and feed one fixed bilinear reader. For a scalar answer the least width on each side is $\max_a\operatorname{rank} T(a,\cdot,\cdot)$. Each slice must factor through both writers, and padding per-slice rank factorizations makes a single dot product sufficient. This assumes arbitrary writer tables.

Two outputs impose a common reader. Take $a=0,1$ and two settings each for $b,c$, with slice matrices

$$
T_1^a=I_2,\qquad T_2^a=\operatorname{diag}(1,2+a).
$$

Both local ranks are two. Widths $(2,2)$ would give $T_i^a=U_a G_i V_a^\top$. Since $T_1^a$ is invertible, $T_2^a(T_1^a)^{-1}$ must be similar to $G_2 G_1^{-1}$. Its traces are 3 and 4. This single scalar rules the design out. Widths $(2,3)$ work with $U_a=I$, $V_a^\top$ given by the two identity rows followed by $(0,a)$, $G_1=[I\ 0]$ and $G_2=[\operatorname{diag}(1,2)\ e_2]$.

## 2. How many coordinates across a cut?

A moving cut of a computation must retain every unfinished input, skip and shared value still needed later. Fanout can be represented by one stored vector if its later readers can all access it. A separate physical copy consumes separate storage. We now allow arbitrary recomputation **from the entire live state** at each stage. This relaxation gives lower bounds for a fixed graph. Sufficiency here concerns the serial state model.

A real payload $x\in\mathbb R^m$ arrives once. Finite controls $c_1,\ldots,c_L$ arrive in order, selecting the stage maps. Every word is allowed. The desired output is $M_c x$ for each word. The state is the only communication across a cut. For prefix $p$ set

$$
A_p x=(M_{ps}x)_{s\ \mathrm{remaining}},\qquad
S_p=\operatorname{im} A_p,\qquad
r_t=\max_{|p|=t}\dim S_p,\qquad
R_t=\dim\sum_{|p|=t} S_p .
$$

All suffixes have the same indexing for each prefix of a given length. A state must determine the whole tuple of possible future answers, because every remaining word can be tried on that state. Advancing by letter $a$ amounts to taking the subtuple of futures beginning with $a$. This is the composition rule. It is associative because successive restrictions give restriction by the concatenated word.

### Theorem 2. Exact finite-control widths

Assume a common zero state for zero payload at each cut, independently of controls. With continuous maps, the simultaneous minimum at every intermediate cut is

$$
w_t=r_t+{\bf1}\{R_t>r_t\}.
$$

With differentiable maps at the common zero states, the simultaneous minimum is $R_t$. Both are **exact real-coordinate** statements. One scalar can carry any one of finitely many labels at unlimited precision.

**Continuous lower bound.** Choose a prefix of largest rank $r$ and a right inverse of its task map on $S_p$. The encoding of this subspace has a left inverse given by the simultaneous future decoder. A continuous injection needs at least $r$ coordinates by invariance of domain. At equality its image contains an open neighborhood of zero. Decoding every code there gives a point of $S_p$. Every other prefix encodes small enough payloads in that neighborhood by continuity and the common zero condition. Linearity of the target maps then forces all $S_q\subseteq S_p$. This requires $R=r$. The all-zero task needs no coordinates.

On all of $\mathbb R^m$ with continuous decoders the same lower bound holds without common zero. In width $r$ the largest slice's encoding $f:S_p\to\mathbb R^r$ has a continuous left inverse $g$ given by the future decoder followed by projection to $S_p$. The image of $f$ is open by invariance of domain and closed as the fixed set of $fg$. Hence it is the whole space. On a bounded domain without common zero one can use disjoint code regions, so this argument cannot simply be transferred.

**Continuous construction.** If $R=r$, choose one largest prefix at this level. Its subspace contains every possible future profile. Store the profile in that common basis, forget earlier labels and use the chosen prefix as a representative. If $R>r$, represent a profile in its current prefix subspace by $r$ padded basis coordinates $v$ and one number

$$
l=\lambda_p\|v\|_\infty
$$

with distinct integer labels. When the next control arrives, restrict the profile. The representative prefix extended by the new letter is valid because restriction maps $S_p$ onto $S_{pa}$. At the next common-basis stage reset the representative again. The zero profile needs no label.

For continuity we must define a stage on all codes. For each candidate label let $f_p(v)$ be the next encoding computed as if that label were correct, ignoring unused coordinates. For a fixed new control these maps are positively homogeneous and piecewise linear. Let $\delta_p=|l-\lambda_p\|v\|_\infty|$. In each output coordinate use

$$
\sum_p \left([f_p(v)-K\delta_p]_+-[-f_p(v)-K\delta_p]_+\right)
$$

where $K$ bounds all component magnitudes on the unit cube. On a valid code every wrong candidate vanishes and the right candidate is unchanged. The formula is continuous everywhere and can be implemented by finite ReLU operations for each externally selected control. At an unlabelled source stage just compute the first code directly. An externally switched family of maps has more freedom than a single globally Lipschitz map fed a concatenated control token and an unbounded payload.

**Differentiable lower bound and construction.** The derivative of the simultaneous decoder at the common zero state has an image containing every $S_p$ by the chain rule. Conversely, represent the future profile in a basis of their sum. Each restriction is linear between successive sums, so all $R_t$ suffice together. These dimensions are precisely the appropriate unfolding ranks. This is the finite-horizon realization construction behind [tensor trains](https://doi.org/10.1137/090752286) and [linear switched systems](https://arxiv.org/abs/1103.1343). $\square$

**Example.** Write a scalar $x$ at one of $n\ge2$ addresses. Later query any address, returning $x$ on a match and zero otherwise. The possible future profiles are the lines $x e_i$. Each has rank one. The common-zero continuous minimum is two, while differentiability at the common zero raises it to $n$. For two coordinates store $(x,i|x|)$. The sharp distinction concerns the task near the origin.

**Error metric matters.** In the common-zero smooth model, a relative error bound $\|\widehat F_c(x)-M_c x\|\le \varepsilon\|x\|$ near zero implies the linearized switched system has operator error at most $\varepsilon$ for every word. Conversely linear systems are allowed. Thus the best local relative error is exactly the best simultaneous linear realization error at the given widths. But for absolute error one may approximate every ReLU in the continuous construction by the smooth zero-preserving function $\tau\log(1+\exp(s/\tau))-\tau\log2$. Its uniform error is at most $\tau\log2$. A fixed finite composition of Lipschitz operations propagates a uniform $O(\tau)$ error. The construction does not offer bounded curvature as $\tau$ goes to zero.

### What prevents an interaction from hiding across a tight cut?

Suppose $F(x,a,b)$ is continuous in a real register $x\in\mathbb R^d$ and factors as $D_b(E_a(x))$ through exactly $d$ coordinates with continuous maps. Assume neutral controls give $F(x,0,0)=x$. The preceding open-and-closed argument gives $E_0D_0=I$ on the entire state. Insert this identity at the cut to obtain the task-only condition

$$
F(x,a,b)=F(F(x,a,0),0,b).
$$

Conversely this identity yields a width-$d$ factorization. For $F(x,a,b)=x+ab\,u$ with nonzero fixed $u$, both single changes are invisible, yet their combination violates this law. An extra coordinate storing $a$ suffices. Any path around the cut must be included in its dimension. This explains why looking only at single edits can miss a required piece of memory.

## 3. When do overlapping routes have to separate?

Each layer can mix earlier slots with a nonnegative row-stochastic matrix $A_l$ depending on a fixed request. The requested output is a permutation of $n$ arbitrary scalar payloads. Put $C_l=A_l\cdots A_1$ and $C_0=I$. Suppose each output $i$ places mass at least $1-\delta$ on its requested input $p(i)$, with $0\le\delta<1/2$. This is exactly the condition of worst-case error at most $2\delta$ over the unit cube in the maximum norm.

### Theorem 3. A heavy route independent of depth

If all stages have width $n$, there are bijections $j_l$ with $j_0(i)=p(i)$ and $j_L(i)=i$ such that, for every output,

$$
\prod_{l=1}^L A_l[j_l(i),j_{l-1}(i)]\ge
\frac{1-2\delta}{1-\delta}.
$$

At each stage these routes use different slots. At high accuracy one path for each request carries nearly all its mass, even though a dense product permits exponentially many paths.

**Proof.** A stochastic suffix cannot increase the largest entry of a column. Thus $u_l(i)=\max_j C_l[j,p(i)]\ge1-\delta$. Different requested inputs have different maximizing rows since two entries above one half cannot share a row. These rows exhaust all $n$ slots, so every other row has mass at most $\delta$ on this input. If the indicated edge has weight $a_l$, averaging gives

$$
u_l(i)-\delta\le a_l(u_{l-1}(i)-\delta).
$$

Multiply the ratios, using $u_0=1$ and $u_L\ge1-\delta$. $\square$

Equality is possible with $a=(1-2\delta)/(1-\delta)$ and

$$
A_1=\begin{pmatrix}1&0\\ \delta&1-\delta\end{pmatrix},\qquad
A_2=\begin{pmatrix}a&1-a\\0&1\end{pmatrix}.
$$

The same calculation applies to nonnegative row-substochastic matrices. For nonlinear layers satisfying
$\|F_l(u)_a-F_l(v)_a\|\le\sum_b A_l[a,b]\|u_b-v_b\|$ with row sums at most one, terminal uniform error $\varepsilon$ on unit-ball payloads implies this mass condition for $\delta=\varepsilon$ by varying only the requested input between opposite unit vectors. In this case the conclusion concerns **sensitivity bounds**, not necessarily the coefficients actually used. Signed scalar linear maps with maximum absolute row sum at most one can use $A_l=|W_l|$.

### What does extra width buy?

Let widths $w_l$ vary. For each label $i$ count the slots $k_{li}$ at layer $l$ whose prefix puts mass strictly above half on $p(i)$. They are disjoint across labels and each label has at least one. Starting from output $i$, choose predecessor edges with probabilities given by the rows. On first leaving the indicated slots the conditional probability of reaching the wrong input is at least half, since the prefix from that slot is known. Thus the probability of ever leaving is at most $2\delta$.

There are at most $\prod_{0<l<L} k_{li}$ paths staying inside these slots. If $h_i$ is the heaviest path from the requested input to output $i$, this proves

$$
\sum_i\log_2\frac{1-2\delta}{h_i}
\le\sum_{0<l<L}\sum_i\log_2 k_{li}
\le\sum_{0<l<L}(w_l-n).
$$

With zero error one extra slot at an intermediate stage can attain equality. Duplicate one source, then average both copies equally. Repeating this construction keeps the function exact while making the largest individual path arbitrarily small. A test for a single dominant path is therefore a test of resources as well as behavior.

### Nonlinear coordinates without routing matrices

Suppose an encoder and decoder map the $n$-cube into itself, both nonexpansive for the maximum norm, and $\|D(E(x))-x\|_\infty\le\varepsilon<1/2$ everywhere. Then a signed coordinate permutation $Q$ satisfies

$$
\sup_x\|E(x)-Qx\|_\infty\le2\varepsilon .
$$

The same conclusion holds at every width-$n$ cut of such a stack recovering a permutation, after undoing that permutation in the decoder.

**Proof.** The encoded distance of inputs two apart is at least $2-2\varepsilon>1$. In a closed orthant of the cube the diameter is one. Each of the $2^n$ corners must therefore encode into its own orthant, and no encoded corner is on an orthant boundary. Along the edge between adjacent corners, every other corner remains two away. The continuous image of that edge can meet only the two corresponding closed orthants. If their sign vectors differed in two or more coordinates, crossing would meet at least one other closed orthant. Thus the corner permutation preserves adjacency. Cube graph automorphisms are signed coordinate permutations. Indeed, fix one corner and permute its neighbors into place. Distances to that corner and its neighbors determine every corner.

Undo this permutation. At $x_i=1$, every opposite-face corner is distance two away. Its encoded orthant is forbidden, forcing $E_i(x)>0$. Choose such a corner with the other encoded signs matching those of $E(x)$. Only coordinate $i$ can then witness distance above one, so $E_i(x)\ge1-2\varepsilon$. The opposite face gives the reverse bound. Compare any interior point to its two face projections using nonexpansion to conclude. $\square$

The constant is sharp in dimension two. Put $u=\operatorname{clip}(x,-2+2\varepsilon-y,2-2\varepsilon-y)$, $E(x,y)=(u,y)$ and $D(u,y)=(\operatorname{clip}((u+y)/2,u-\varepsilon,u+\varepsilon),y)$. Here clipping confines its first argument to the closed interval given by the other two. Minima and maxima preserve nonexpansion. Off the clipped regions the first answer is within $\varepsilon$ of $x$. On the upper and lower clipped regions the answer is respectively $1-\varepsilon$ and $-1+\varepsilon$. The first encoding coordinate shifts by $2\varepsilon$ at the two equal-sign corners. Any other signed permutation has at least that much error at some corner. At $\varepsilon=1/2$, the nonexpansive matrix with rows $(1,1)/2$ and $(1,-1)/2$ used twice gives half the identity, with no unique preferred labeling.

If two contexts share the same decoder and both recover the same coordinates, their corner labels must agree. Otherwise two different target corners would use one common encoded orthant. The same proof works for a fixed context of unused inputs. One may apply this test to §4 of [the other note](Overlap.md) only if the **joint decoder of the required tuple** and its encoder obey the specified cube bounds. Exact recovery alone permits dense mixing. With Euclidean norm, for instance, an orthogonal change of coordinates followed by its inverse is nonexpansive in both directions.

## 4. When the same random variable enters more than once

The tree noise formula uses independent disturbances that enter each term at most once. In a graph, copying $1+\xi$ into both factors of a product gives $(1+\xi)^2$. For centered symmetric noise of variance $z$, the mean shift from one is $z$ and the squared error is $4z+\mathbb E\xi^4$. Replacing the copy by an independent draw gives error $2z+z^2$ and no bias. The covariance alone cannot distinguish the fourth moments of a random sign and a Gaussian of the same variance.

For a finite polynomial circuit we can still compute an exact rule when the required moments exist. Move the cut one step at a time. Introduce each independent random primitive once and retain whatever is needed to use the very same draw later. Carry the clean target unchanged when measuring error. Starting from the desired output, substitute backward and include all monomials of the live state required by that substitution, including constants. This yields finite vectors $\phi_i$ with

$$
\phi_i=L_i(\xi_i)\phi_{i-1},\qquad Y-T=H\phi_m .
$$

Deterministic steps have constant $L_i$. The initial data can be included in $\phi_0$. Independence of the fresh primitive gives

$$
V_i=\mathbb E[L_i V_{i-1}L_i^\top],\quad
G_{i-1}=\mathbb E[L_i^\top G_i L_i],\quad
V_0=\mathbb E[\phi_0\phi_0^\top],\quad G_m=H^\top H.
$$

At every cut the risk is $\operatorname{tr}(G_iV_i)$ by cyclicity of trace. Two lifted states give identical outputs almost surely under the same future draws exactly when their difference lies in $\ker G_i$. This follows by taking the expected squared difference. Restrict to the reachable span before drawing conclusions about minimal linear dimensions.

For an audit, project each entry of $L_i$ in the fresh primitive's $L^2$ space onto chosen modes including constants, giving $L_i=A_i+D_i$. Orthogonality kills the cross terms in the moment update. Define $V_0^A=V_0$ and propagate $V_i^A$ with $A_i$ only. The total squared contribution involving at least one discarded mode is

$$
\sum_{i=1}^m \mathbb E\left\|G_i^{1/2}D_i(V_{i-1}^A)^{1/2}\right\|_F^2 .
$$

Indeed telescope the difference between the full and retained moment recursions, grouping each contribution at the first discarded mode. This avoids double counting. Vanishing of all discarded contributions is also equivalent to every summand vanishing with the **full** $V_{i-1}$, since that version counts each nonnegative contribution once per discarded site. Projection onto constants may retain bias. The method can be exponential in the number and degree of the monomials required at a cut. It supplies an exact calculation for finite polynomial graphs, without claiming a small representation of a general Transformer.

## Boundaries and tests

The general finite-graph criterion, simultaneous continuous width formula, quantitative routing bounds and the particular applications of standard moment methods are proposed here without a historical priority claim. The three models impose different constraints on local access, conditioning and noise. A feasible unrestricted serial state need not be feasible on a prescribed sparse graph.

[Run the shared checks](check_overlap.py) to compare candidate realizations, the trace obstruction, the rank and cone constructions on switched tables, the sharp routing example and a spare-coordinate control. These checks illustrate the theorems. The arguments for all dimensions are mathematical proofs.
