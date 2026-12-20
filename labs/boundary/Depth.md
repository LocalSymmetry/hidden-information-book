# The price of multiplying later

[Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#how-much-does-multiplication-save) · [Covering bound in Lean](Width.lean) · [Finite checks](check_depth.py)

Take twelve bits. You may overwrite each bit with either value, repeatedly. Ask for the sign that changes whenever one bit changes. A linear answer needs 4,096 real coordinates if each overwrite is an exact linear operation on the code. One layer of binary products brings this down to 127, two to 29, three to 17 and four to 13. Where do those numbers come from?

## 1. All readable functions

Fix $n\ge1$. The $m$ stored coordinates of $\phi$ may be arbitrary real functions of the bits. For each write $i\gets b$ one fixed linear map takes $\phi(x)$ to $\phi(x^{i\gets b})$. A stored constant counts. The decoder is an arbitrary polynomial of total degree at most $d\ge1$, with free real coefficients. Work with a nonzero code and discard redundant coordinates.

Write $x_S=\prod_{i\in S} x_i$ including $x_\varnothing=1$. The [classification of linear writes](Writes.md) says that the span of the features has basis $\{x_S:S\in\mathcal D\}$ for a downward-closed family $\mathcal D$. Indeed, resetting a bit to zero projects onto the terms missing it. Its complement selects the terms containing it. Products of these projections isolate individual monomials. Writing ones then gives every subset. Conversely these monomials support every write by copying, zeroing or retaining coordinates.

**Composition law.** The space readable at degree $d$ has basis indexed by

$$
\mathcal U_d(\mathcal D)=\{S_1\cup\cdots\cup S_d:S_j\in\mathcal D\}.
$$

Products on bits take unions, so both inclusions follow by expansion. The empty set permits shorter products. For a list of output functions take the union of their multilinear supports. The exact minimum width is the least $|\mathcal D|$ with that support contained in $\mathcal U_d(\mathcal D)$. This reduces the question to a finite set problem even when there is no full interaction.

For example, a target with quadratic terms on all edges of a graph and no higher terms needs one coordinate per incident vertex plus the constant at degree two, assuming isolated vertices are absent from the target. At degree one, add one coordinate per edge.

## 2. A closed formula and all minimizers

**Theorem C.** If at least one target has nonzero coefficient of $x_{[n]}$, write $n=dq+r$ with $0\le r<d$. The minimum width is

$$
M(n,d)=1+(d-r)(2^q-1)+r(2^{q+1}-1).
$$

Up to change of basis, every minimum code stores the monomials in the separate parts of a partition with sizes $q,q+1$, counting the constant once. Empty parts are allowed. The same code supports **every** function of all the bits at degree $d$.

**Proof.** Some $d$ faces cover $[n]$. Assign each bit to one covering face, yielding disjoint blocks $B_j$ of sizes $b_j$. By downward closure all subsets of each $B_j$ must be stored. The only common subset of different blocks is the empty set. Therefore the cost is at least $1+\sum_j(2^{b_j}-1)$. Moving one item from a size $a$ to a size $b$ with $a\ge b+2$ reduces that sum by $2^{a-1}-2^b>0$. At equality the sizes are balanced and no additional face is available. Conversely, every monomial factors as $\prod_j x_{S\cap B_j}$, proving sufficiency. $\square$

The balanced construction is classical in the theory of generating the power set by unions. See [Frein, Lévêque and Sebő](https://pagesperso.g-scop.grenoble-inp.fr/~seboa/sebo_files/papers/combprobcomp08diversity.pdf) and [Ellis and Sudakov](https://people.math.ethz.ch/~sudakovb/disjoint-unions.pdf). Downward closure here comes from the writes. It makes one cover sufficient and removes the main difficulty of the unrestricted generator problem.

**Uniform error.** With $\chi(x)=(-1)^{|x|}$, the top Walsh coefficient $\mathbb E[f\chi]$ equals $(-1/2)^n$ times the full multilinear coefficient. Any approximation within strictly less than its absolute value retains a full term, by the triangle inequality. For signed parity the formula therefore holds for every uniform error below one. At error one the constant zero suffices. For the reciprocal in Theorem 15.6 the threshold from this argument is tiny.

**Product depth.** With arbitrary affine operations and binary products at multiplicative depth at most $L$, take $d=2^L$. Induct on the depth for the degree bound. Conversely balance a product tree for each monomial and add the outputs. Arbitrary targets may require many such trees. For parity one linear combination per nonempty block gives $\prod_{i\in B_j}(1-2x_i)$, followed by just $\min(n,d)-1$ products.

**A rational analogue.** Suppose the decoder instead sums at most $H\ge1$ ratios of linear forms on the stored features plus a constant, all denominators strictly positive on the cube. At parity error below one the same formula holds with $d=H$. Clearing the denominators gives a degree-$H$ polynomial in the features with strictly positive parity correlation. Conversely take each block's parity as a linear form, convert its sign to a bit, and use the [count interpolation](AttentionGain.md) on these at most $H$ bits. Both numerator and denominator in each ratio are linear in the stored coordinates. This is a statement about ratios on a code. Realizing them on a token graph is an additional requirement.

## 3. What does a write cost?

On the span of the actual code vectors the rank of $I-A_{i,b}$ equals the number of faces containing $i$. The dual write fixes all monomials missing $i$ and sends all others into that fixed subspace, so this is its codimension. A simultaneous write to a set of bits similarly counts the faces meeting the set. Rank is invariant under a change of basis. It need not equal runtime.

The partition inside any feasible family gives lower bounds on the peak and total single-bit ranks,

$$
\max_i \operatorname{rank}(I-A_{i,b})\ \ge\ 2^{\lceil n/d\rceil-1},
\qquad
\sum_i \operatorname{rank}(I-A_{i,b})\ \ge\ \sum_{j:b_j>0} b_j2^{b_j-1}.
$$

Balanced blocks minimize both, since the increments of $b2^{b-1}$ increase. For nonnegative write frequencies $c_i$ the exact minimum weighted sum, allowing width to vary, is

$$
\min_{\text{partitions}}\ \sum_{j:b_j>0} 2^{b_j-1}\sum_{i\in B_j}c_i.
$$

Every feasible code contains a partition family, and deleting the extra faces never increases cost. For fixed sizes swapping puts the most frequently written bits into the smallest blocks. Sort the costs in decreasing order and minimize over consecutive blocks. For prefix sums $P_t$ use $D(0,0)=0$, $D(0,t>0)=+\infty$ and

$$
D(j,t)=\min_{0\le s\le t}\left(D(j-1,s)+2^{t-s-1}(P_t-P_s)\right)
$$

with zero contribution for $s=t$. This takes $O(dn^2)$ operations after sorting. For costs $(100,1,1,1,1,1)$ and two blocks the balanced width is 15 and cost 420. Isolating the hot bit raises width to 33 and cuts cost to 180.

## 4. How far into the future must the code work?

Now relax the contract. Start with a state for each input, apply one fixed linear matrix per action, and require correct answers for words of length at most $h$. The new state may depend on the path. It need not be the canonical encoding of the edited input.

For any deterministic action system and linear readouts the exact minimum width is

$$
\dim V_h,\qquad V_h=\operatorname{span}\{f_q\circ T_w: |w|\le h,\ q\text{ allowed}\}
$$

when finite. The rows must factor through the initial features. For the converse, use point evaluation at the initial input on $V_h$. For $h\ge1$ each action pullback maps $V_{h-1}$ into $V_h$. Extend it arbitrarily to $V_h$, then use its dual for state updates. When evaluating a word backwards from the requested output, every pullback starts in $V_{h-1}$ until the last one is applied. At $h=0$ only the readouts matter.

For parity, words of length $\le h\le n$ give signed Walsh characters missing at most $h$ variables. All are attainable up to sign and orthogonal. Thus the exact linear width is

$$
R_h=\sum_{j=0}^h \binom nj.
$$

Store these characters. On overwriting $i$ with $b$, a character containing $i$ copies $(-1)^b$ times its version without $i$, or zero if absent. Other characters stay fixed. After $t$ writes all characters of size at least $n-h+t$ are correct, by induction. The stored boundary can become wrong while the promised answers remain exact.

**A lower bound with errors.** Allow a degree-$d$ decoder and any fixed linear update matrices, even different matrices for different prescribed histories. Require error at most $\eta<1$ for every input and word. For each of the $R_h$ subsets erase its complement in a prescribed order. Let $N=2^n$. The true matrix of answers $T$ obeys $TT^\top=N I_{R_h}$. The predicted matrix $P$ factors through the degree-at-most-$d$ monomials of the initial state. Project $T-P$ onto the left nullspace of $P$. Then

$$
N(R_h-\operatorname{rank}P)\le\|T-P\|_F^2\le NR_h\eta^2,\qquad
\binom{m+d}{d}\ge R_h(1-\eta^2).
$$

For a homogeneous linear readout replace the binomial by $m$, giving exact minimum $R_h$ even for $\eta<1/\sqrt{R_h}$. At $h=n$, exponential width remains necessary at fixed degree and fixed error below one. The choices of updates cannot depend on the unknown initial input.

If each canonical one-step defect has norm at most $\alpha$, all products of up to $h$ updates have operator norm at most $B$ including the identity, and the decoder is $L$-Lipschitz between reached and canonical states, telescoping permits $\eta=\eta_0+hLB\alpha$ for initial canonical error $\eta_0$. Small one-step defect alone is insufficient. In the sup norm multiply each exact Walsh update by $1-\alpha$ with $0<\alpha<1$. Products remain nonexpansive, yet the answer decays by $(1-\alpha)^t$ after $t$ writes.

## Verification boundary

[Width.lean](Width.lean) checks the covering lower bound for a downward family with a covering list, and the numerical balanced size witness. It does not formalize the feature reduction or the construction of the minimizing family. [check_depth.py](check_depth.py) checks small instances independently. The nonlinear gates and the impact of local errors are treated [separately](Gates.md).
