# What does one division buy?

Imagine a bank of $n$ editable bits. You can change any bit, in any order, as often as you like. A single attention head reports a real number. How many stored numbers do you need if **every edit has to work on the stored representation**?

Here is a family with no large logits, long training run or numerical pathology in the definition. Give $n$ anchor positions score zero and value one. Give the other $n$ positions scores $x_i\log 2$ and value zero, with $x_i\in\{0,1\}$. The softmax output is

$$
f(x)=\frac{n}{2n+|x|},\qquad |x|=\sum_i x_i.
$$

The scores are realizable by scalar dot products with a fixed query. Every weight before normalization is one or two. Reading the current output distinguishes just $n+1$ values. The states $10$ and $01$ give the same answer. Set bit one to zero, and they disagree.

For $n\ge1$, use a code $\phi(x)\in\mathbb R^m$. For every coordinate and each bit $b$ require one fixed matrix for that write satisfying

$$
\phi(x_{i\gets b})=A_{i,b}\phi(x)
$$

on the entire cube. The matrices can differ between writes. The representation can be an arbitrary function of the bits. The update is **exact** even in our approximation question. A linear output means $g(x)=w^\top\phi(x)$, with a stored constant counted if needed. The cost is width, independent of training, bit precision and update time. There is no fresh access to $x$ outside this interface.

| Demand | Minimum width or size |
|---|---|
| Exactly updatable symbolic code, unrestricted exact readout | $2^n$ different codewords, or $n$ bits |
| Exact linear updates and unrestricted readout | $n+1$ real features |
| Exact linear updates and exact linear readout | $2^n$ real features |
| Exact linear updates and linear readout, first possible loss of one feature | Uniform error $1/(2^{n+1}\binom{3n}{n})$ |
| Exact linear updates and linear readout, $n^{-1/2}\le\epsilon\le 1/24$ | $\Theta(n/\epsilon^2)$ real features, absolute constants |

The matching interval is nonempty for $n\ge576$. All errors are absolute, uniform over states and **every finite sequence of writes**, including the empty sequence. Exact updates make this equivalent to uniform error on the cube. The table compares different resources. For example, $2^n$ codewords fit in $n$ bits. A width lower bound for linear updates and a linear decoder is no lower bound for an unrestricted neural network.

## 1. When is a state enough?

Let $X$ be any set, $F_a:X\to X$ named deterministic actions, and $o:X\to Y$ a readout. Two states are equivalent when $o(F_w x)=o(F_w y)$ for every finite word $w$, run in writing order. This is the coarsest equivalence that preserves the readout and remains an equivalence of the two updated states after every common action. Prepending an action proves stability. Induction proves that any other such relation implies equality on all words. The quotient therefore has a well-defined readout and action for every name.

A code predicting every future answer has a map from its attained values onto that quotient. Its own redundant labels need not update uniquely. To update the code itself, equal codes must stay equal after each common action. These are distinct demands.

**Finite witness.** If any code with $K$ possible labels predicts every future readout, two inequivalent states have a distinguishing word of length at most $K-2$. At depth zero partition by observed output. At depth $j+1$ refine by the classes reached after one step at depth $j$. Once unchanged, the partition is stable forever. An inequivalent pair requires at least two initial classes, and every strict step adds at least one, up to $K$. The bound is sharp on a chain of $K\ge2$ states with a rightward step saturating at the end and an indicator of the last state. Compare the first two states. A small witness length alone does not bound the number of words to try.

This is classical automata and coalgebra reasoning. See [Hopcroft](https://www.cs.cmu.edu/~cdm/resources/Hopcroft1971.pdf) and [Rutten, Sections 7–8](https://pages.jh.edu/rrynasi1/NewFoundations4Math/Literature/Coalgebras/Rutten2000UniversalCoalgebra-ATheoryOfSystems.pdf). [Future.lean](Future.lean) checks the abstract quotient, factorization and witness results. The width and quantitative arguments below are written proofs.

**Specialization to bit writes.** Suppose two states with equal code differ on coordinate $i$. Write every other coordinate of both states to the same arbitrary pattern. Then the two states differing only at $i$ have equal codes in every context. Hence $i$ is globally ignored. It follows that every exactly updatable code partitions the cube by retaining a subset of its coordinates. Each code class is a subcube, and the free coordinates are common to all classes.

If $r$ coordinates are ignored, the largest output range in one class is $f(0)-n/(2n+r)=r/[2(2n+r)]$. Here $0$ is the all-zero vector. The midpoint minimizes maximum error, so the optimal symbolic code at tolerance $\epsilon$ uses $2^{n-r}$ labels for the largest $0\le r\le n$ with

$$
\frac{r}{4(2n+r)}\le \epsilon .
$$

This count assumes that the code is a function of the current state. A machine allowed different internal states for different histories has a different problem.

**Why $n+1$ linear features with unrestricted decoding?** Use $1,x_1,\ldots,x_n$ and divide at the end. For necessity let $v_i=\phi(e_i)-\phi(0)$, nonzero because the outputs differ. Resetting coordinate $j$ to zero fixes each $v_i$ with $i\ne j$, kills $v_j$ and fixes $\phi(0)$. Subtract that reset matrix from the identity to isolate the $j$th coefficient of any linear dependence. Also $\phi(0)\ne0$ since writing a one must produce a distinguishable code from it. Thus $\phi(0),v_1,\ldots,v_n$ are independent.

## 2. Structure of all write-invariant real feature spaces

Every function $g$ on the cube has a unique multilinear expansion

$$
g(x)=\sum_{S\subseteq[n]}a_S m_S(x),\qquad m_S(x)=\prod_{i\in S}x_i .
$$

Take $W$ to be the real span of the coordinates of $\phi$ as functions on the cube. Its dimension is at most $m$. The update law makes $W$ invariant under the pullback by every write. Conversely, a basis of any such invariant space supplies the code and the required matrices.

**Classification.** Every such $W$ is the span of a downward-closed family of monomials. To see this, let $K_i$ pull back along the reset of bit $i$ to zero. The $K_i$ commute and are projections. The operator

$$
\prod_{i\in S}(I-K_i)\prod_{i\notin S} K_i
$$

extracts $a_Sm_S$. Thus each monomial occurring in any element belongs to $W$. Writing bit $i\in S$ to one gives $m_{S\setminus\{i\}}$. Conversely a downward family is stable under both writes. With only zero resets the downward condition disappears.

Consequently the minimum width for exact linear output is the size of the downward closure of its monomial support. Multiple outputs require the union of their downward closures. In particular a linear readout of the Hamming weight needs only $n+1$ features under both writes. The division in the attention head changes this count.

**Determinant shortcut.** With row $A$ specifying the ones in the starting state and column $B$ specifying which positions escape erasure, the measured matrix is $H_{AB}=g(1_{A\cap B})$. Let $Z_{AS}=\mathbf1\{S\subseteq A\}$. Then

$$
H=Z\operatorname{diag}(a_S) Z^\top,\qquad \det H=\prod_S a_S .
$$

In any size-compatible ordering $Z$ is triangular with diagonal ones. This is the meet-matrix identity of [Lindström, presented in Altınışık, Sagan and Tuğlu, Theorem 3.1](https://users.math.msu.edu/users/bsagan/Papers/Old/gcd.pdf). They also credit Wilf for the one-argument case used here. Its rank counts support for erasures. When ones may also be written, take the downward closure as above. For a symmetric function the coefficient for a set of size $k$ is the $k$th forward difference at zero. Only $n+1$ output values and $O(n^2)$ arithmetic are needed to determine every multiplicity, even when the matrix itself has $4^n$ entries.

For our head, integrate the geometric monomial and expand the product.

$$
f(x)= n\int_0^1 t^{2n-1}\prod_i (1-(1-t)x_i)\,dt,
\qquad a_S=\frac{(-1)^{|S|}}{2\binom{2n+|S|}{|S|}} .
$$

The integral for each coefficient follows by repeated integration by parts. None vanishes. In particular no exact compression below $2^n$ is possible for a linear readout. This conclusion already holds for erasures alone.

## 3. Exact cost of the first missing feature

For any scalar output $g$ with a nonempty support, let $\mathcal M$ contain its inclusion-maximal supported sets. The smallest uniform error attainable with strictly fewer features than its exact minimum, allowing width zero, is

$$
\min_{S\in\mathcal M} |a_S|2^{-|S|}.
$$

Indeed a smaller downward family must omit at least one maximal set. The omitted coefficient equals the corresponding coefficient of the error, an alternating sum of $2^{|S|}$ errors at cube points with other bits zero. This gives the lower bound. Conversely subtract $a_S\prod_{i\in S}(x_i-\tfrac12)$ from the output. Only proper subsets of $S$ can receive new coefficients. They are already available, and no larger supported monomial forces $S$. The uniform error is exactly the bound.

For $f$, the unique maximal set has size $n$. Even when allowing more error, each $k$ with $\epsilon<1/(2^{k+1}\binom{2n+k}{k})$ forces the inclusion of all size-$k$ monomials. For $n=2$, the four outputs are $1/2,2/5,2/5,1/3$. Their alternating sum is $1/30$. The first dimension costs exactly $1/120$.

## 4. A small approximation whose updates stay exact

For $0<\epsilon$ let

$$
s=\left\lceil \frac{(n+3)\log 2}{8\epsilon^2}\right\rceil .
$$

There exists a linear representation of width at most $\min(2^n,4s)$ and uniform error at most $\epsilon$. To construct candidates, draw $K\ge0$ with probability $(2/3)3^{-K}$ and then draw $K$ positions independently and uniformly with replacement. Use the random output

$$
Y(x)=\frac12\prod_{j=1}^{K}(1-x_{i_j}).
$$

The empty product is one. Its expectation is $(1/3)\sum_{k\ge0}((1-|x|/n)/3)^k=f(x)$. Each sample costs at most $2^K$ features including every subset of its distinct indices. Its expected cost is at most $2$. Take $s$ independent samples, store the union of their downward families and read their average.

For any fixed state Hoeffding's inequality bounds failure by $2\exp(-8s\epsilon^2)$ since $0\le Y\le1/2$. A union bound over the cube gives failure probability at most $1/4$. Markov's inequality gives probability at most $1/2$ of exceeding $4s$ features. Thus both conditions hold with probability at least $1/4$. The selected features still update exactly. Errors do not accumulate with edit length. This existence argument does not give an efficient deterministic test of uniform error for an arbitrary sample.

## 5. Why the dependence on error is necessary

Here is the lower bound that distinguishes an approximation result at one fixed tolerance from a law in two variables. For $n\ge2$ and $0<\epsilon\le1/24$ the minimum width $m$ satisfies

$$
m\ \ge\ c\min\{n^2,n/\epsilon^2\},\qquad c=\frac1{2(864\pi)^2}.
$$

The constant is conservative. Combined with Section 4 this gives matching order when $1/\sqrt n\le\epsilon\le1/24$. Below that interval we have lower bounds and the exact threshold in Section 3. The full tradeoff there is open in this analysis.

**Idea.** A code containing a high-order interaction must contain every pair within it. Draw a graph with these pairs as edges. We will build two populations with identical distributions on every clique. The predictor must have the same mean on both. Positive mixed curvature makes the true means disagree on missing pairs, with all contributions in the same direction.

**Step 1. The graph.** Take the downward family spanning $W$. Let $p$ be its singleton count and $e$ its number of edges. Put $N=\binom n2$ and $q=N-e$. Every supported monomial of the predictor is a clique. We have $m\ge1+p+e$ since some output is nonzero. The ignored-coordinate bound in Section 1 gives $p\ge n(1-12\epsilon)/(1-4\epsilon)\ge 3n/5$.

**Step 2. Two populations with the same clique marginals.** Let $B=I+A$ for adjacency matrix $A$, $D=1+2e/n$ and $L=1+\sqrt D$. Use the row $B_i$ and standard vector $e_i$ to form

$$
u_i=(1,D^{-1/4}B_i),\quad v_i=(1,-D^{1/4}e_i),\quad
L_i=(\|u_i\|^2+\|v_i\|^2)/2 .
$$

Then $u_i\cdot v_j=1-B_{ij}$ and the average of $L_i$ is $L$. The two lists of unit vectors $a_i^\pm=(u_i\pm v_i)/\sqrt{2L_i}$ have Gram matrices $C^\pm$ satisfying

$$
\Delta_{ij}=C^+_{ij}-C^-_{ij}
=\frac{2(1-B_{ij})}{\sqrt{L_iL_j}} .
$$

Take centered Gaussian vectors with these covariances and threshold each coordinate at zero to get bits. Restricted to any clique the covariance matrices coincide, hence its bit distributions coincide. This argument covers singular covariances.

**Step 3. Quantitative separation.** The following calculation works for any twice continuously differentiable extension $F$ of the target to $[0,1]^n$ whose mixed partials satisfy $F_{ij}\ge\gamma>0$ for $i\ne j$. For $F(y)=n/(2n+\sum_i y_i)$ take $\gamma=2/(27n^2)$.

Let $Y^+,Y^-$ be independent Gaussians as above, $Y_t=\sqrt tY^++\sqrt{1-t}Y^-$ and $h_\eta(z)=\Phi(z/\eta)$ for the standard normal distribution function $\Phi$ and $\eta>0$. Apply it coordinatewise. Gaussian integration by parts gives

$$
\frac{d}{dt}\mathbb E[F(h_\eta(Y_t))]
=\sum_{i<j}\Delta_{ij}\mathbb E\left[
 F_{ij}(h_\eta(Y_t))h_\eta'(Y_{t,i})h_\eta'(Y_{t,j})\right].
$$

Indeed, differentiate for $0<t<1$. Integrating each term containing $Y^\pm_i$ against independent underlying standard normals yields $\pm C^\pm_{ij}/2$ times the expected second derivative. Diagonal terms cancel and symmetric pairs combine. Smooth derivatives are bounded at fixed $\eta$, so integration and passage to the endpoints are valid. This is the Gaussian comparison method, as in [Tropp, *Probability in High Dimensions*, Lecture 10, Fact 10.16 and Proposition 10.17](https://tropp.caltech.edu/notes/Tro21-Probability-High-LN-corr.pdf).

The mean product of the two $h_\eta'$ terms is the joint density at zero after adding independent variance $\eta^2$ noise to those coordinates. The marginal variances are $1+\eta^2$, so the density is at least $1/[2\pi(1+\eta^2)]$. Integrate the lower bound from zero to one, then send $\eta$ to zero by bounded convergence of the endpoint expectations. Every individual Gaussian has variance one, so it hits the threshold with probability zero. Denote the resulting bit vectors by $X^\pm$. Our gap is

$$
\mathbb E F(X^+)-\mathbb E F(X^-)
\ge\frac{\gamma}{\pi}\sum_{\{i,j\}\text{ missing}}\frac1{\sqrt{L_i L_j}}
\ge\frac{\gamma q^2}{\pi N L}.
$$

The last step uses Cauchy–Schwarz and $\sum_{i<j}\sqrt{L_i L_j}\le\sum_{i<j}(L_i+L_j)/2=NL$. The predictor has equal means on the two populations, so this gap is at most $2\epsilon$.

**Step 4. Count.** If $e>N/2$, then $m\ge n^2/8$. Otherwise $q\ge N/2$ yields $\epsilon\ge(n-1)/(216\pi nL)\ge1/(864\pi\sqrt D)$. Since $m\ge nD/2$, this proves the bound.

**Scope and credit.** Finite-dimensional invariant spaces are fundamental to [Koopman representations](https://arxiv.org/abs/1510.03007) and there is related work on [invariant Boolean dual spaces](https://arxiv.org/abs/2301.10961). The ingredient specific to this argument is the combination of the write-closed family, the two matching Gaussian populations and the observable's curvature. We give the derivation for scrutiny without claiming historical priority. This model imposes no bound on the conditioning of feature coordinates. It permits arbitrary sequences of a specified set of writes. A short list of natural prompts might admit far greater compression. The distinction between **which edits are legal** and **what answers must be read linearly** is essential.

[Executable checks](check_writes.py) · [Attention in an external context](Attention.md) · [Return to the programme](README.md)
