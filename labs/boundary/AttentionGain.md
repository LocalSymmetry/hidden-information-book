# How much noise does one layer amplify?

[Chapter 15](https://localsymmetry.github.io/hidden-information-book/ch15.html#how-fragile-is-one-layer) · [Interactive lab](https://localsymmetry.github.io/hidden-information-book/labs/head-gain.html) · [Exact checks](check_gain.py)

On eight bits with a threefold limit on each slot's weight change, eight heads suffice for exact parity. Even with unlimited heads a clean exact solution amplifies some errors by at least **42,240**. The first way to attain that lower bound uses **128** heads. The distinction comes from what the output projection must do to the signal in each head.

## 1. What is being charged?

Write $x\in\{0,1\}^n$, $n\ge2$, and $\chi_S(x)=(-1)^{\sum_{i\in S}x_i}$. Use $\chi=\chi_{[n]}$, and $\widehat f(S)=\mathbb E[f\chi_S]$ under the uniform measure.

A head has a fixed query and a fixed, finite, nonempty list of visible slots. A slot can be constant or read one bit. Several slots can read the same bit. The positive weight $a$ and the scalar value $v$ in each slot may depend on that slot and its bit. Assume $|v|\le1$ and $\max a/\min a\le\kappa$ within each slot, $1<\kappa<\infty$. The logits are $\log a$. Absolute base weights may differ across slots. Set

$$
h(x)=\frac{\sum a(x)v(x)}{\sum a(x)},\qquad
F(x)=b+\sum_{j=1}^H w_jh_j(x),\qquad G=\sum_j|w_j|.
$$

Only a constant is free. There is no raw input skip, final threshold or nonlinear postprocessing. The loss is the maximum absolute error against signed parity, before any decision. Errors $e_j$ of size at most $\delta$ may be chosen independently at the scalar head outputs, before the final mixing. Bias and mixing are exact. The worst error on the perturbed output is **exactly**

$$
\|F-\chi\|_\infty+\delta G .
$$

Choose the worst input, then the signs of the errors to add to its clean error. Correlated rounding, a common perturbation of the input and random mean-zero noise are different models. A vector version follows by projecting each norm-bounded value onto its output functional divided by the functional's dual norm and charging those dual norms.

## 2. Counting heads

**Known head count, specialized to bounded weight changes.** For every $0\le\epsilon<1$, the fewest heads for error at most $\epsilon$ is $n$. Credit for the head hierarchy belongs to [Rajaraman, Sundaram and Tesfaye](https://arxiv.org/abs/2609.04046). See also [Hsu](https://arxiv.org/abs/2605.12171) on rational postprocessing. Here is a self-contained proof for the numerical convention above.

Each numerator and denominator is affine on the bits. Clear all positive denominators. The resulting polynomial has degree at most $H$ and the sign of $\chi$ everywhere. Its correlation with $\chi$ is strictly positive. Every term of degree less than $n$ omits a bit and has zero correlation.

Conversely let $z=|x|/n$ and take $n$ distinct $p_j\ge1/(\kappa-1)$. One slot per bit with weight $1+x_i/p_j$ and value $1/(1+x_i/p_j)$ gives $p_j/(p_j+z)$. Together with the constant these functions span all tables on the $n+1$ possible counts. Multiply a vanishing combination by $Q(z)=\prod_j(z+p_j)$. A polynomial of degree at most $n$ vanishes at $n+1$ points. Evaluating the zero polynomial at $-p_j$ kills every term except the one with index $j$, so all coefficients vanish. This interpolation can involve large cancellation.

## 3. The largest signal in a head

**Theorem A.** The maximum possible absolute parity coefficient of one head is

$$
\rho_n(\kappa)=2^{1-n}\prod_{j=1}^{n-1}\frac{j}{j+n/(\kappa-1)} .
$$

At the level of functions, every maximizer is a sign times a bit-flip translate $h_*(x\oplus t)$ of

$$
h_*(x)=\frac{n-(\kappa+1)|x|}{n+(\kappa-1)|x|}.
$$

The displayed head has weights $1,\kappa$ and values $+1,-1$ at each bit. Arbitrary translates require a choice of orientation for each position in each head.

**Proof.** Pool slots by bit, assigning constant slots to any group. If a bit is absent the coefficient vanishes. In each group orient the bit so the pooled weight is nondecreasing. Each flip changes only the sign of the parity coefficient. Write $c=\kappa-1$. The denominator and numerator now have the form

$$
D=A+\sum_i d_i x_i,\quad A=\sum_i A_i,\quad
A_i>0,\quad 0\le d_i\le c A_i,\qquad
N=\sum_i N_i(x_i),\quad |N_i(z)|\le A_i+d_i z.
$$

The pooled weight ratio still satisfies the bound because it holds term by term. Using $1/D=\int_0^\infty e^{-tD}\,dt$ and summing over the cube gives

$$
\widehat h([n])=
2^{-n}\int_0^\infty e^{-At}
\sum_i \big(N_i(0)-e^{-d_i t}N_i(1)\big)
\prod_{j\ne i}(1-e^{-d_jt})\,dt.
$$

By the triangle inequality the absolute value is maximized for these weights by taking all $N_i(0)=A_i$ and $N_i(1)=-(A_i+d_i)$. Add one to that head, which leaves its parity coefficient unchanged. Its new numerator is $2\sum_i A_i(1-x_i)$. The integral now has $2A_i$ in place of the parenthesis. Each $d_j$ can be raised to $cA_j$. Any deficient $d_j$ makes the original bound strictly smaller than the fully raised one, by comparing the product for any $i\ne j$ with the fully positive product. This handles zero increments too. With all increments positive, equality in the first bound requires the displayed numerator choices up to a common sign.

Normalize $a_i=A_i/A$ and set $u=At$. For $g(a)=1-\exp(-cua)$ the remaining maximum is

$$
2^{1-n}\int_0^\infty e^{-u}\sum_i a_i\prod_{j\ne i}g(a_j)\,du .
$$

For $u>0$, averaging two coordinates $a,b$ increases $g(a)g(b)$ by concavity and the arithmetic-geometric mean inequality. The other two terms have the common factor $\prod_{j\text{ outside pair}}g(a_j)$ and satisfy

$$
a g(b)+b g(a)
\le (a+b)\frac{g(a)+g(b)}{2}
\le (a+b)g((a+b)/2).
$$

The first difference is $(a-b)(g(a)-g(b))/2$, strictly positive for unequal entries. A zero coordinate gives zero signal. By continuity on the closed simplex, the unique maximum is uniform. Substituting $y=e^{-cu/n}$ yields

$$
2^{1-n}\int_0^\infty e^{-u}(1-e^{-cu/n})^{n-1}du
=2^{1-n}\frac n c\int_0^1 y^{n/c-1}(1-y)^{n-1}dy
=\rho_n(\kappa)
$$

by integration by parts. The equality conditions give precisely the stated functions. $\square$

**An immediate test for other targets.** Fix all bits outside a set $S$ of size $k\ge2$. The remaining slots still satisfy the hypotheses. Average the bound over the fixed bits, or apply it on any one restricted cube. For target $f$ within $\epsilon$ of $F$,

$$
G\ \ge\ \frac{(|\widehat f(S)|-\epsilon)_+}{\rho_k(\kappa)}.
$$

This also applies to a subcube where a large interaction is hidden by cancellation elsewhere. The limit $\kappa\to\infty$ still gives only $2^{1-k}$ per head.

## 4. Equality for a full layer

**Theorem B.** At uniform clean error at most $\epsilon<1$, $\epsilon\ge0$, the minimum gain is $D_*=(1-\epsilon)/\rho_n(\kappa)$. At that gain the minimum number of nonzero heads is $2^{n-1}$. With zero bias it is $2^n$.

**Proof.** We have $1-\epsilon\le\mathbb E[\chi F]\le\rho_n G$. Equality forces $\chi F=1-\epsilon$ pointwise, and every active head must maximize Theorem A with aligned sign. Fold the sign into its coefficient, then collect identical translates into weights $w_t$. There can be no cancellation within a translate.

Every nonempty Walsh coefficient of $h_*$ is positive. Indeed

$$
h_*=-\frac{\kappa+1}{c}+\frac{2\kappa n}{c(n+c|x|)}.
$$

In the Laplace integral for the reciprocal, a bit in $S$ contributes $(1-e^{-cu})/2$ and a bit outside contributes $(1+e^{-cu})/2$. This is positive for $u>0$. Each translate contributes an additional factor $\chi_S(t)$. Thus all nonempty proper coefficients of the weights must vanish and $\sum_t w_t\chi(t)=D_*$. Walsh inversion on the shifts gives

$$
w_t=2^{-n}(C+D_*\chi(t)),\qquad b=-C\,\mathbb E h_*.
$$

Conversely these weights give $(1-\epsilon)\chi$ and have gain $D_*$ exactly when $|C|\le D_*$. For $|C|<D_*$ every translate occurs. For $C=\pm D_*$ precisely half occur. Taking $C=D_*$ uses the even shifts with equal positive weights. Finally $\mathbb E h_*<0$ since at $\kappa=1$ the mean is zero and increasing $\kappa$ strictly decreases every interior count value. Zero bias therefore forces $C=0$. $\square$

**Corollary.** Over all finite head counts, the optimal worst-case perturbed error is

$$
\inf_F\big(\|F-\chi\|_\infty+\delta G\big)
=\min\{1,\delta/\rho_n(\kappa)\}.
$$

The clean error is at least $\max(0,1-\rho_nG)$. The two endpoints are attained by the zero predictor and an exact minimum-gain representation. At $n=8,\ \kappa=3$ the latter has gain $128\binom{11}{4}=42{,}240$. An error budget of $10^{-4}$ per head permits total error $4.224$ on that exact representation. A predictor allowed to give up can always guarantee error one. These are different objectives.

## 5. What if the architecture ties the slots?

One-hot position and bit **pairs** with separate key and value projections per head realize every translate. A shared additive embedding of the form $e(x_i)+p_i$ followed by a shared linear key map and a fixed query has the same logit difference at every position in that head. The only possible maximizing orientations are then $0^n$ and $1^n$. From $n=3$ onward these two are insufficient. The $n$-head interpolation in §2 still works for a homogeneous sequence of bits.

For fixed $n,\kappa,\epsilon$ this gives a strict gain gap even for a sequence of tied models with growing head counts. Relax the model to arbitrary pooled parameters in §3 with $\sum_i A_i=1$, $A_i\ge0$, and one common orientation. This is compact and its denominators are at least one. A zero mass omits a bit. Modulo constants, bounded-gain mixtures belong to the gain times the convex hull of the signed images and zero in a finite-dimensional space. That hull is compact and every point has a finite representation. A sequence approaching $D_*$ would therefore attain equality in the relaxation, contradicting the orientation restriction. The same compactness argument with a fixed number of unrestricted heads excludes approaching $D_*$ using fewer than $2^{n-1}$ heads at fixed parameters. It supplies no uniform gap as $n$ grows.

A constant in the output, a free linear skip and another nonlinear layer are three different resources. Only the first was allowed here. The [composition note](Gates.md) shows how small routed neighborhoods can restore a signal recursively. The [storage note](Depth.md) counts what must survive writes before the readout.

## Scope and credit

We use the rational degree argument and head hierarchy cited in §2. The further question here fixes the per-slot weight ratio, the value scale and the point at which independent errors enter. The extremal coefficient, equality analysis and induced minimax loss are the derivations under review. Priority is open. No result here estimates the actual numerical error of a trained decoder.

For the strictly homogeneous subfamily we can also compute the [optimal head settings and exact minimum gain](Tied.md).
