# The best settings when every position shares the same rule

[Lab](https://localsymmetry.github.io/hidden-information-book/labs/head-gain.html) · [General case](AttentionGain.md) · [High-precision checks](check_tied.py)

How much of the large gain in plain interpolation is avoidable? We can solve the entire design problem for homogeneous heads. Each head in this note reads the same two weights and values at all $n$ positions, one slot per bit. Different heads can choose different pairs. The query is fixed. As before, $n\ge2$, $1<\kappa<\infty$, the value bound is one, the output has a free constant and $\chi(k)=(-1)^k$ at Hamming weight $k$. This is a further restriction beyond a shared key map with position-dependent offsets.

## 1. Turn a head into a point on an interval

Let $z_k=1-2k/n$ and $s=(\kappa-1)/(\kappa+1)$. Normalize a head's two weights to $1-t,1+t$ with $|t|\le s$. The head with values $+1,-1$ is the vector

$$
h_t(k)=\frac{z_k-t}{1-z_k t},\qquad 0\le k\le n.
$$

Any other allowed values give $a+b h_t$ with $|a|+|b|\le1$. Absorb the constant into the free bias. Thus optimizing over these $h_t$ loses nothing. A gain minimizer with positive gain uses $|b|=1$ for every active head.

## 2. A design you can compute before fitting

Write $m=n-1$, $Q(t)=\prod_{k=1}^m(1-z_k t)$ and set

$$
a_k=\frac{s z_k}{1+\sqrt{1-s^2z_k^2}},\qquad
w=e^{i\theta},\quad t=s\cos\theta,\quad 0\le\theta\le\pi .
$$

Take the classical rational Chebyshev function given by a finite Blaschke product,

$$
T(t)=\operatorname{Re}\prod_{k=1}^m\frac{w-a_k}{1-a_k w}
=\frac{P_*(t)}{Q(t)} .
$$

Let $t_0>\cdots>t_m$ be the settings where the **continuous phase** of that product, starting at zero, reaches $j\pi$ for $j=0,\ldots,m$. This is a one-dimensional monotone search. For any polynomial $P$ of degree at most $m$ define

$$
D(u)=\prod_{k=0}^n (u-z_k),\quad R_P(u)=u^mP(1/u),\qquad
\lambda_k(P)=\frac{R_P(z_k)}{D'(z_k)}.
$$

Use the polynomial reversal at $u=0$. Define the interpolation polynomials

$$
P_j(t)=Q(t_j)\prod_{i\ne j}\frac{t-t_i}{t_j-t_i}.
$$

**Theorem D.** At uniform error $0\le\epsilon<1$, the minimum output gain over any finite number of homogeneous heads is

$$
(1-\epsilon)\|\lambda(P_*)\|_1 .
$$

Exactly $n$ distinct settings are necessary and sufficient at that gain. After folding value signs into the output weights and collecting equal settings the unique solution uses the $t_j$ above, with

$$
w_j=(1-\epsilon)\sum_{k=0}^n(-1)^k\lambda_k(P_j),\qquad
b=(1-\epsilon)\frac{1+(-1)^n}{2}.
$$

For odd $n$ one of the optimal heads has equal weights. The uniqueness refers to the collected coefficients and settings. Common score shifts, permutation of heads and splitting a coefficient into parts of the same sign preserve the function and cost.

## 3. Why it works

**Alternation.** Rationalize each factor on the unit circle. Its numerator becomes $w-2a_k+a_k^2/w$, with denominator $(1+a_k^2)(1-z_k t)$. The real part of a real Laurent polynomial in $w$ of orders $-m$ through $m$ is a polynomial in $\cos\theta$ of degree at most $m$. Each factor has modulus one and travels along the upper semicircle from $+1$ to $-1$ with phase derivative $(1-a_k^2)/|w-a_k|^2>0$. The product crosses phase $j\pi$ exactly once each. Thus $|T|\le1$, with equality exactly at these $n$ settings and signs $(-1)^j$. The numerator $P_*$ has one root in each intervening interval and positive leading coefficient. The symmetry $z_{n-k}=-z_k$ makes the settings symmetric about zero.

**A functional that measures gain.** Partial fractions give $R_P(u)/D(u)=\sum_k\lambda_k(P)/(u-z_k)$. Because this decays at least quadratically, $\sum_k\lambda_k(P)=0$. Substitution of $u=1/t$ gives

$$
\lambda(P)\cdot h_t=\frac{1-t^2}{t^2}\frac{R_P(1/t)}{D(1/t)}=\frac{P(t)}{Q(t)}
$$

including $t=0$ by continuity. The correspondence from $P$ to zero-sum vectors is a linear isomorphism by injectivity and dimension. When $P(t)=L\prod_{i=1}^m(t-r_i)$ with all roots in $[-s,s]$, $R_P(z_k)=L\prod_i(1-r_i z_k)$ has the sign of $L$ everywhere. The sign of $D'(z_k)$ is $(-1)^k$. Thus $\lambda(P_*)$ has exactly the parity signs. Pairing it with any candidate cancels the bias and proves

$$
(1-\epsilon)\|\lambda(P_*)\|_1\le\lambda(P_*)\cdot F\le\sum_j|w_j|.
$$

**Matching coefficients.** The vectors $\lambda(P_j)$ form a basis of the zero-sum subspace and satisfy $\lambda(P_j)\cdot h_{t_i}=\mathbf 1_{i=j}$. Pair the proposed combination with each basis vector. It equals $(1-\epsilon)\chi$ modulo a constant. At counts zero and $n$ all the normalized heads take values $+1$ and $-1$, respectively, giving the stated bias by averaging. The leading sign of $P_j$ is $(-1)^j$ since the points are in decreasing order. The root argument therefore makes $w_j$ nonzero of sign $(-1)^j$. This aligns every term with $T(t_j)$, attaining the lower bound.

**Rigidity.** All entries of $\lambda(P_*)$ are nonzero. Equality forces $F=(1-\epsilon)\chi$ pointwise and every active setting to be an extremum of $T$. The cardinal identities then force the displayed coefficients. $\square$

## 4. What changes at eight bits?

With $\kappa=3$ and exact answers, the optimal homogeneous settings are approximately

$$
\pm0.5000000,\quad \pm0.4532486,\quad \pm0.3180186,\quad \pm0.1147706 .
$$

The gain is about $2{,}879{,}082.34$. A specific arbitrary interpolation with $p_j=1/2+j/8$ for $j=0,\ldots,7$ in [§2 of the general argument](AttentionGain.md) costs $2{,}392{,}939{,}745{,}856$. The general optimum with freely oriented position and bit pairs is $42{,}240$. Two distinct design decisions enter the comparison. One chooses the settings within a family. The other changes which functions a head can express.

For the classical rational approximation construction see [Borwein, Erdélyi and Zhang, §1](https://people.tamu.edu/~terdelyi/papers-online/BEZrat.pdf). The contribution claimed here is the derivation for this attention model, including the sign of the reversed polynomials on the count grid. Priority is unassessed. [The script](check_tied.py) computes the settings by polynomial root isolation between consecutive phase extrema of the previous partial product. Each new factor adds a phase strictly between zero and $\pi$ in the interior, giving interlacing. It checks both primal and dual formulas in high-precision arithmetic. These numerical checks do not replace the proof.

## 5. The cost of sharing grows exponentially

**Corollary.** Fix $1<\kappa<\infty$ as the number of bits grows. Compare optimal gains for exact parity, $G_{\rm hom}$ here and $G_{\rm free}$ from [Theorem B](AttentionGain.md). Set $c=1/(\kappa-1)=(1-s)/(2s)$. Then

$$
\lim_{n\to\infty}G_{\rm hom}^{1/n}
=\frac{1+\sqrt{1-s^2}}{s}\exp\!\left(\frac{\arcsin s}{s}\right)=B_{\rm hom},
\qquad
\lim_{n\to\infty}G_{\rm free}^{1/n}
=2\frac{(1+c)^{1+c}}{c^c}=B_{\rm free}.
$$

In particular $\lim (G_{\rm hom}/G_{\rm free})^{1/n}>2$. This is a limit of roots. It does not assert a factor $2^n$ at every finite size. Both models have unrestricted head counts and exactly the same bound on slot weight ratios. The free optimum uses exponentially many settings. The result does not describe the gain at a common fixed head budget.

**Proof and computational shortcut.** Write $\beta_i=\sqrt{1-s^2z_i^2}$ for all counts including the endpoints. We can compute $G_{\rm hom}$ without finding any extrema, using only nonnegative terms,

$$
G_{\rm hom}
=\frac{(n/2)^n}{2s^{n-1}}
\sum_{k=0}^n
\frac{\prod_{i=1}^{n-1}(\beta_i+\beta_k)+\prod_{i=1}^{n-1}(\beta_i-\beta_k)}
{k!(n-k)!}.
$$

To see this, the rationalized factor giving $P_*$ has numerator $\cos\theta-s z_i+i_{\mathbb C}\beta_i\sin\theta$ after removal of its constant multiplier, where $i_{\mathbb C}^2=-1$. Its real product is the average over the two signs of the imaginary term. This average is a polynomial in $\cos\theta$ since odd powers of $\sin\theta$ cancel. At $t=1/u$ multiply each factor by $u$. The two products now have factors

$$
s^{-1}\big(1-s^2u z_i\ \pm\ \beta_i\sqrt{1-s^2u^2}\big).
$$

Pair $z_i$ with $-z_i$. Inside parentheses the product simplifies to $(\beta_i\pm\sqrt{1-s^2u^2})^2$. A possible central factor has $\beta_i=1$. The identity extends to $u=0$ by continuity. At $u=z_k$ this evaluates $R_{P_*}(z_k)$. Divide by $|D'(z_k)|=(2/n)^n k!(n-k)!$ and sum. The second product vanishes at interior counts and is positive at the endpoints.

For the limit take $K$ binomial with parameters $n,1/2$. The gain is $n^n/(2s^{n-1}n!)$ times the expectation of the two products in the sum. Their sum is at most $2\prod_{i=1}^{n-1}(1+\beta_i)$. At the count closest to the middle, $\beta_K=1-O(n^{-2})$, so the first product is at least $(1-O(n^{-2}))^{n-1}$ times that same product without the factor two. That count has probability at least $1/(n+1)$. On taking $n$th roots these upper and lower bounds agree. Stirling's formula and the Riemann sum give

$$
\log B_{\rm hom}=1-\log s+\int_0^1\log(1+\sqrt{1-s^2u^2})\,du.
$$

Integration by parts gives the stated formula. Similarly $G_{\rm free}=2^{n-1}\prod_{j=1}^{n-1}(1+cn/j)$, so Stirling applied to $\Gamma(n+cn)/(\Gamma(1+cn)\Gamma(n))$ gives $B_{\rm free}$. Finally

$$
\frac{d}{ds}\log\frac{B_{\rm hom}}{B_{\rm free}}
=\frac{\operatorname{arctanh}s-\arcsin s}{s^2}>0.
$$

Both inverse functions vanish at zero and the first has larger derivative for $0<s<1$. The ratio tends to two as $s$ decreases to zero. This proves the strict inequality. $\square$

The positive sum takes $O(n^2)$ arithmetic operations with square roots and $O(n)$ storage. It is an exact formula in real arithmetic. Large instances still require care with exponent range. The same ratio of optimal gains holds at any common fixed clean error below one.
