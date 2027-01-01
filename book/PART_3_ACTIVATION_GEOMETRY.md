# Part III · Why Neural Activations See Different Shapes

Two samples can have the same mean before a neuron processes them and different means afterward. What can the new averages tell us about the original samples? We return to the same few points as we change the activation, the architecture and the scale of the weights. This part is mostly theory. Chapter 9 trains a network that runs into it.

---

## Chapter 7 · ReLU, Sigmoid, and the Shapes They Can Detect
### *Lines, rays and antipodal pairs*

[Sources and contributions](#sources-and-contributions-for-chapter-7)

One batch contains the numbers 1 and 3. A second contains 2 and 2. Both average to 2. Pass each number through a neuron, then average again. Can the two averages differ?

Try a ReLU with weight $w$ and no bias. Write $s_+=\max(0,s)$. Twice the difference of the new averages is

$$(w)_+-2(2w)_++(3w)_+.$$

> **Badges:** `[COUNTEREXAMPLE]`

For $w>0$ this is $w-4w+3w=0$. For $w\le 0$ the neuron returns zero at all three points. Use a hundred different ReLU weights and the batches still agree, feature by feature. A single tanh neuron at $w=1$ gives

$$\tanh(1)-2\tanh(2)+\tanh(3)\approx-0.1714.$$

All three inputs lie on the same ray. ReLU is linear along that ray. The three tanh values lie on a curve that bends between 1 and 3.

**Does this happen in a real network?** Sometimes. The blind spots in this part are exact, but most of them need every bias to be zero. Let the bias vary and they vanish on any finite set of points, as Chapter 9 shows. Most networks have biases, gates or several layers. Finding a blind spot here does not mean that your model has one.

One common design does have one. Subtract two items, drop the biases and ask one hidden layer which item is larger. [Chapter 9 trains that network](https://localsymmetry.github.io/hidden-information-book/ch09.html#a-trained-network-with-a-blind-spot) on handwritten digits. Its hidden layer adds nothing to logistic regression. If you want the practical payoff first, start there.

#### Comparing two signed populations

Give each input a signed mass. In our example, subtracting the second batch's counts from the first gives $t_1=1$, $t_2=-2$, $t_3=1$. Using frequencies would divide each mass by two and leave the zero tests unchanged.

On a finite set $V\subset\mathbb R^d$, take any real masses $t_v$. They could be the differences $P_A(v)-P_B(v)$ of two population frequencies, or the weights $P_X(v)g(v)$ for a target $g$. A zero-bias probe with activation $\phi$ reads

$$\mathcal O_\phi(t)(w)=\sum_{v\in V}t_v\,\phi(w^\top v).$$

**One nonzero reading proves visibility.** If the reading vanishes for every $w\in\mathbb R^d$, we call the contrast silent and write $t\in K_\phi(V)$, the kernel of this measurement. Linear combinations of silent contrasts remain silent.

Recall the fibers of [Chapter 1](https://localsymmetry.github.io/hidden-information-book/ch01.html). Two mass vectors give the same readings exactly when their difference belongs to $K_\phi(V)$. The fiber through $t$ is $t+K_\phi(V)$, restricted to the mass vectors we allow. The quotient groups vectors by this test of agreement.

For two populations, silence says that the means of all these features agree. The distributions can still differ. At $w=1$, the two batches give ReLU outputs $(1,3)$ and $(2,2)$. Their variances are 1 and 0 when each batch has equal weights. Squaring the outputs before averaging would separate the batches.

#### What changes when a weight reverses?

Set $c=\phi(0)$. Split the curve into a constant and two parts that vanish at zero,

$$f_+(s)=\frac{\phi(s)+\phi(-s)}{2}-c,\qquad f_-(s)=\frac{\phi(s)-\phi(-s)}{2}.$$

Then $\phi=c+f_++f_-$. The even part $f_+$ stays fixed under reflection. The odd part $f_-$ changes sign.

<!-- FIG:fig04_activations -->

> **Badges:** `[PROVED]`

Write $M_0=\sum_v t_v$ and $M_1=\sum_v t_v v$. At $w=0$ the reading is $cM_0$. Subtract it from the readings at $w$ and $-w$. Their average now measures $f_+$ and half their difference measures $f_-$. Thus silence requires each of the three parts to vanish separately. The Lean declaration `silent_parity_decouple` verifies this step.

An antipodal pair consists of a nonzero $v$ and its opposite $-v$. Count each pair once and assign zero mass to a missing point. Define

$$P_v=t_v+t_{-v},\qquad D_v=t_v-t_{-v}.$$

The pair contributes $P_v f_+(w^\top v)+D_v f_-(w^\top v)$ after removing the constant. To read the odd part you must choose which end to call $v$. Reversing that choice reverses both $D_v$ and $f_-(w^\top v)$, leaving their product intact.

#### A second test for the same neurons

Place masses $(1,-2,2,-2,1)$ at $(-2,-1,0,1,2)$. This symmetric ring uses two radii and a center. Predict the tanh reading before changing the weight in the figure.

<!-- EXPLORE:cancellation -->

> **Badges:** `[COUNTEREXAMPLE]`

Each antipodal difference is zero. That explains tanh. The logistic sigmoid $\sigma(s)=1/(1+e^{-s})$ satisfies $\sigma(s)+\sigma(-s)=1$, so its reading is $1-2+2(1/2)=0$. ReLU cancels for a different reason. On the positive side the mass at 2 contributes twice as much per unit as the mass at 1. The negative side has the same balance.

For SiLU, $\phi(s)=s\sigma(s)$. The sum of its two values at $\pm s$ is $s\tanh(s/2)$. At $w=1$ the ring gives $2\tanh(1)-2\tanh(1/2)\approx0.598954$. SiLU also sees the opening batches. Its reading on the ray is about $0.06559$ at $w=1$ and is $w^2/2+O(w^4)$ near zero.

#### From pairs to lines

ReLU splits into $|s|/2+s/2$. The linear term contributes $w^\top M_1/2$ across the entire sample. On a line $L$ through zero choose either unit direction $u_L$. For $v\in L$, $|w^\top v|=\|v\|\,|w^\top u_L|$. All the radii on that line therefore enter through a single number $R_L$.

$$R_L=\sum_{v\in L}\|v\|t_v,\qquad \mathcal O_{\rm ReLU}(t)(w)=\frac12\left(w^\top M_1+\sum_L R_L|w^\top u_L|\right).$$

The reading is a linear function of $w$ plus an even one. The same restriction holds for the output of a whole bias-free hidden layer as a function of its input, as [Zhang, Saxe and Latham](https://arxiv.org/pdf/2406.12615#page=4) show. Chapter 9 trains networks that run into it.

On one line let $A$ and $B$ be the sums of radius times mass on the two opposite rays. Then $R_L=A+B$ and $u_L^\top M_1=A-B$, so we can recover both. With several lines, first moments from different lines can cancel.

<!-- FIG:geometry -->

For the two triangles, try $w=(1,0)$. The three positive vertices project to $1,-1/2,-1/2$ and the negative vertices to their opposites. What do ReLU, tanh and SiLU read?

<!-- PROOF_START: Work out the three readings -->
The positive triangle contributes 1 to the ReLU sum. The negative triangle subtracts $1/2+1/2$. In fact $M_1=0$ and every $R_L=0$, so rotating $w$ cannot help.

For tanh the result is $2\tanh(1)-4\tanh(1/2)\approx-0.32528$. For SiLU, every $P_v$ vanishes and the odd part is $s/2$, so the reading is zero for every weight. GELU, defined by $s\Phi(s)$ with $\Phi$ the standard normal distribution function, has the same odd part.
<!-- PROOF_END -->

Now square each ReLU output before adding. On the horizontal axis the two sums become $1^2=1$ and $(1/2)^2+(1/2)^2=1/2$. Can you turn the axis so that even this measurement fails?

<!-- FIG:turn_triangles -->

> **Badges:** `[COUNTEREXAMPLE]`

At $30^\circ$ the three projections of each triangle are $0$ and $\pm\sqrt{3}/2$, in different orders. Once the lists agree, no function of a single projection can distinguish them by averaging. The angle that gives a nonzero reading matters just as much as the choice of activation.

The ring and the triangles reverse the roles of tanh and SiLU. Suppose one pair has a nonzero $P_v$. Could all the other pairs cancel its contribution to SiLU at every weight? Chapter 8 answers this for any finite collection of points.

#### Sources and contributions for Chapter 7

**What we contribute.** We put these restrictions in the same signed-mass test. The ring and the balanced ray let a reader check separately which antipodal sums, differences and radial moments a neuron can see.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| ReLU and reflection | [Zhang, Saxe and Latham, Theorem 1](https://arxiv.org/pdf/2406.12615#page=4) | A first moment across lines and an absolute radial moment on each line |
| SiLU and GELU | [Sigmoid weighting](https://arxiv.org/pdf/1702.03118#page=1) and [normal weighting](https://arxiv.org/pdf/1606.08415#page=2) | An odd part shared by both activations and two even parts that differ |
| Reading a distribution | [Tanh identifiability](https://doi.org/10.1016/S0893-6080%2805%2980037-1) | Compare a contrast that cancels within every antipodal pair with one that cancels across pairs |

[Derivations and checks for Chapter 7](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/07.md)

##### Earlier and related work

- [Héctor J. Sussmann (1992), Uniqueness of the weights for minimal feedforward nets with a given input-output map](https://doi.org/10.1016/S0893-6080%2805%2980037-1). The main theorem identifies irreducible single-hidden-layer tanh networks up to sign changes and permutations. Reading the signed input points as neuron weights gives the antecedent for tanh contrasts. The logistic case follows by centering and rescaling.
- [Yedi Zhang, Andrew Saxe and Peter E. Latham (2025), When Are Bias-Free ReLU Networks Effectively Linear Networks?](https://arxiv.org/abs/2406.12615). Theorem 1 and Corollary 2 give the linear-plus-even restriction for a bias-free ReLU network with one hidden layer. Applied to a signed contrast, the odd part measures its first moment.
- [Jamie Simon (2025), A complete characterization of the expressivity of shallow, bias-free ReLU networks](https://jamiesimon.io/blog/the-expressivity-of-shallow-relu-nets/). This expository note gives the converse in uniform approximation on the sphere. It explains why an even angular signal can survive while radial information is lost.
- [Dan Hendrycks and Kevin Gimpel (2016), Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415). Section 2 gives the Gaussian CDF and sigmoid gates defining GELU and SiLU. Their parity decompositions here follow by reflection.
- [Elfwing, Uchibe & Doya (2017 preprint), Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning](https://arxiv.org/abs/1702.03118). Defines the sigmoid-weighted linear unit. The signed-mass examples here use that activation.

---

## Chapter 8 · A General Theory of What an Activation Can See
### *How an activation groups directions, radii and opposite points*

[Sources and contributions](#sources-and-contributions-for-chapter-8)

Every bias in this chapter is zero. Chapter 9 puts them back.

Place four points on the unit circle, one at each compass point. Give the east and west points mass $+1$ each and the north and south points mass $-1$ each. The total at radius 1 is zero. Is that enough to make the contrast invisible?

<!-- FIG:same_radius -->

The ReLU reading is $|w_1|-|w_2|$. A diagonal weight gives zero, but a horizontal one need not. Even when the radii agree, the directions can matter.

#### Points on a common line

Draw a line through a point and the origin. Choosing one side of zero picks out a ray. Fixing a distance on the line picks out an antipodal pair. Each choice gives a different way to group signed masses.

<!-- FIG:geometry_key -->

Try the [five patterns](#the-activation-table) or go straight to the [geometric table](#building-a-contrast-that-disappears). To derive the grouping from the curve, we will first compare lines, then compare radii on one line.

#### Cancellation between lines

Group the nonzero points of a finite set $V\subset\mathbb R^d$ by their $q$ distinct lines through the origin. Pick a unit direction $u_\ell$ on each line. At each represented radius $r>0$ use the sum and difference

$$p_{\ell r}=t_{r u_\ell}+t_{-r u_\ell},\qquad d_{\ell r}=t_{r u_\ell}-t_{-r u_\ell}.$$

Take missing masses as zero. Let $f_+$ and $f_-$ be the centered even and odd parts from Chapter 7. The contributions on one line are functions of the single coordinate $s=w^\top u_\ell$,

$$h_{\ell,+}(s)=\sum_r p_{\ell r} f_+(rs),\qquad h_{\ell,-}(s)=\sum_r d_{\ell r} f_-(rs).$$

Each term $h_{\ell,\pm}(w^\top u_\ell)$ is a ridge function of the weight. A step perpendicular to $u_\ell$ leaves that whole term unchanged. With two lines, step perpendicular to the first. The second coordinate can change by any amount. If the two functions always sum to zero, the second function must be constant. It vanishes at zero, so it vanishes everywhere. The same holds for the first.

With three lines the answer changes. For instance, put unit masses at $(1,0),(0,1),(-1,-1)$. Under the identity activation, the three projections $w_1,w_2,-w_1-w_2$ cancel for every $w$ even though each is nonzero for some $w$. The next theorem bounds the degree of any such cancellation.

The step from many lines to a degree bound is a [ridge-function uniqueness result](https://doi.org/10.1016/j.indag.2012.10.004). Our question is what can still cancel once each line has passed that test.

> **Badges:** `[PROVED]`

> **Theorem 8.1 (Exact activation quotient).** For continuous $\phi$ and all weights $w\in\mathbb R^d$, a contrast is silent precisely when these three tests hold.
> 1. The constant contribution $\phi(0)M_0$ is zero.
> 2. Each $h_{\ell,\sigma}$, for $\sigma=+$ or $-$, is a polynomial on $\mathbb R$ of degree at most $q-2$. For one line it must vanish identically.
> 3. For each parity and each degree $j\ge 1$, let $a_{\ell,\sigma,j}$ be the coefficient of $s^j$ in that polynomial. Then $\sum_\ell a_{\ell,\sigma,j} u_\ell^{\otimes j}=0$.

The last test means that $\sum_\ell a_{\ell,\sigma,j}(w^\top u_\ell)^j$ vanishes as a polynomial in $w$. For $j=1$ it tests a weighted sum of vectors. For $j=2$ it tests a weighted sum of matrices $u_\ell u_\ell^\top$. The profiles have no constant term. If all points lie at zero, only the first test remains.

<!-- PROOF_START: Why the degree bound is q minus two -->
By Chapter 7 we may treat the two parities separately. For either one write $H(w)=\sum_\ell h_\ell(w^\top u_\ell)=0$. With one line this says $h_1=0$. Otherwise, isolate line $i$. For each $j\ne i$ pick $a_j$ perpendicular to $u_j$ with $u_i^\top a_j=1$. This is possible because the two directions are nonparallel. Take the projection of $u_i$ onto $u_j^\perp$ and rescale it.

Apply one difference $H(w+s_j a_j)-H(w)$ for each $j\ne i$, taking successive differences of the previous result. Each difference removes one unwanted line. On line $i$ it changes the argument by $s_j$. We obtain

$$\Delta_{s_1}\cdots\Delta_{s_{q-1}}h_i(x)=0,\qquad \Delta_s h(x)=h(x+s)-h(x),$$

where we have renumbered the $q-1$ arbitrary steps. Set all steps equal to $1/n$ for a positive integer $n$. On the grid $n^{-1}\mathbb Z$ the values must agree with a polynomial of degree at most $q-2$. Indeed, interpolate through the first $q-1$ grid points starting at zero. The vanishing difference determines each subsequent and preceding value, and the interpolating polynomial obeys the same recurrence.

Every such grid contains $0,1,\ldots,q-2$, so all these polynomials agree at $q-1$ distinct points. They are one polynomial. The grids cover the rationals, and continuity extends the equality to the real line. This proves the bound. Now substitute the polynomials into $H$. Collecting each degree gives the last test. Conversely, those tests cancel every term in the original reading.
<!-- PROOF_END -->

#### Can two radii cancel?

Changing the radius from 1 to $r$ replaces $f(s)$ by its dilation $f(rs)$. For the even part of ReLU, doubling the radius doubles every value of the curve. For tanh, doubling the radius steepens the curve near zero but leaves the limiting height unchanged.

Call a function **dilation-independent modulo polynomials** (DIP) if, for any distinct positive radii, the implication

$$\sum_{i=1}^m a_i f(r_i s)=P(s)\quad\Longrightarrow\quad a_1=\cdots=a_m=0$$

holds whenever $P$ is a polynomial and the equality holds throughout the domain. Theorem 8.1 explains the polynomial qualification. A line can contribute to a cancellation with other lines only through a polynomial. Thus a DIP even part forces every $p_{\ell r}=0$, and a DIP odd part forces every $d_{\ell r}=0$.

We can often test this on $s\ge 0$ alone. Say $f$ has a complete integer-power expansion at $0^+$ if for every integer $N\ge 0$,

$$f(s)=\sum_{n=0}^N c_n s^n+o(s^N)\qquad(s\downarrow 0).$$

Smoothness up to zero from the right suffices. The series need never converge to $f$. For instance, $e^{-1/s^2}$ extended by zero at the origin has every $c_n=0$.

For an analytic activation, infinitely many nonzero coefficients can certify independence. [Zhang, Zhang and Luo](https://arxiv.org/pdf/2309.00508#page=13) use this kind of test. The flat example above has no such coefficients. We will need a second argument.

> **Badges:** `[PROVED]`

> **Theorem 8.2 (One-sided dilation rigidity).** Let $f$ be continuous on $[0,\infty)$ and have a complete integer-power expansion at $0^+$. Either one polynomial agrees with $f$ on the entire half-line, or $f$ is DIP there.

The odd part of tanh is tanh itself. It is smooth, bounded and nonconstant, so it cannot be a polynomial on the half-line. As a result, all antipodal differences must vanish in a silent contrast. The same argument works for the centered sigmoid. For SiLU, the even part is $s\tanh(s/2)/2$. It approaches $s/2$ with an error tending to zero as $s\to\infty$. A polynomial doing this would have to equal $s/2$ everywhere. It differs already at 1, so all antipodal sums must vanish.

<!-- PROOF_START: Proof of Theorem 8.2, including functions flat at zero -->
Suppose $\sum_i a_i f(r_i s)=P(s)$ with $0<r_1<\cdots<r_m$ and $a_m\ne0$. Write $A_n=\sum_i a_i r_i^n$. Since $A_n/r_m^n\to a_m$, the numbers $A_n$ are eventually nonzero. Matching the coefficient of $s^n$ gives $c_n A_n=0$ above the degree of $P$. Thus only finitely many $c_n$ can be nonzero.

Let $J$ be the polynomial formed from these coefficients. The remainder $h=f-J$ satisfies $h(s)=o(s^N)$ for every $N$. Then $\sum_i a_i h(r_i s)$ is a polynomial with every coefficient zero. Isolating its last term and writing $x=r_m s$ gives

$$h(x)=\sum_{i<m} b_i h(\rho_i x),\qquad b_i=-a_i/a_m,\qquad \rho_i=r_i/r_m<1.$$

Choose $N$ large enough that $\gamma=\sum_{i<m}|b_i|\rho_i^N<1$. For any $R>0$, continuity and flatness give a finite bound $C_R=\sup_{0<x\le R}|h(x)|/x^N$. Divide the recurrence by $x^N$ and take absolute values. The right side is bounded by $\gamma C_R$. Taking a supremum gives $C_R\le\gamma C_R$, hence $C_R=0$. Every $R$ works, so $f=J$ on the whole half-line.

The Lean file checks the largest-radius limit argument, the choice of contraction degree and the final contraction in `largest_dilation_eventually_nonzero`, `exists_contraction_degree` and `flat_dilation_contraction_zero`. The argument matching the asymptotic coefficients is given here.
<!-- PROOF_END -->

#### Polynomial profiles on a half-line

Take the power $s^j$ on $s\ge 0$. Extending it with the same parity as $j$ gives an ordinary polynomial on $\mathbb R$. Its coefficient tests the global polynomial moment $M_j=\sum_v t_v v^{\otimes j}$. Extending it with the opposite parity gives a change of formula at zero. For example, extending $s$ evenly gives $|s|$, and extending $s^2$ oddly gives $s|s|$.

Those changes of formula have to cancel on each line by Theorem 8.1. For the power $j$ extended with opposite parity the required sum on line $L_\ell$ is

$$R_{L_\ell}^{(j)}=\begin{cases}\sum_r r^j p_{\ell r},&j\ \text{odd},\\ \sum_r r^j d_{\ell r},&j\ \text{even}.\end{cases}$$

Thus $R_L^{(1)}=R_L$ from Chapter 7. Squared ReLU tests a global second moment and a separate *signed* second moment on each line. [Problem 3.1](https://localsymmetry.github.io/hidden-information-book/part3-problems.html#problem-3-1) works this out.

<!-- PROOF_START: How many radius measurements do the powers provide? -->
Consider one parity on one line with $m$ distinct positive radii. The $k$ distinct powers with opposite parity and nonzero coefficients give a matrix with row $a$, column $i$ and entry $r_i^{j_a}$. Its rank is $\min(m,k)$ on the $m$ pair statistics. Pick a square submatrix of that size. A dependence among its rows would give a nonzero polynomial with at most that many monomials and at least that many distinct positive roots.

A polynomial with $n$ nonzero monomials has at most $n-1$ distinct positive roots. Divide out the lowest power. The remaining polynomial has a nonzero constant, so differentiating leaves $n-1$ monomials. Rolle's theorem puts a derivative root between each consecutive pair of roots. Induction from a single monomial gives the bound.
<!-- PROOF_END -->

#### The activation table

<!-- FIG:activation_atlas -->

Can a calculator display $0.000000$ for a contrast that the probe sees? Compare ReLU and the exponential on the **Ray** column. Start with weight $a=1$ along the ray, then try $a=0.0001$.

<!-- PROOF_START: Check the two readings before rounding -->
The three positions are $1,2,3$ and the masses are $+1,-2,+1$. Write $R(s)=\max(s,0)$. For any real $a$,
$$R(a)-2R(2a)+R(3a)=(1-4+3)R(a)=0.$$

For the exponential the same three terms give
$$e^a-2e^{2a}+e^{3a}=e^a(e^a-1)^2.$$
At $a=1$ the reading is about $8.025707$. At $a=0.0001$ it is about $1.0002\times10^{-8}$, which rounds to zero at six decimal places. The factored expression is positive for every $a\ne0$.

Near zero, $e^a-1$ is close to $a$. What happens if you double a small weight? The reading grows by a factor close to four. This is the effect of curvature we will calculate in [Chapter 11](https://localsymmetry.github.io/hidden-information-book/ch11.html#fig-hinge_sweep).
<!-- PROOF_END -->

You have time to run only four of the five tests. Can you drop a column and still tell apart every pair of rows that the full table distinguishes? Would three tests do?

<!-- PROOF_START: Find two ways to save a test -->
Cover the **Ray** column. The only new risk is that two rows might agree in all four remaining columns and disagree on the ray. For every row except tanh and sigmoid, the **Ring** answer already gives the **Ray** answer. You can recognize the two exceptions by their zero on **Axes** and check on **Triangles**. Both see the ray. The same argument works in reverse, so you can drop **Ring** instead.

The other columns each have a job only they can do. Cover **Axes** and identity looks like ReLU. Cover **Triangles** and the two ReLU depths look alike. Cover **Origin** and tanh looks like sigmoid.

Count the distinct rows. Squared ReLU, SwiGLU and ELU share one row, and exponential and biased ReLU share another. That leaves nine different answer patterns. By the counting argument in [Chapter 4](https://localsymmetry.github.io/hidden-information-book/ch04.html), three yes-or-no tests can distinguish at most $2^3=8$ possibilities, even if you choose the next test after seeing the earlier answers.

A new pattern might separate probes that agree here. [Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html#can-the-swiglu-and-elu-rows-disagree) constructs two such patterns for the three-way tie.
<!-- PROOF_END -->

#### Building a contrast that disappears

Take the squared ReLU. Put four units of mass at $u$ and subtract one at $2u$. For any weight $w$, write $s=w^\top u$. The reading is
$$4\max(s,0)^2-\max(2s,0)^2=0.$$
Figure 8.3 has no column for this contrast. How would you test it against another family?

<!-- FIG:activation_reference -->

For instance, the same two points give a single ReLU the reading $4\max(s,0)-\max(2s,0)=2\max(s,0)$. A weight pointing along the ray detects the change. Squaring uncovers the triangles of Chapter 7 and loses a distinction that the original ReLU could see.

To test a probe, subtract the two lists of masses. If every quantity the probe keeps vanishes on the difference, the two lists give identical readings. Conversely, if the readings agree, Theorem 8.1 and the one-line tests force every listed quantity to agree. The two-layer, gated and variable-bias cases use the constructions in [Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html).

#### Counting independent readings

Take the seven points $V_7=\{-3,-2,-1,0,1,2,3\}$. Each weight gives a vector of seven responses. The **rank** is the dimension of the span of these vectors. On any fixed set it equals the number of independent linear measurements kept by that family in Figure 8.4. Other point sets can give different ranks.

For example, the three pair sums $P_1,P_2,P_3$ and the three differences $D_1,D_2,D_3$ determine the six masses away from zero. Add $t_0$ to get seven independent coordinates. In these coordinates $M_1=D_1+2D_2+3D_3$ and $M_2=P_1+4P_2+9P_3$. This lets us count the readings without choosing any weights.

<!-- PROOF_START: Check the ranks from the even and odd parts -->
In the last column, $P$ and $D$ denote all pair sums and differences at nonzero radii. $R^{(j)}$ includes every line. A contrast is silent if and only if all the listed quantities vanish.

**One layer with zero bias.** Read the centered even and odd parts on $s\ge0$. For leaky ReLU let $\alpha$ be the slope on negative inputs, $0\le\alpha<1$. Write $a=(1-\alpha)/2$ and $b=(1+\alpha)/2$. For ordinary ReLU, both coefficients equal $1/2$. The power $k$ is a positive integer.

| Probe | Rank | Even | Odd | Zero tests |
|---|:---:|---|---|---|
| Identity | 1 | $0$ | $s$ | $M_1$ |
| ReLU or leaky ReLU | 2 | $as$ | $bs$ | $R^{(1)}$, $M_1$ |
| $\mathrm{ReLU}^k$ | 2 | $s^k/2$ | $s^k/2$ | $R^{(k)}$, $M_k$ |
| tanh or sine | 3 | $0$ | DIP | $D$ |
| Sigmoid or hard sigmoid | 4 | $0$ | DIP | $D$, $M_0$ |
| SiLU, GELU or HardSwish | 4 | DIP | $s/2$ | $P$, $M_1$ |
| Softplus | 5 | DIP | $s/2$ | $P$, $M_1$, $t_0$ |
| ELU or SELU | 6 | DIP | DIP | $t_v$ for $v\ne0$ |
| Exponential | 7 | DIP | DIP | Every $t_v$ |

The hard sigmoid clips $1/2+s/6$ to $[0,1]$, and HardSwish multiplies this output by $s$. Their changes of formula at 3 show why Theorem 8.2 asks about the *whole* half-line.

For ELU and SELU the negative branch is a positive multiple of $e^s-1$ and the positive branch is linear. Both centered profiles contain an exponential. Softplus is $\log(1+e^s)$, so it has a linear odd part and a centered even part $\log\cosh(s/2)$.

**Changing the architecture.** Keep the same seven points. Chapter 9 derives the tests for these families, allowing independent weights on both branches of a gate and unrestricted width for the two-layer network.

| Probe | Rank | Zero tests |
|---|:---:|---|
| SwiGLU or GEGLU | 4 | $D$, $M_2$ |
| Two ReLU hidden layers | 2 | Radius-weighted sum on each ray |
| ReLU with variable bias | 7 | Every $t_v$ |

**Softmax with fixed keys.** With distinct keys and all queries available, dividing every exponential at a given query by the same positive denominator preserves rank. Combine coefficients at repeated keys first. When both keys and values can change, the denominators can differ. That is the question in [Chapter 19](https://localsymmetry.github.io/hidden-information-book/ch19.html).

For a ReLU power, there is only one input line in $V_7$. Each half contributes a separate weighted sum of the $k$th powers of the radii. These give two independent coordinates. Another way to count them is to take their sum and their difference, which give the $M_k$ and $R^{(k)}$ tests in one order or the other.

For SwiGLU, the three differences and $M_2$ use four independent coordinates. For Softplus, add the mass at zero to the four coordinates used by SiLU. ELU recovers all six masses away from zero. The exponential also recovers the seventh.
<!-- PROOF_END -->

Sigmoid and SiLU have rank four on $V_7$. Find a silent contrast for each that the other detects.

<!-- PROOF_START: Count the readings and compare their kernels -->
On $V_7$ the sigmoid measures three differences and the total mass. SiLU measures three pair sums and one first moment. In both cases the fourth number is independent of the first three. The ring in Chapter 7 is silent for the sigmoid and visible to SiLU. Conversely, a unit mass at zero gives SiLU zero and the sigmoid $1/2$.

For a second example with total mass zero, put masses $+2,-2,-1,+1$ at $1,-1,2,-2$ respectively. Every pair sum and the first moment vanish. The differences are 4 and $-2$, so sigmoid can see it. Equal rank can hide different contrasts.
<!-- PROOF_END -->

If all the sums $P_v$ vanish, the total mass reduces to $t_0$. This explains the extra condition for Softplus, whose value at zero is $\log 2$. Lean checks this implication in `origin_vanish_of_antipodal_sum`.

#### The smoothness assumption

The curve $s^2\log s$ extends continuously to zero with value zero, but the logarithm prevents an expansion through order two. The curves $s^2$ and $s^2\log s$ for $s>0$ span a two-dimensional space closed under dilation. For example, changing $s$ to $2s$ gives $4s^2\log s+4(\log 2)s^2$ for the second curve. This is an Euler–Cauchy module.

> **Badges:** `[COUNTEREXAMPLE]`

Even a curve with infinitely many linearly independent stretches can have two particular stretches that are proportional. Take the log-periodic example

$$f(s)=|s|^{1.3}\exp\bigl(\cos(2\pi\log_2|s|)\bigr)\quad(s\ne0),\qquad f(0)=0.$$

Doubling $s$ adds one full turn to the cosine, so $f(2s)=2^{1.3}f(s)$. Masses $2^{1.3}$ and $-1$ at 1 and 2 cancel for every weight. The modulation repeats on a logarithmic axis. In Problem 3.1 you can see how its infinitely many Fourier modes yield infinitely many independent stretches. For any fixed $K$, replacing 1.3 by a noninteger $p>K$ makes the curve $C^K$ at zero while keeping this kind of collision. Each derivative of order $j\le K$ away from zero is bounded near zero by a constant times $|s|^{p-j}$.

These examples illustrate the four possibilities for a centered parity profile. The dimension counts independent stretches. The last column asks whether a nontrivial combination of stretches can be a polynomial, including the zero polynomial. Denote the log-periodic example above by $L$. Extend the second row by continuity at zero.

| Profile $f(s)$ | Dimension | Polynomial combination |
|---|---:|---|
| $s^2$ | 1 | $f(s)$ itself |
| $s^2\log\lvert s\rvert$ | 2 | $f(2s)-4f(s)=4(\log 2)s^2$ |
| $L(s)$ | Infinite | $f(2s)-2^{1.3}f(s)=0$ |
| $\tanh s$ | Infinite | None, by DIP |

<!-- PROOF_START: Why these four cases exhaust the possibilities -->
For a centered continuous parity profile on the real line, consider the span of all $f(r\,\cdot)$ with $r>0$.

1. A polynomial gives global moments for its nonzero powers.
2. A nonpolynomial with finite-dimensional span gives finitely many power and logarithmic moments on each line. On $s>0$ the profile is a finite sum of $s^\lambda P_\lambda(\log s)$ with polynomial $P_\lambda$ and $\operatorname{Re}\lambda>0$. Complex terms occur in conjugate pairs. The substitution $s=e^x$ turns dilation into translation, so the finite-dimensional translation theorem of Anselone and Korevaar gives this form. The binomial expansion of $(\log r+\log s)^k$ yields the moments. Ordinary polynomial terms with matching parity still contribute globally.
3. An infinite-dimensional span may admit a finite dilation relation, as in the example above. A polynomial right side can always be removed by taking dilation differences, as in Chapter 9.
4. In the DIP case every finite set of distinct positive radii is separated in that parity.

A nonzero continuous function with compact support is DIP. A polynomial sum of its dilations would have compact support and hence vanish. Choose the smallest dilation factor with nonzero coefficient. Its support extends farthest from zero. At a nonzero value sufficiently near that outer edge, every other term vanishes, a contradiction.

A nonconstant continuous real-valued periodic function on $\mathbb R$ is also DIP. A bounded polynomial must be constant. Take the smallest positive frequency with a nonzero Fourier coefficient in the original real curve. The smallest dilation factor with a nonzero coefficient produces a frequency below the lowest frequency of every other term. Averaging against that frequency over longer and longer intervals isolates its nonzero coefficient. The constant has zero average against that frequency.
<!-- PROOF_END -->

<!-- PROOF_START: A collision at four radii with no proportional pair -->
For $a=2,3$ use the example above with logarithm base $a$, taking exponent $p=1.3$ for $f_2$ and $q=2.1$ for $f_3$. Let $F=f_2+f_3$. The commuting dilations $D_aF(s)=F(as)$ satisfy $(D_2-2^p I)(D_3-3^q I)F=0$, since one factor annihilates each summand. In full,

$$F(6s)-3^q F(2s)-2^p F(3s)+2^p3^q F(s)=0.$$

Could $F(as)=cF(s)$ for some $a>1$? Iterating toward infinity gives $c=a^q$, since the cosine factors in the exponent are bounded and the larger power dominates. Iterating toward zero gives $c=a^p$. These disagree. Taking reciprocals rules out $0<a<1$ as well. Thus checking pairs of radii would miss this collision.

> **Badges:** `[NUMERICALLY CHECKED]`

The first experiment in `labs/verify_unified_theory_lab.py` tests the two-radius and four-radius identities at 1,200 positive inputs. For each, it divides the residual norm by the norm of the largest-radius column. Both relative errors are below $5\times10^{-13}$ in double precision.
<!-- PROOF_END -->

The weights matter too. Restrict a sine probe on the integers to weights in $\pi\mathbb Z$ and every reading is zero. The table assumes that the weight can vary freely. In Chapter 9 we vary a second parameter, the bias, and see what changes when a hinge can move.

#### Sources and contributions for Chapter 8

**What we contribute.** We organize the finite-set kernel by parity, radius and the tensor moments that can cancel across lines. Theorem 8.2 gives a useful further test. One nontrivial relation among positive dilates modulo polynomials forces a continuous profile with a full integer-power expansion at zero to be polynomial everywhere on the half-line.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [8.1](#theorem-8-1) | [Pinkus, Proposition 3.1](https://doi.org/10.1016/j.indag.2012.10.004) and [Buhmann and Pinkus](https://doi.org/10.1006/aama.1998.0623) | Classify all silent contrasts by line, parity and a final tensor test |
| [8.2](#theorem-8-2) | [Analytic coefficients](https://arxiv.org/pdf/2309.00508#page=13) and [independence in a continuous integrable class](https://arxiv.org/pdf/1210.6825#page=13) | Allow a polynomial right side and a full one-sided expansion, even with all coefficients zero |
| Finite span | [Anselone and Korevaar](https://doi.org/10.1090/S0002-9939-1964-0169048-7) | Change variables from radius to log radius before applying the translation theorem |

[Derivations and checks for Chapter 8](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/08.md)

##### Earlier and related work

- [Martin D. Buhmann and Allan Pinkus (1999), Identifying Linear Combinations of Ridge Functions](https://doi.org/10.1006/aama.1998.0623). The uniqueness argument for sums of ridge functions gives the polynomial ambiguity behind ACT.1a. Here the directions are input lines and the variable is the neuron weight.
- [Allan Pinkus (2013), Smoothness and uniqueness in ridge function representation](https://doi.org/10.1016/j.indag.2012.10.004). Proposition 3.1 gives the precise degree bound q − 2 for a vanishing sum in q pairwise nonparallel directions. Theorem 8.1 applies it separately to the two parities and writes the remaining polynomial cancellation as tensor equations.
- [P. M. Anselone and J. Korevaar (1964), Translation invariant subspaces of finite dimension](https://doi.org/10.1090/S0002-9939-1964-0169048-7). Their classification by exponential polynomials becomes the finite dilation-span classification in ACT.1c under s = exp(x). One finite relation between translates need not imply finite-dimensional span.
- [Didier Sornette (1998), Discrete scale invariance and complex dimensions](https://arxiv.org/abs/cond-mat/9707012). The review explains log-periodic modulation of power laws under discrete rescaling. ACT.1e and Exercise 3.1 turn that known symmetry into explicit invisible signed contrasts.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). Theorems 2–5 use finite differences and obtain strict positivity without biases under a nonproportionality hypothesis. The same-line radial relations treated here fall outside that hypothesis.
- [Ferrone and Oussa (2012 preprint), Linear Independence of a Finite Set of Dilations by a One-Parameter Matrix Lie Group](https://arxiv.org/abs/1210.6825). Corollary 15 treats continuous $L^p$ functions under the paper’s group hypotheses. Theorem 8.2 uses an expansion at zero and allows growth at infinity. For example, $e^{-1/s^2}$ tends to 1 at infinity and lies outside every finite $L^p$ on the positive half-line.
- [Leyang Zhang (2024), Linear Independence of Generalized Neurons and Related Functions](https://arxiv.org/html/2410.03693v1#S5.SS1). Sections 5.1 and 5.2 give conditions for linear independence. To compare with our table, fix the input points and vary the weight. A nonzero assignment of signed masses that vanishes at every weight gives a linear dependence. Theorem 8.2 asks when dilations on a single half-line can combine to give a polynomial.
- [Leyang Zhang, Yaoyu Zhang and Tao Luo (2023), Geometry and Local Recovery of Global Minima of Two-layer Neural Networks at Overparameterization](https://arxiv.org/abs/2309.00508). The analytic activation assumptions and associated neuron independence argument already exploit infinitely many nonzero Taylor coefficients of both parities. Theorem 8.2 treats a single half-line profile with a full asymptotic expansion and also handles flat remainders.

---

## Chapter 9 · What Biases and Gates Change
### *Moving the hinge, multiplying features and adding a layer*

[Sources and contributions](#sources-and-contributions-for-chapter-9)

Return to the two batches $(1,3)$ and $(2,2)$. A ReLU at zero gives the same average for both. Move the hinge to 2. Now $(x-2)_+$ returns $(0,1)$ on the first batch and $(0,0)$ on the second. The averages differ by $1/2$.

Could we have reached the same result by stacking more ReLU layers with no bias? What if we multiplied the original output by $x$? The answers depend on which parts of the input geometry these operations preserve.

#### Moving a threshold between two projections

Appending one coordinate lets us write the affine input as a dot product,

$$w^\top v+b=(w,b)^\top(v,1).$$

This is **affine lifting**. The points 1 and 2 on the same ray become $(1,1)$ and $(2,1)$ on different lines through zero. In general, $(v_2,1)=\lambda(v_1,1)$ forces $\lambda=1$ and $v_2=v_1$. Even the old origin moves to a nonzero point.

> **Badges:** `[PROVED]`

Each lifted line now contains just one data point. A continuous nonpolynomial activation must have at least one nonpolynomial centered parity part on $\mathbb R$. On any line with nonzero mass, a single rescaled copy of that part would have to be a polynomial by Theorem 8.1. This is impossible. Thus on every finite set,

$$\bigcap_{b\in\mathbb R} K_{\phi(\cdot+b)}(V)=\{0\}.$$

This conclusion allows the weights and biases to vary independently. It says that for each nonzero contrast some choice of parameters works. It also follows on finite sets from the [nonpolynomial approximation theorem](https://doi.org/10.1016/S0893-6080%2805%2980131-5). Fixing the bias changes the question.

#### Does a single fixed bias suffice?

Set $\psi_b(s)=\phi(s+b)$ and apply the Chapter 8 tests to that curve. For sine,

$$\sin(s+b)=\sin b\cos s+\cos b\sin s.$$

On $V_7=\{-3,-2,-1,0,1,2,3\}$ the even part supplies a constant and three pair sums when $\sin b\ne0$. The odd part supplies three differences when $\cos b\ne0$.

| Fixed bias | Contributions | Rank |
|---|---|---:|
| $0.3$ | Constant, pair sums and pair differences | 7 |
| $\pi/2$ | Constant and pair sums | 4 |
| $\pi$ | Pair differences | 3 |

For a ReLU with $b>0$, both centered parity parts are linear or constant near zero and change formula at $s=b$ on the positive half-line. Both pass the DIP test. The value at zero is $b$, so this one fixed bias works on every finite set with unrestricted weights. For $b<0$ both parts still change formula, but the origin gives zero. Only its mass is invisible.

<!-- PROOF_START: When a fixed shift works on every finite set -->
For a continuous activation the condition is $\phi(b)\ne0$ together with DIP on $\mathbb R$ for both centered parity profiles of $\psi_b$. Sufficiency follows from Theorem 8.1. Necessity of $\phi(b)\ne0$ follows by testing the origin.

Suppose one profile $f$ fails DIP. There are distinct positive $r_i$ and a nontrivial relation $\sum_i a_i f(r_i s)=P(s)$ with $P$ a polynomial of degree at most $m$, where we can take $m=0$ if $P=0$. Apply $\prod_{j=0}^{m}(D_2-2^j I)$ to both sides, with $D_2 h(s)=h(2s)$. Each factor removes a power of $s$. The resulting left side is a sum of dilations equal to zero. The largest radius with nonzero coefficient contributes a unique largest new dilation, so the relation remains nontrivial.

After combining equal radii, the new coefficients sum to zero because the product contains $D_2-I$. For an even profile, split each coefficient equally between the two ends of its diameter. For an odd profile, put half at one end and its negative at the other. These masses have zero total, the other parity cancels and the selected profile gives zero. Separation therefore fails on the constructed set. A particular prescribed set may still admit separation.
<!-- PROOF_END -->

#### The extra measurement supplied by a gate

First try a multiplication on the opening example. Along the positive ray, $x\operatorname{ReLU}(x)=x^2$. The signed reading changes from $1-4+3=0$ to $1-8+9=2$.

For a general gate $g$, the same calculation works by moving the factor onto the mass,

$$\sum_v t_v\,g(v)\phi(w^\top v)=\sum_v (g(v)t_v)\phi(w^\top v).$$

> **Badges:** `[PROVED]`

The gating pullback (`silent_gate_iff` in Lean) lets us use the old activation test with new masses. Write $g_u(v)=u^\top v$ and $(g_u\odot t)_v=g_u(v)t_v$. The gate changes sign at the opposite point, so

$$P_v(g_u\odot t)=(u^\top v)D_v(t),\qquad D_v(g_u\odot t)=(u^\top v)P_v(t).$$

Its first moment is $M_1(g_u\odot t)=M_2(t)u$, where $M_2(t)=\sum_v t_v vv^\top$. More generally, a linear gate contracts one index of the next higher moment with $u$.

A bias-free SwiGLU unit multiplies SiLU by this linear gate, as in [Shazeer’s formulas](https://arxiv.org/pdf/2002.05202#page=2). GEGLU uses GELU in its place. The ungated families test $P$ and $M_1$. With $u$ and $w$ varying independently, their gated versions therefore test $D$ and $M_2$. For a single fixed $u$ the weaker conditions $(u^\top v)D_v=0$ for every pair and $M_2u=0$ suffice and are necessary.

What if the network keeps both the ungated and gated features? Suppose an antipodal pair passes the two sum tests $P_v(t)=P_v(g\odot t)=0$. When can either mass be nonzero?

<!-- PROOF_START: Solve the two equations for one pair -->
The equations are $t_v+t_{-v}=0$ and $g(v)t_v+g(-v)t_{-v}=0$. Substitution gives $(g(v)-g(-v))t_v=0$. If the gate takes different values at the two ends, both masses vanish. If it takes equal values, the second equation adds no restriction on this pair.

On a finite set we can choose $u$ outside the finitely many hyperplanes $u^\top v=0$ for nonzero $v$. The ungated SiLU family together with this one fixed gate applied to the same family then tests every nonzero mass (`antipodal_complement_sum` in Lean). The analogous calculation for pair differences is `antipodal_complement_diff`. At the origin SiLU still returns zero.
<!-- PROOF_END -->

#### Can the SwiGLU and ELU rows disagree?

The squared ReLU, SwiGLU and ELU rows of [Figure 8.3](https://localsymmetry.github.io/hidden-information-book/ch08.html#fig-activation_atlas) agree on all five patterns. Try constructing a sixth pattern that a SwiGLU misses but an ELU sees.

Use the same five positions as the ring in Chapter 7. Keep opposite masses equal and put $+1$ at both outer points. What inner mass $a$ makes the second moment zero? What center mass $c$ keeps the total at zero?

| Position | $-2$ | $-1$ | $0$ | $1$ | $2$ |
|---|---:|---:|---:|---:|---:|
| Mass | $1$ | $a$ | $c$ | $a$ | $1$ |

<!-- PROOF_START: Fill in the three missing masses -->
> **Badges:** `[COUNTEREXAMPLE]`

The second moment is $8+2a$, so $a=-4$. The total is $2+2a+c$, giving $c=6$. Every antipodal difference already vanishes. Thus the weights $(1,-4,6,-4,1)$ are silent for every SwiGLU.

An ELU with parameter 1 and unit weight reads

$$(e^{-2}-1)-4(e^{-1}-1)-4+2=1+e^{-2}-4e^{-1}\approx-0.33618.$$

Squared ReLU also misses this contrast. On each ray the outer mass contributes $4$ times the response at the inner point, exactly canceling the inner mass of $-4$.

Now reverse just the signs on the right and set the center to zero. The masses in order are $(1,-4,0,4,-1)$. Each ray still balances for squared ReLU. The antipodal differences are now $8$ and $-2$, so SwiGLU sees the contrast. In fact $F(x)=x\operatorname{SiLU}(x)$ gives $4\tanh(1/2)-4\tanh(1)\approx-1.19791$. Even the identity responds, with first moment 4.

On these five positions we have proved strict inclusions,

$$K_{\rm ELU}\subsetneq K_{\rm SwiGLU}\subsetneq K_{\rm ReLU^2}.$$

ELU misses only the origin, which both other families miss too. Any contrast silent for SwiGLU has $M_2=0$ and every $D_v=0$, so it passes both tests for squared ReLU. The two examples show that neither inclusion can be reversed.
<!-- PROOF_END -->

#### A second hidden layer

One ReLU layer missed the two triangles in [Figure 7.3](https://localsymmetry.github.io/hidden-information-book/ch07.html#fig-geometry). A second layer can distinguish them. It can make a narrow sector that contains just the vertex $(1,0)$.

<!-- FIG:ray_wall -->

Every linear layer and every ReLU satisfies $F(rx)=rF(x)$ for $r\ge0$. This positive homogeneity survives composition (`pos_homog_comp` in Lean). On a ray with unit direction $u$ the total response is therefore

$$\sum_{r>0} t_{ru}F(ru)=F(u)\sum_{r>0} r\,t_{ru}.$$

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

If each weighted ray sum vanishes, every bias-free ReLU network built from these layers is silent (`pos_homog_ray_blind`). In particular the two opening batches remain indistinguishable by their mean outputs at any depth. The five-layer calculation in `labs/verify_unified_theory_lab.py` checks the doubling identity on two opposite rays.

<!-- PROOF_START: How to isolate any one of finitely many rays -->
Choose the desired unit direction $u$ and an orthonormal basis $e_1,\ldots,e_{d-1}$ of its perpendicular space. Consider

$$F(x)=\left(u^\top x-C\sum_{j=1}^{d-1}|e_j^\top x|\right)_+.$$

On $u$ the answer is 1 and on $-u$ it is zero. Every other represented unit direction has a strictly positive sum of absolute projections. Choose $C$ larger than the finitely many ratios of positive $u$-projection to that sum. Then the output is zero on every other represented ray.

The first hidden layer computes positive and negative parts of each projection, using both signs of each weight vector. Their sums give absolute values and their differences give signed projections. The second layer computes the displayed ReLU. Thus two hidden layers of sufficient width can test each ray sum separately, even when different lines' first moments cancel.
<!-- PROOF_END -->

For SiLU or GELU two hidden layers suffice to test every nonzero point. Choose $w$ so that the projections $p_v=w^\top v$ are distinct and nonzero on the nonzero inputs. Again we need only avoid finitely many hyperplanes. The first layer returns

$$\bigl(\phi(p_v),\phi(-p_v)\bigr).$$

The difference of the coordinates equals $p_v$, so these vectors are distinct. Their sum is strictly positive for $p_v\ne0$, so no two are antipodes. Each pair sum in the second layer now contains just one mass. Chapter 8 shows that the second layer can detect every such sum.

These are existence results. A very small positive bias suffices for the ReLU argument with unrestricted weights. If we sample the weights on a grid, we may miss every weight that separates the opening batches. Chapter 10 computes the width of that interval.

#### A trained network with a blind spot

So far we have chosen the points and the weights. Now let a network choose its own weights on real images. Does a blind spot ever limit what it can learn?

Show a network images of two different handwritten digits, A and B. Ask whether A shows the larger digit. A natural design subtracts the images and scores $x=A-B$. A positive score means yes. Swapping the images turns $x$ into $-x$ and must reverse the answer. Since a zero input should give a zero score, it is tempting to drop the biases.

Use one hidden layer of ReLU units with no bias. How much will it improve on logistic regression, which has no hidden layer at all? Guess before you read the table.

Chapter 7 gives the answer. ReLU is $s/2$ plus an even function, so the whole network computes $f(x)=L(x)+E(x)$ with $L$ linear and $E(-x)=E(x)$. The answers we want are odd. The even part pushes both orders of a pair toward the *same* answer, so whatever it does for one order it undoes for the other. SiLU and GELU also have odd part $s/2$, so the same argument applies to them.

<!-- PROOF_START: Why the even part cannot lower the loss -->
Take one question $x$ with the correct sign $y=\pm1$. The swapped question is $-x$ with sign $-y$. Write $\ell(m)=\log(1+e^{-m})$ for the logistic loss at margin $m$. The two margins are $yL(x)+yE(x)$ and $yL(x)-yE(x)$. Since $\ell$ is convex, their average loss is at least the loss at the average margin,
$$\frac{\ell(yL+yE)+\ell(yL-yE)}2\ge\ell(yL).$$
Delete the even part and the loss on the two orders cannot rise. What remains is a linear rule. So if every question appears in both orders, then for each network of this kind some linear rule has a training loss at least as low. The width of the hidden layer never enters.
<!-- PROOF_END -->

> **Badges:** `[EMPIRICAL]`

We trained nine models, with ten random starts each. The pairs came from 1,200 images for training and 597 other images for testing. Every pair appeared in both orders. Lower loss is better. The table gives medians on 5,000 test pairs.

| Model | Log loss | Right | Right in both orders |
|---|---:|---:|---:|
| Logistic regression, no hidden layer | 0.427 | 80.4% | 80.4% |
| 64 ReLU units, no bias | 0.429 | 80.2% | 79.3% |
| 256 ReLU units, no bias | 0.430 | 80.2% | 79.5% |
| 64 SiLU units, no bias | 0.429 | 80.2% | 79.8% |
| 64 GELU units, no bias | 0.429 | 80.2% | 79.7% |
| 64 ReLU units with biases | 0.227 | 90.8% | 89.3% |
| Two ReLU layers, no bias | 0.186 | 93.1% | 90.8% |
| 64 tanh units, no bias | 0.190 | 92.8% | 92.8% |
| 32 SwiGLU units, no bias | 0.182 | 93.7% | 92.5% |

**Four networks learned nothing from their hidden layer.** They match logistic regression, and four times as many units did not help. Each way out from this part worked. Adding biases, adding a layer, using a curve with a bent odd part or adding a gate cut the loss to about half. Those four networks have nearly the same number of weights as the 64-unit networks that failed.

**When should you check for this?** Check whenever swapping two items negates the input and must reverse the answer. Comparing two items by the difference of their features is the usual case. If the network has one hidden layer with no biases and no gates, fit logistic regression to the same inputs. If it does as well, the hidden layer is not helping.

This is one small dataset and a set of small networks. The argument in the box is general, but the sizes of the gains belong to this experiment. [Run it or inspect all ninety fits](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/comparison).

#### Sources and contributions for Chapter 9

**What we contribute.** We use signed masses to compare a fixed shift with variable bias and a fixed gate with an entire family of linear gates. Pairing a first-layer feature with its reflected feature also gives a short separation proof for two bias-free SiLU or GELU layers. A digit comparison shows the same restriction in nine trained models.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Variable bias | [Leshno and colleagues](https://doi.org/10.1016/S0893-6080%2805%2980131-5) | Lift the finite point set by one coordinate |
| Fixed shift | [Ridge uniqueness](https://doi.org/10.1016/j.indag.2012.10.004) | Test both parity profiles and the value at the origin |
| Linear gate | [GLU](https://proceedings.mlr.press/v70/dauphin17a/dauphin17a.pdf) and [SwiGLU](https://arxiv.org/pdf/2002.05202#page=2) | Identify the antipodal sums and moments that change after gating |
| Depth | [Positive homogeneity](https://arxiv.org/pdf/2308.02836#page=6) | Isolate a chosen ray with a finite two-layer network |
| Training on swapped pairs | [Zhang, Saxe and Latham](https://arxiv.org/abs/2406.12615) | Extend the linear limit to SiLU and GELU and test four ways out on handwritten digits |

[Derivations and checks for Chapter 9](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/09.md)

##### Earlier and related work

- [Moshe Leshno, Vladimir Ya. Lin, Allan Pinkus and Shimon Schocken (1993), Multilayer feedforward networks with a nonpolynomial activation function can approximate any function](https://doi.org/10.1016/S0893-6080%2805%2980131-5). The main density theorem with variable thresholds implies separation on any finite set for continuous nonpolynomial activations. With only finitely many points, a dense linear subspace of the response vectors already spans the whole space.
- [Luís Carvalho, João L. Costa, José Mourão and Gonçalo Oliveira (2024), The Positivity of the Neural Tangent Kernel](https://arxiv.org/abs/2404.12928). The discussion after Theorem 2 explicitly appends a constant coordinate to make distinct inputs nonproportional. This is the lifting used in ACT.2a. A fixed offset gives a different family of probes.
- [Yann N. Dauphin, Angela Fan, Michael Auli and David Grangier (2017), Language Modeling with Gated Convolutional Networks](https://proceedings.mlr.press/v70/dauphin17a.html). Section 2 introduces the gated linear unit as a product of two branches. The multiplication of the signed masses by a fixed gate is the dual description of that operation.
- [Yedi Zhang, Andrew Saxe and Peter E. Latham (2025), When Are Bias-Free ReLU Networks Effectively Linear Networks?](https://arxiv.org/abs/2406.12615). The authors show that a bias-free ReLU network with one hidden layer can express no odd function except a linear one. They also study when such networks train like linear ones on symmetric data. The digit comparison is an example of that setting.
- [Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). The source of the images. We compare pairs of images from the copy in scikit-learn.
- [Noam Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). The GLU variants include GEGLU and SwiGLU. The chapter analyzes their bias-free form with independently variable linear projections.
- [Stefan Bamberger, Reinhard Heckel and Felix Krahmer (2023), Approximating Positive Homogeneous Functions with Scale Invariant Neural Networks](https://arxiv.org/abs/2308.02836). Theorem 2.5 covers the approximation of continuous positively homogeneous functions with at least two hidden layers, including bias-free ReLU. On a finite set this gives separation between distinct oriented rays subject to the homogeneity constraint.

---

## Chapter 10 · Why a Weak Signal Is Easy to Miss
### *Probe gain, rare inputs, small biases and RMSNorm*

[Sources and contributions](#sources-and-contributions-for-chapter-10)

Give a ReLU a fixed bias of $0.01$. Try weights $0,\pm0.02,\pm0.04,\ldots$ on the batches $(1,3)$ and $(2,2)$. Every weight in that list gives equal averages. But at $w=-0.005$ the first batch gives outputs $(0.005,0)$ and the second gives $(0,0)$.

Chapter 9 says a separating weight exists. To find it we need to know how wide a range of weights works. To use it on noisy data we also need to know how large the response is relative to variation in the measurements.

#### The width of the useful interval

For $b>0$ write $w=-bu$. The signed reading from the three points is

$$A_b t(-bu)=b\bigl[(1-u)_+-2(1-2u)_++(1-3u)_+\bigr].$$

As $u$ increases the three arguments cross zero at $1/3$, $1/2$ and 1. Checking which terms remain gives

| Value of $u$ | Reading divided by $b$ |
|---|---:|
| $u\le1/3$ | $0$ |
| $1/3<u\le1/2$ | $3u-1$ |
| $1/2<u<1$ | $1-u$ |
| $u\ge1$ | $0$ |

> **Badges:** `[PROVED]`

The reading is a triangle of height $b/2$ over $-b<w<-b/3$. For a uniform draw from $[-1,1]$ and $0<b\le1$, the chance of hitting it is $b/3$. At $b=0.01$ that is one draw in 300 on average. A grid can miss it indefinitely.

If the weights are drawn independently, the chance that all $m$ miss is $(1-b/3)^m$. At $b=0.01$ it takes 898 draws to get the miss probability below 5%. A fixed grid can keep missing forever.

Halve $b$. What happens to the mean square of the raw reading under the same uniform draw?

<!-- PROOF_START: Integrate the two sides of the triangle -->
The width halves and the height halves. The square of the height drops by a factor of four, giving an eightfold decrease overall. The two sides contribute

$$I_1=\int_{1/3}^{1/2}(3u-1)^2\,du=\frac{1}{72},$$
$$I_2=\int_{1/2}^{1}(1-u)^2\,du=\frac{1}{24}.$$

Substituting $w=-bu$ contributes one more factor of $b$. The uniform density is $1/2$, so

$$\mathbb E_w |A_b t(w)|^2=\frac{b^3}{2}(I_1+I_2)=\frac{b^3}{36}.$$

The root mean square is $b^{3/2}/6$. This calculation uses the signed counts $(1,-2,1)$. Using the difference of the two averages would halve the reading.
<!-- PROOF_END -->

#### Best fit with one probe

If we multiply every observation from a probe by 10, its covariance with the target scales by 10 and its variance by 100. Squared correlation stays fixed. We use this **normalized gain** to compare probes measured in different units.

Fix $n$ design points and use $\langle u,v\rangle=n^{-1}\sum_i u_i v_i$. Center the target $g$ and scale it to variance one. Do the same for a nonconstant feature $h_\omega(X)=\phi(w^\top X+b)$, where $\omega=(w,b)$. Call the resulting feature $a_\omega$. Its gain on the target is

$$G_\omega(g)=\langle g,a_\omega\rangle^2.$$

The average gain for probes drawn from a law $\mu$ is $\langle g,C_\phi g\rangle$, where the operator $C_\phi$ averages projections onto their directions,

$$C_\phi g=\mathbb E_{\omega\sim\mu}\big[a_\omega\langle a_\omega,g\rangle\big].$$

For a sample interpretation, suppose $Y_i=\theta g_i+\varepsilon_i$. Given the design, take independent mean-zero errors of variance $\sigma^2>0$. Choose a probe independently of these errors and compute $\langle a_\omega,Y\rangle$. Conditional on the probe, its mean is $\theta\langle a_\omega,g\rangle$ and its variance is $\sigma^2\sum_i a_{\omega,i}^2/n^2=\sigma^2/n$. Thus its squared signal-to-noise ratio is $n\theta^2G_\omega(g)/\sigma^2$. If we select the probe by searching for a large correlation on these same noisy responses, that variance calculation no longer justifies the selection.

<!-- PROOF_START: How a small bias affects the weakest contrast on seven points -->
Give $V_7=\{-3,\ldots,3\}$ and $w\in[-1,1]$ their uniform laws. Write $A_bt(w)=\sum_{x\in V_7}t_x(wx+b)_+$, with Euclidean input norm and root mean square output norm. Let $C_b$ be the preceding operator for ReLU at fixed bias $b$, standardizing each feature over $V_7$ and ignoring $w=0$ of measure zero. As $b\downarrow0$,

$$s_{\min}(A_b)=\Theta(b^{3/2}),\qquad \lambda_{\min}(C_b|_{\mathbf 1^\perp})=\Theta(b).$$

For the upper bounds use the opening contrast, extended by zeros on the other points and rescaled to unit norm in each calculation. Its raw squared reading averages to a constant times $b^3$. The standardized reading also vanishes outside the same interval because the contrast has zero total. Inside, normalized gain is at most 1. The interval has probability $b/3$.

To get lower bounds, restrict the weights to $|w|\le 2b$. Set $s=w/b$. On $[-2,2]$ the seven functions $(1+sx)_+$ are linearly independent. Six have distinct interior corners, so a zero combination must have zero coefficient at each slope change. The seventh is constant. Their Gram matrix is positive definite, with a smallest eigenvalue independent of $b$. A factor $b^2$ from squaring the amplitude and $b$ from the interval length give the raw lower bound.

Standardizing removes the common factor $b$ in the amplitude. Centering projects the feature vectors onto the space of zero-total contrasts, which they still span. The resulting Gram matrix is positive definite there, so the remaining interval factor gives a lower bound of order $b$.

On a symmetric grid of step $\Delta$ containing zero and at least two positive weights, the raw rank is exactly five for $0<b\le\Delta$. For $w>0$ the vector is $wx_+ + b\mathbf1_{x\ge0}$, and two such weights span both terms. Negative weights give $(-x)_+$ and $\mathbf1_{x\le0}$. Zero adds the constant vector. These five vectors are independent on $V_7$, as can be checked first on the positive points, then the negative points, then zero.
<!-- PROOF_END -->

#### Three targets on the same three points

Let $X$ be uniform on $\{-1,0,1\}$. A probe $h$ takes only three values. Its slope and bend are

$$A=\frac{h(1)-h(-1)}{2},\qquad B=\frac{h(1)+h(-1)}2-h(0).$$

On these points $h(X)=h(0)+AX+BX^2$. The centered directions $X$ and $X^2-2/3$ are orthogonal with variances $2/3$ and $2/9$. The third target, $\mathbf1_{X=1}$, equals $(X+X^2)/2$. For any nonconstant probe put $D=3A^2+B^2$. Squared correlations with the three targets are

$$\rho_{\rm odd}^2=\frac{3A^2}{D},\qquad \rho_{\rm even}^2=\frac{B^2}{D},\qquad \rho_{\rm right}^2=\frac{(3A+B)^2}{4D}.$$

> **Badges:** `[PROVED]` · `[NUMERICALLY CHECKED]`

ReLU has $A=B=1/2$, so $D=1$. That gives $3/4$ for the slope, $1/4$ for the bend and 1 for the right endpoint. Lean checks the three identities in `three_point_identities`.

| Probe at unit weight | Odd | Even | Right endpoint |
|---|---:|---:|---:|
| ReLU | 0.7500 | 0.2500 | **1.0000** |
| tanh or sigmoid | **1.0000** | 0.0000 | 0.7500 |
| SiLU | 0.9335 | 0.0665 | 0.9325 |
| GELU | 0.8655 | 0.1345 | 0.9782 |
| SwiGLU, $X\operatorname{SiLU}(X)$ | 0.3905 | 0.6095 | 0.8677 |
| Square, $X^2$ | 0.0000 | **1.0000** | 0.2500 |

The odd and even scores add to one because they partition the variance of the centered probe. The last column asks about a different direction in that same plane.

#### What can one percent of the inputs change?

Give $X$ a random sign independent of its magnitude. Use both signs equally often, and set $|X|=1$ with probability $1-\eta$ and $|X|=R$ with probability $\eta=0.01$. At $R=100$ the rare group contributes 100 to the second moment while the rest contributes $0.99$.

> **Badges:** `[PROVED]`

For the target $\operatorname{sign}(X)$, put $m_j=\mathbb E|X|^j$. ReLU has mean $m_1/2$, second moment $m_2/2$ and covariance $m_1/2$ with the sign. Therefore

$$\rho_{\rm ReLU}^2=\frac{m_1^2}{2m_2-m_1^2}\longrightarrow\frac{\eta}{2-\eta}\quad(R\to\infty).$$

The odd probe $\tanh(aX)$ has squared correlation $(\mathbb E\tanh(a|X|))^2/\mathbb E[\tanh^2(a|X|)]$. As $a$ and $R$ both tend to infinity this approaches 1. The ratio of squared correlations approaches $(2-\eta)/\eta=199$.

At slope one and $R=100$ the ratio is about 50. Change the target to centered magnitude and the same tanh probe has correlation zero by symmetry. ReLU still responds. [Problem 3.3](https://localsymmetry.github.io/hidden-information-book/part3-problems.html#problem-3-3) computes both comparisons.

#### The turn of a short key

[Qwen3](https://arxiv.org/pdf/2505.09388#page=3) normalizes queries and keys. This is a different use of normalization from standardizing an entire feature across inputs. For a key $k$ in dimension $d$, write RMSNorm before its learned gains as

$$N(k)=\frac{k}{r(k)},\qquad r(k)=\sqrt{\|k\|_2^2/d+\epsilon}.$$

For $r(k)>0$, a small step $h$ changes the denominator to first order by $Dr(k)h=k^\top h/(d\,r(k))$. The quotient rule gives the Jacobian

$$DN(k)=\frac{I}{r(k)}-\frac{kk^\top}{d\,r(k)^3}.$$

For a tangent step $k^\top h=0$, so only the first term acts. For a radial step parallel to $k$, the two terms nearly cancel when $\epsilon$ is small relative to $\|k\|^2/d$. The remaining gain is $\epsilon/r(k)^3$.

<!-- FIG:fig05_outliers_rmsnorm -->

A learned gain vector $\gamma$ changes the derivative to $\operatorname{diag}(\gamma)DN(k)$. To assess the effect on attention, follow the perturbation one step further. With a fixed query $q$, the first-order change of its dot product with the normalized key is $q^\top\operatorname{diag}(\gamma)DN(k)h$. Even an amplified error can be perpendicular to that query. [Chapter 17](https://localsymmetry.github.io/hidden-information-book/ch17.html) measures how much the output actually changes.

#### Sources and contributions for Chapter 10

**What we contribute.** We compare the same probes on three-point targets and a symmetric outlier mixture, then contrast continuous weights with a finite grid in a seven-point ReLU example. These calculations distinguish a weak but visible contrast from a contrast lost by discretization.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Narrow response | [Random feature sampling](https://jmlr.org/papers/v18/15-178.html) | Compute the hit probability and integrated square of one contrast |
| Three-point targets | [Odd and even components](https://arxiv.org/pdf/2406.12615#page=4) | Compare squared correlations for slope, bend and endpoint |
| Normalized keys | [RMSNorm, Eq. 4](https://arxiv.org/pdf/1910.07467#page=3) and [Qwen3, §2](https://arxiv.org/pdf/2505.09388#page=3) | Separate tangential changes from radial changes |

[Derivations and checks for Chapter 10](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/10.md)

##### Earlier and related work

- [Francis Bach (2017), On the Equivalence between Kernel Quadrature Rules and Random Feature Expansions](https://jmlr.org/papers/v18/15-178.html). Section 2, especially the integral-operator factorization on page 5, gives the operator construction for random features. The chapter applies it to centered, variance-normalized scalar probes.
- [Biao Zhang and Rico Sennrich (2019), Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). The RMSNorm definition and its gradient analysis precede this exercise. The displayed Jacobian differentiates the stabilized map before the learned gain.
- [Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar and Yuxuan Chen (2020), Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245). The attention modification normalizes queries and keys by their Euclidean lengths with a learned logit scale. It provides context for angular sensitivity. Its scaling differs from the stabilized RMS map in Exercise 3.4.
- [Mostafa Dehghani et al. (2023), Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442). The query-key normalization intervention uses LayerNorm for training stability. An RMS-only Jacobian applies to architectures that specifically use RMS normalization.
- [Qwen Team (2025), Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). Section 2 describes Qwen3 pre-normalization and QK-Norm. The trace share and quantization effects in Chapter 17 belong to the book’s own experiment.

---

## Chapter 11 · Curvature, Frequencies, and Hidden Interactions
### *Hinge responses, Hermite polynomials and Walsh coefficients*

[Sources and contributions](#sources-and-contributions-for-chapter-11)

In Chapter 10 we varied the weight and held a tiny bias fixed. This time hold the weight at 1 and slide the hinge of $(x-s)_+$ to the right. Follow the difference between the two batches from Chapter 7 as each input crosses the hinge.

<!-- FIG:hinge_sweep -->

The difference of the two batch totals is a tent,

$$H(s)=(1-s)_+-2(2-s)_++(3-s)_+=(1-|s-2|)_+.$$

Direct substitution for the square function confirms the prediction in the figure, $1^2-2(2^2)+3^2=2$. For a curve whose second derivative varies across the tent, we must weight each strip of area separately.

#### Area weighted by curvature

Choose a direction $w$ and project each input to $z=w^\top x$. Denote the resulting signed masses by $\nu_w$. For finite data, integrating against $\nu_w$ means summing with those weights. Suppose the total mass and first projected moment vanish,

$$\int d\nu_w=0,\qquad \int z\,d\nu_w(z)=0.$$

Take $a$ below all projected points. For a twice continuously differentiable activation, integrating twice gives

$$\phi(z)=\phi(a)+(z-a)\phi'(a)+\int_a^\infty (z-s)_+\phi''(s)\,ds.$$

> **Badges:** `[PROVED]`

The first two terms disappear in the signed sum. Interchanging the sum and the integral leaves the hinge response $H_w(s)=\int(z-s)_+\,d\nu_w(z)$ inside. Above the last point every hinge is zero. Below the first point every hinge is linear and the moment conditions make the sum zero. We may therefore extend the integral over the whole line,

$$\int \phi(z)\,d\nu_w(z)=\int H_w(s)\phi''(s)\,ds.$$

This is the order-two Peano kernel formula, applied here to each projection (Radon curvature transfer). It holds for compactly supported finite signed measures. At a corner include the jump in slope as a point mass. More generally, for a continuous activation whose distributional second derivative is a locally finite signed measure, the right side is $\int H_w(s)\,d\phi'(s)$. In the same sense $H_w''=\nu_w$.

| Activation | Curvature | Effect on a hinge sweep |
|---|---|---|
| ReLU with offset $b$ | Unit mass at $-b$ | Reads $H_w(-b)$ |
| Softplus | $\sigma'(s)$ | Averages with positive, symmetric weights |
| Sigmoid and tanh | Odd, negative for $s>0$ | Subtract opposite sides |
| GELU | $(2-s^2)\varphi(s)$ | Adds the center and subtracts the tails |
| Exponential | $e^s$ | Gives greater weight to larger projections |

> **Badges:** `[NUMERICALLY CHECKED]`

Here $\sigma$ is the logistic sigmoid and $\varphi$ the standard normal density. The third experiment in `labs/verify_unified_theory_lab.py` uses the [sixth pattern from Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html#can-the-swiglu-and-elu-rows-disagree). The masses $(1,-4,6,-4,1)$ give a piecewise linear sweep with heights $(0,1,-2,1,0)$ at $-2,-1,0,1,2$. The positive and negative areas cancel, so a constant curvature gives zero. Weight the sweep by the GELU curvature instead and the integral is about $-0.82176$. The script compares it with the direct signed sum.

For a sign check on the original three points, take the tent on $[1,3]$. The tanh curvature is strictly negative there. This explains the negative reading we computed in Chapter 7.

Move the three points two units left without changing their masses. What happens to the tanh and ReLU readings?

<!-- PROOF_START: Center the tent at zero -->
The tent becomes $(1-|s|)_+$. Its product with the odd tanh curvature is odd, so the integral is zero. ReLU samples the peak and gives 1. Direct evaluation at $-1,0,1$ agrees. An odd signed contrast with zero first moment has a different property. It gives zero against ReLU because the $|s|/2$ part cancels in opposite pairs and the $s/2$ part sums to zero.
<!-- PROOF_END -->

#### Degrees under a Gaussian input

When the inputs follow a known probability law, we can ask how a feature correlates with particular targets. For $X\sim\mathcal N(0,I_d)$ and $\|w\|=1$, the projection $Z=w^\top X$ is standard normal. Its first three orthonormal Hermite polynomials are

$$h_0(z)=1,\qquad h_1(z)=z,\qquad h_2(z)=(z^2-1)/\sqrt2.$$

For example, $\mathbb E Z^2=1$ and $\mathbb E Z^4=3$, so $Z^2-1$ is centered with variance 2. It is perpendicular to $Z$ by symmetry. The next direction is $h_3(z)=(z^3-3z)/\sqrt6$. Subtracting $3z$ removes the correlation of $z^3$ with $z$.

In general $h_k=\operatorname{He}_k/\sqrt{k!}$ using the probabilists' Hermite polynomials. Write $c_k=\mathbb E[\phi(Z)h_k(Z)]$. For a square-integrable probe and target the expansion gives

$$\mathbb E[g(X)\phi(Z)]=\sum_{k\ge0}c_k\,\mathbb E[g(X)h_k(Z)].$$

For a smooth probe, Gaussian integration by parts gives $c_k=\mathbb E[\phi^{(k)}(Z)]/\sqrt{k!}$ when the integrals exist and the boundary terms vanish. For ReLU, its linear odd part immediately gives $c_1=1/2$ and $c_3=c_5=\cdots=0$. Its even coefficients persist. For the sigmoid and tanh every positive even order vanishes and every odd order survives. The constant term is $1/2$ for the sigmoid and zero for tanh.

<!-- PROOF_START: Computing the ReLU coefficients -->
The standard normal density satisfies $\operatorname{He}_k(z)\varphi(z)=(-1)^k\varphi^{(k)}(z)$. On the positive half-line ReLU equals $z$. For $k\ge2$, integrating by parts gives

$$c_k=\frac{(-1)^k}{\sqrt{k!}}\int_0^\infty z\varphi^{(k)}(z)\,dz=\frac{(-1)^k\varphi^{(k-2)}(0)}{\sqrt{k!}}.$$

Odd derivatives at zero vanish. Expand $e^{-z^2/2}$ to read off the even derivatives. For $m\ge1$ this yields

$$c_{2m}=\frac{(-1)^{m-1}(2m-3)!!}{\sqrt{2\pi(2m)!}}.$$

The double factorial multiplies the positive odd integers through $2m-3$, with empty product 1. Stirling's formula gives $|c_{2m}|\asymp m^{-5/4}$. The constant term is $\mathbb E Z_+=1/\sqrt{2\pi}$. The formula and decay rate appear in [Zhou and Ge, Lemma A.1](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf#page=14).
<!-- PROOF_END -->

[Goel and colleagues, Remark A.11](https://arxiv.org/pdf/2006.12011#page=23) report numerical evidence for the odd sigmoid coefficients and leave their nonvanishing unproved there. The next calculation determines their signs.

<!-- PROOF_START: Why every odd sigmoid coefficient is nonzero -->
Odd symmetry after centering rules out even degrees. To check the odd degrees we use a Fourier integral. With $\widehat f(\xi)=\int e^{-i\xi x}f(x)\,dx$, substitute $u=\sigma(x)$. The beta integral gives

$$\widehat{\sigma'}(\xi)=\int_0^1 u^{-i\xi}(1-u)^{i\xi}\,du=|\Gamma(1+i\xi)|^2>0.$$

The gamma function has no zeros. Each pair of derivatives of $\sigma'$ multiplies its Fourier transform by $-\xi^2$. Averaging against the standard normal density then gives

$$\mathbb E[\sigma^{(2m+1)}(Z)]=\frac{(-1)^m}{2\pi}\int_{\mathbb R}\xi^{2m}\widehat{\sigma'}(\xi)e^{-\xi^2/2}\,d\xi.$$

The integral is strictly positive, so each odd coefficient is nonzero. Since $\tanh x=2\sigma(2x)-1$, its derivative also has a strictly positive Fourier transform and the same argument applies.
<!-- PROOF_END -->

Whitening alone sets the covariance. A fair random sign already has mean zero and variance one, yet $X^2=1$ identically. Its second Hermite direction vanishes. For binary inputs we return to the Walsh basis from [Chapter 4](https://localsymmetry.github.io/hidden-information-book/ch04.html).

#### A gate and a three-way interaction

On the uniform binary cube each $X_i$ is an independent random sign. The Walsh coefficient for a set $S$ is the average of the feature times $\chi_S(X)=\prod_{i\in S}X_i$. Averaging over one sign with its multiplier takes a finite difference,

$$\mathbb E_{X_i}[X_i\phi(z+w_i X_i)]=\frac{\phi(z+w_i)-\phi(z-w_i)}2=\delta_{w_i}\phi(z).$$

> **Badges:** `[PROVED]`

Repeat for all signs in $S$, then average over those left over,

$$\mathbb E[\chi_S(X)\phi(b+w^\top X)]
=\mathbb E_{X_{S^c}}\left[\left(\prod_{i\in S}\delta_{w_i}\right)\phi(z)\right],$$
where $z=b+\sum_{j\notin S}w_j X_j$.

Take $g=X_1X_2X_3$ and $T=X_1+X_2+X_3$. Group the eight rows by the sum.

| $T$ | Rows | $g$ | Combined contribution to $8\mathbb E[g\phi(aT)]$ |
|---:|---:|---:|---|
| $3$ | 1 | $+1$ | $\phi(3a)$ |
| $1$ | 3 | $-1$ | $-3\phi(a)$ |
| $-1$ | 3 | $+1$ | $3\phi(-a)$ |
| $-3$ | 1 | $-1$ | $-\phi(-3a)$ |

The even part cancels between opposite rows, and a linear odd part cancels between radii. This gives zero for ReLU and SiLU. For tanh the table gives

$$\mathbb E[g\tanh(aT)]=\frac{\tanh(3a)-3\tanh(a)}{4}=-2a^3+O(a^5).$$

Now give the probe one known factor, $X_1$, at unit scale. Multiplying by that factor changes $g$ to $X_2X_3$. Two of the four remaining inputs have $X_2+X_3=0$ and contribute nothing. The two equal-sign inputs each have probability $1/4$, so

$$\mathbb E[gX_1\operatorname{SiLU}(a(X_2+X_3))]=\frac a2\tanh(a)=\frac{a^2}{2}+O(a^4).$$

#### Check the coefficients by enumeration

This calculation repeats the three-point comparison in Chapter 10 and enumerates the eight binary inputs. Try halving $a$. Near zero the tanh coefficient should fall by a factor close to eight and the gated coefficient by a factor close to four.

```python
import itertools
import numpy as np
from scipy.special import expit

x = np.array([-1.0, 0.0, 1.0])
for name, h in [("ReLU", np.maximum(x, 0)), ("tanh", np.tanh(x)), ("SiLU", x * expit(x))]:
    A = (h[2] - h[0]) / 2
    B = (h[2] + h[0]) / 2 - h[1]
    den = 3 * A**2 + B**2
    print(f"{name:5s} | odd={3*A**2/den:.4f} | even={B**2/den:.4f} | right={(3*A+B)**2/(4*den):.4f}")

X = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
g = X.prod(axis=1)
T = X.sum(axis=1)
for a in (0.01, 0.005):
    z = a * (X[:, 1] + X[:, 2])
    c_relu = np.mean(g * np.maximum(a * T, 0))
    c_tanh = np.mean(g * np.tanh(a * T))
    c_swig = np.mean(g * X[:, 0] * z * expit(z))
    print(f"a={a:g} | ReLU={c_relu:.1e} | tanh={c_tanh:.2e} | SwiGLU={c_swig:.2e}")
    assert abs(c_relu) < 1e-15
    assert abs(c_tanh - (np.tanh(3*a) - 3*np.tanh(a))/4) < 1e-15
    assert abs(c_swig - a*np.tanh(a)/2) < 1e-15
```

> **Badges:** `[NUMERICALLY CHECKED]`

At $a=0.01$ the two nonzero coefficients are about $-2.00\times10^{-6}$ and $5.00\times10^{-5}$. At $a=0.005$ they are about $-2.50\times10^{-7}$ and $1.25\times10^{-5}$. The ReLU residual is within rounding error of zero.

Only the SiLU argument was scaled. Multiplying the $X_1$ branch by $a$ as well would restore a cubic leading term. These raw coefficients describe a probe with access to a useful input. How does a network learn such a direction in the first place? Chapter 12 studies that process.

#### Sources and contributions for Chapter 11

**What we contribute.** We use the hinge, Hermite and Walsh representations to ask which contrast a probe can detect. In the eight-row example, multiplying by a known parent variable changes the leading power of the raw parity coefficient from cubic for tanh to quadratic for the specified gated probe.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Curvature | [Peano’s integral formula, historical account](https://dolecki.perso.math.cnrs.fr/dolecki_greco_pro_Peano_II.pdf#page=11) | Turn a balanced projected contrast into an area calculation |
| Gaussian inputs | [Normalized Hermite basis](https://arxiv.org/pdf/1602.05897#page=15) and [ReLU coefficients](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf#page=14) | Use the sign of the Fourier transform of the logistic density |
| Binary inputs | [O’Donnell, Proposition 2.19](https://arxiv.org/pdf/2105.10386#page=47) | Evaluate one coefficient with and without an observed factor |

[Derivations and checks for Chapter 11](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/11.md)

##### Earlier and related work

- [Giuseppe Peano (1913), Resto nelle formule di quadratura espresso con un integrale definito](https://dolecki.perso.math.cnrs.fr/dolecki_greco_pro_Peano_II.pdf). Peano’s order-two kernel formula is the hinge integral in ACT.3d after the signed functional annihilates constants and linear terms. The link points to the historical account by Dolecki and Greco, page 12 and reference 48, which identifies the original, pp. 562–569.
- [Amit Daniely, Roy Frostig and Yoram Singer (2016), Toward Deeper Understanding of Neural Networks: The Power of Initialization and a Dual View on Expressivity](https://arxiv.org/abs/1602.05897). The normalized Hermite discussion on page 15 gives the orthonormal convention for Gaussian activation expansions. Correlating with a target keeps the signed coefficients. A dual kernel uses their squares.
- [Surbhi Goel, Sushrut Karmalkar and Adam Klivans (2019), Time/Accuracy Tradeoffs for Learning a ReLU with respect to Gaussian Marginals](https://arxiv.org/abs/1911.01462). Claim 1 computes the univariate ReLU Hermite coefficients. The odd orders above one vanish.
- [Surbhi Goel, Aravind Gollakota, Zhihan Jin, Sushrut Karmalkar and Adam Klivans (2020), Superpolynomial Lower Bounds for Learning One-Layer Neural Networks using Gradient Descent](https://arxiv.org/abs/2006.12011). Lemma A.2 reproduces the ReLU expansion. Remark A.11 explicitly leaves nonvanishing of every odd sigmoid coefficient unproved there. The Fourier calculation in the chapter supplies a separate justification.
- [Mo Zhou and Rong Ge (2024), How does Gradient Descent Learn Features – A Local Analysis for Regularized Two-Layer Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2024/file/527d9d8f89aec80d634e366a97f49ba8-Paper-Conference.pdf). Lemma A.1 gives the explicit ReLU coefficients and Stirling estimate. The exponent −5/4 concerns the nonzero even subsequence under orthonormal normalization.
- [Ryan O’Donnell (2014, revised 2021), Analysis of Boolean Functions](https://arxiv.org/abs/2105.10386). Definition 2.16 and Proposition 2.19 give the discrete derivative and its Fourier action. Iterating and averaging on the uniform cube yields the Walsh finite-difference formula used here.

---

## Part III Practice Problems & Worked Solutions
### *Activation kernels, gates, outliers and sensitivity*

The exercises use the methods and sources in [Chapter 7](https://localsymmetry.github.io/hidden-information-book/ch07.html#sources-and-contributions-for-chapter-7), [Chapter 8](https://localsymmetry.github.io/hidden-information-book/ch08.html#sources-and-contributions-for-chapter-8), [Chapter 9](https://localsymmetry.github.io/hidden-information-book/ch09.html#sources-and-contributions-for-chapter-9), [Chapter 10](https://localsymmetry.github.io/hidden-information-book/ch10.html#sources-and-contributions-for-chapter-10) and [Chapter 11](https://localsymmetry.github.io/hidden-information-book/ch11.html#sources-and-contributions-for-chapter-11). The numerical examples and worked solutions are Gnomon teaching materials.

<!-- PROBLEM_START: 3.1 | ★ Computation | Which radii can cancel? -->

For each activation find the even and odd parts and determine which signed masses $t$ give zero at every weight with no bias. Use Theorem 8.2 where its hypotheses hold. For the first and fourth functions, exhibit a nonzero contrast on just two points of one ray.

1. $\phi_1(s)=(s)_+^2$.
2. $\phi_2(s)=\log(1+e^s)-\log 2$, centered Softplus.
3. $\phi_3(s)=s$ for $s\ge0$ and $e^s-1$ for $s<0$, the ELU with parameter 1.
4. $\phi_4(s)=|s|^{3/2}\exp(\sin(2\pi\log_3|s|))$ for $s\ne0$, with $\phi_4(0)=0$.

For the last function, first compare radii 1 and 3. The full classification is an extension using Fourier series. Group radii whose ratios are integer powers of 3.

<!-- SOLUTION_START: Worked solution to Problem 3.1 -->
**1. Squared ReLU.** The even part is $s^2/2$, so the second moment $M_2=\sum_v t_v vv^\top$ must vanish. The odd part is $s|s|/2$. On each line with chosen unit direction $u$ we also need

$$\sum_{r>0} r^2(t_{ru}-t_{-ru})=0.$$

Together these conditions suffice. For any $v\ne0$, masses $4$ at $v$ and $-1$ at $2v$ cancel because $\phi_1(2s)=4\phi_1(s)$.

**2. Centered Softplus.** The identity $1+e^s=2e^{s/2}\cosh(s/2)$ gives odd part $s/2$ and even part $\log\cosh(s/2)$. The even part is smooth and nonpolynomial on the positive half-line. For example, its second derivative is positive and tends to zero, which no nonzero polynomial can do. The kernel therefore requires and is determined by $M_1=0$ and $P_v=0$ for every nonzero pair. On $\{\pm v,\pm2v,\pm3v\}$ this gives rank four, from three pair sums and one independent first moment.

**3. ELU.** For $s>0$ the even and odd parts are $(s+e^{-s}-1)/2$ and $(s-e^{-s}+1)/2$. Both extend smoothly to zero from the right. Both are nonpolynomial on the half-line, so every $P_v$ and every $D_v$ must be zero. Thus each nonzero point has zero mass. The rank on those same six points is six. A mass at zero remains free because $\phi_3(0)=0$.

**4. Log-periodic activation.** This function is even. It has no second-order integer-power expansion at zero. Increasing $\log_3 |s|$ by 1 leaves the sine unchanged, so $\phi_4(3s)=3\sqrt3\,\phi_4(s)$. Place $3\sqrt3$ at $v$ and $-1$ at $3v$.

On a line with unit direction $u$, group positive radii by $r\sim r'$ if $r/r'=3^j$ for some integer $j$. For each class $B$ the test is

$$\sum_{r\in B}r^{3/2}(t_{ru}+t_{-ru})=0.$$

The origin is free. To see why these tests suffice, divide the line profile for $s>0$ by $s^{3/2}$. Each group multiplies a single translate of $F(x)=\exp(\sin(2\pi x))$ in the coordinate $x=\log_3 s$, with the displayed sum as coefficient.

For necessity, Theorem 8.1 requires a polynomial line profile. Tripling its argument multiplies it by $3^{3/2}$, impossible for a nonzero polynomial with integer degrees. Thus the line profile is zero. To separate the translates, shift the sine by a quarter period to obtain cosine. With $z=e^{2\pi i x}$,

$$\exp(\cos(2\pi x))=\exp(z/2)\exp(z^{-1}/2).$$

Expanding the two exponentials gives a positive coefficient at every integer frequency. Shifting back multiplies these by phases of modulus one. If there are $m$ groups, taking frequencies $0,\ldots,m-1$ of the zero profile yields a Vandermonde system with distinct nodes $e^{2\pi i\log_3 r}$, one per group. Its only solution is zero. This also shows that arbitrarily many stretches with distinct phases are independent.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.2 | ★★ Proof | Multiplying a feature and stacking layers -->

**(a)** Let $g_u(x)=u^\top x$ and let $t$ assign signed masses on a finite set closed under negation. For $P_v(t)=t_v+t_{-v}$ and $D_v(t)=t_v-t_{-v}$, prove the gating identities

$$P_v(g_u\odot t)=(u^\top v)D_v(t),\qquad D_v(g_u\odot t)=(u^\top v)P_v(t).$$

Which odd contrasts can SwiGLU detect that an ungated SiLU misses? What restriction arises for a fixed $u$?

**(b)** Define $F_1(x)=W_1x$ and $F_j(x)=W_j\operatorname{ReLU}(F_{j-1}(x))$ for $2\le j\le L$. Allow arbitrary compatible widths and no biases. Prove by induction that $F_L(\lambda x)=\lambda F_L(x)$ for $\lambda\ge0$. Apply this to masses $+2$ at $v$ and $-1$ at $2v$.

<!-- SOLUTION_START: Worked solution to Problem 3.2 -->
**(a)** The gate has $g_u(-v)=-g_u(v)$. Substitution gives

$$P_v(g_u\odot t)=g_u(v)t_v-g_u(v)t_{-v}=g_u(v)D_v(t),$$

$$D_v(g_u\odot t)=g_u(v)t_v+g_u(v)t_{-v}=g_u(v)P_v(t).$$

An odd mass distribution with $M_1=0$ is silent for ungated SiLU. A nonzero difference on a pair with $u^\top v\ne0$ becomes a nonzero sum. The even SiLU profile is DIP, so some weight detects it. A fixed gate discards every pair perpendicular to $u$.

**(b)** The base case $F_1(x)=W_1x$ follows by linearity. Suppose the property holds for $F_{L-1}$. Since $(\lambda s)_+=\lambda(s)_+$ for $\lambda\ge0$,

$$F_L(\lambda x)=W_L\operatorname{ReLU}(\lambda F_{L-1}(x))=\lambda F_L(x).$$

The signed reading is $2F_L(v)-F_L(2v)=0$. Neither the induction nor the conclusion uses the layer widths.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.3 | ★★★ Comparison | When the preferred probe changes -->

**(a)** Let $X$ be uniform on $\{-1,0,1\}$ and take $g(X)=\mathbf1_{X=1}-1/3$. Compute the squared correlations of ReLU and tanh with $g$ at unit weight.

**(b)** Now give $X$ probabilities $0.495$ each at $\pm1$ and $0.005$ each at $\pm100$. Compute both squared correlations for the sign target $\operatorname{sign}(X)$ and then for the magnitude target $|X|-\mathbb E|X|$. Why does the first comparison differ from the limiting ratio 199 in Chapter 10?

**(c)** On the seven points $\{0,\pm e_1,\pm e_2,\pm e_3\}\subset\mathbb R^3$, consider the family $\sin(w^\top x+b)$ for unrestricted $w$. Explain the change in rank as the fixed offset goes from $0.3$ to $\pi/2$.

<!-- SOLUTION_START: Worked solution to Problem 3.3 -->
**(a)** ReLU gives $(0,0,1)$, exactly $g+1/3$, so the squared correlation is 1. For tanh write $t=\tanh(1)$. Its values $(-t,0,t)$ have variance $2t^2/3$ and covariance $t/3$ with $g$. Since $\operatorname{Var}(g)=2/9$, we get

$$\rho^2=\frac{(t/3)^2}{(2t^2/3)(2/9)}=\frac34.$$

**(b)** Set $m_1=\mathbb E|X|=1.99$ and $m_2=\mathbb E X^2=100.99$. The variance of $|X|$ is $m_2-m_1^2=97.0299$. ReLU has mean $0.995$ and variance $100.99/2-0.995^2=49.504975$. Its covariances with the two targets are $m_1/2=0.995$ and $(m_2-m_1^2)/2=48.51495$.

The tanh mean is zero by symmetry. Put $u=\tanh(1)$ and $v=\tanh(100)$. The covariance with sign is $0.99u+0.01v$, the variance is $0.99u^2+0.01v^2$, and the covariance with magnitude vanishes by oddness. Squaring and dividing by the relevant variances gives

| Target | ReLU | tanh |
|---|---:|---:|
| Sign | 0.0200 | 0.9990 |
| Centered magnitude | 0.4900 | 0.0000 |

For sign the ratio is about $49.96$ using unrounded values. Increasing the outlier magnitude to infinity while keeping the slope at one gives about $198.81$. To reach the limiting ratio 199 the probe must also saturate at the smaller magnitude.

**(c)** The shifted sine has even term $\sin b\cos s$ and odd term $\cos b\sin s$. At $b=0.3$ both factors are nonzero. The constant at the origin and the six functions $\cos w_i,\sin w_i$ for $i=1,2,3$ are independent, as one can see by varying one coordinate at a time. At $b=\pi/2$ each opposite pair gives the same cosine. Only the constant and three cosine directions remain. Rank falls from seven to four.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 3.4 | ★★★★ Application | Two directions of error and two smooth activations -->

**(a)** In dimension four let $N(k)=k/r(k)$ with $r(k)=\sqrt{\|k\|_2^2/4+\epsilon}$ and $\epsilon=10^{-6}$. At $k=(0.1,0,0,0)^\top$, compute the Jacobian. Compare the local gains $\|DN(k)e_2\|$ and $\|DN(k)e_1\|$ for the unit tangent and radial directions. What else would you need to predict the downstream effect on the attention sink in Chapter 17?

**(b)** For the hinge representation in Chapter 11, compute the curvature at zero of $\operatorname{SiLU}(s)=s\sigma(s)$ and $\operatorname{GELU}(s)=s\Phi(s)$. Here $\sigma$ is the logistic sigmoid and $\Phi$ the standard normal distribution function. What happens to a rapidly oscillating component of the hinge response when integrated against these curvatures? Compare ReLU.

<!-- SOLUTION_START: Worked solution to Problem 3.4 -->
**(a)** The denominator is $r=\sqrt{0.002501}\approx0.050010$. Only the first entry of $kk^\top$ on the diagonal is nonzero. Substituting into $DN(k)=I/r-kk^\top/(4r^3)$ gives

$$DN(k)=\operatorname{diag}\left(\frac{\epsilon}{r^3},\frac1r,\frac1r,\frac1r\right).$$

The first entry gives the radial gain, about $0.007995$. Each of the other three gives a tangent gain of about $19.996$. Their ratio is exactly $r^2/\epsilon=2501$. These are local gains. A finite step of length one would be ten times the original key length.

Chapter 17 estimates that sequence starts account for about $0.0004\%$ of the trace of the layer's input second-moment matrix. Here we have the derivative at one projected key. Predicting a change in attention also requires the actual perturbation, learned gains, query direction, competing logits and values.

**(b)** Differentiating twice gives

$$\operatorname{SiLU}''(s)=2\sigma'(s)+s\sigma''(s),\qquad \operatorname{GELU}''(s)=(2-s^2)\varphi(s),$$

where $\varphi$ is the standard normal density. The curvatures at zero are $2(1/4)=1/2$ and $2/\sqrt{2\pi}=\sqrt{2/\pi}\approx0.7979$.

Take $H(s)=A(s)\cos(\omega s)$ with $A(s)=(1-s^2)_+^3$. Both $H$ and $H'$ vanish outside $[-1,1]$. This is a hinge response for the signed density $H''$. Integrating by parts gives $\int_s^\infty (z-s)H''(z)\,dz=H(s)$.

For either smooth activation, put $f=A\phi''$. Twice integrating by parts gives, for $\omega\ne0$,

$$\left|\int H(s)\phi''(s)\,ds\right|=\frac{1}{\omega^2}\left|\int f''(s)\cos(\omega s)\,ds\right|\le\frac{1}{\omega^2}\int|f''(s)|\,ds.$$

The last integral is finite and independent of $\omega$, so the reading tends to zero. More generally, the Riemann–Lebesgue lemma gives convergence for any integrable $A\phi''$. ReLU's curvature is a unit mass at zero, so it reads $H(0)=1$ at every frequency. The two smooth curvatures each integrate to one, the difference of their limiting slopes, though both change sign.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
