# Part IV · How Neural Networks Learn Hidden Information

A reader gives two inputs the same answer. Are their features identical? Will more training help? Has the reader found an easier way to guess? Each explanation suggests a different experiment.

---

## Chapter 12 · What Neural Networks Learn First
### *Learning rates, a cubic target and the cost of an imperfect signal*

[Sources and contributions](#sources-and-contributions-for-chapter-12)

#### Which errors will disappear if we wait?

Two independent fair signs $x,y$ give four equally likely inputs. We want to learn $g=x+y+xy$. Our reader can adjust two weights, starting at zero.

$$f_w(x,y)=w_1\sqrt{10}\,x+w_2(0.1)y.$$

After a thousand small steps, the reader has learned almost all of $x$. It has barely touched $y$ or $xy$. Which of those two terms would another million steps help?

| $x$ | $y$ | $xy$ | $g$ |
|---:|---:|---:|---:|
| $+1$ | $+1$ | $+1$ | $3$ |
| $+1$ | $-1$ | $-1$ | $-1$ |
| $-1$ | $+1$ | $-1$ | $-1$ |
| $-1$ | $-1$ | $+1$ | $-1$ |

Multiply any two of the first three columns row by row and average. The result is zero. Each column has mean square one. These are three orthonormal directions for the inner product $\langle u,v\rangle=\mathbb E[uv]$. The reader can reproduce $y$ by setting $w_2=10$. Every possible prediction has zero inner product with $xy$.

Write the residual $g-f_w$ as $r_x x+r_y y+r_{xy}xy$. Orthogonality turns the loss into a sum of three squares.

$$\mathcal L=\tfrac12\mathbb E[(g-f_w)^2]=\tfrac12\bigl[(1-\sqrt{10}\,w_1)^2+(1-0.1w_2)^2+1\bigr].$$

A gradient step increases $w_2$ by $\eta(0.1)r_y$. The prediction along $y$ changes by another factor of $0.1$, so its residual shrinks by the factor $1-0.01\eta$. The scale of the feature enters **twice**. Doing the same for $x$ gives

$$r_x^+=(1-10\eta)r_x,\qquad r_y^+=(1-0.01\eta)r_y,\qquad r_{xy}^+=r_{xy}.$$

All three residuals start at one. With $\eta=0.001$, after 1,000 steps they are approximately $0.0000432$, $0.99005$ and $1$. A million more steps reduce the second to about $0.000045$ and leave the third at one.

#### The time scale of one mode

The same calculation works when the columns of the feature matrix are correlated. Let $A$ map weights to predictions, with adjoint $A^*$ taking inner products with the features. On $n$ equally weighted rows, $A^*=A^\top/n$ when the weights use the ordinary Euclidean inner product. With $r=g-Aw$, the gradient of the loss is $-A^*r$, so

$$w^+=w+\eta A^*r,\qquad r^+=(I-\eta K)r,\qquad K=AA^*.$$

This fixed matrix is the simplest setting for the [least-squares dynamics of Jacot, Gabriel and Hongler](https://arxiv.org/pdf/1806.07572#page=6).

> **Badges:** `[PROVED]`

Choose an orthonormal eigenbasis of $K$. Each residual coefficient $r_j$ changes by a factor $1-\eta\lambda_j$. A positive eigenvalue gives decay when $0<\eta\lambda_j<2$. A zero eigenvalue leaves the initial error intact. In the limit of small steps with elapsed time $t$ equal to step count times $\eta$, we get **gradient flow**.

$$\dot r=-Kr,\qquad r_j(t)=r_j(0)e^{-\lambda_j t}.$$

<!-- FIG:learning_modes -->

For a positive rate, reducing the residual amplitude to a fraction $0<\epsilon<1$ takes $\log(1/\epsilon)/\lambda_j$. To reach one tenth takes about $0.23$ time units for $x$ and $230$ for $y$. The contribution to squared loss has then fallen to one hundredth of its original size.

These rates belong to a reader with fixed features. In Chapter 10 each normalized probe has unit mean square, and $C_\phi$ averages their outer products. Here the training operator **sums** the outer products of the scaled features. With probabilities $1000/1001$ and $1/1001$ for the unit probes $x$ and $y$, respectively, we have $K=10.01\,C_\phi$. A common scale changes the units of time. Scaling the two features differently changes which term we learn first.

**Try a change of units.** Replace $0.1y$ by $y$, reset both weights to zero and keep the step size. Which of the three errors changes its learning curve? What is the smallest attainable loss?

<!-- PROOF_START: Compare the new rates and the limiting loss -->
Only the rate for $y$ changes, from $0.01$ to $1$. The new residual coefficient after 1,000 steps is $0.999^{1000}\approx0.368$. Either feature scale lets the reader fit $x+y$ exactly. The residual $xy$ still has mean square one, so the minimum loss stays at $1/2$. Adding a third feature $xy$ would remove that last error.
<!-- PROOF_END -->

With trainable features, write $J_t$ for the Jacobian of predictions with respect to all trainable weights. The chain rule still gives $\dot r=-J_t J_t^*r$ for squared loss. Now the eigendirections themselves may move. To see how a new direction starts to grow, we can study a single gate.

#### A multiplier for a slow gate

In Chapter 11 a product of three signs became easier to detect when we supplied one sign as a multiplier. We can measure the same effect on a smooth target. Let $X\sim\mathcal N(0,I_d)$ and let $w_*,u,v$ be unit vectors. Take

$$g(X)=H_3(w_*^\top X),\qquad H_3(s)=s^3-3s,\qquad B_{u,v}(X)=(u^\top X)\,\sigma(v^\top X),$$

where $\sigma=\operatorname{SiLU}$. We use the unnormalized Hermite polynomial $H_3=\sqrt{6}\,h_3$ in the notation of Chapter 11. Subtracting $3s$ makes it orthogonal to the linear feature $s$ under the standard normal law. The multiplier $u^\top X$ represents a feature supplied by an earlier stage, often called the *parent*. Keep $u$ fixed for now and train $v$.

We will minimize the negative raw correlation $\mathcal J=-\mathbb E[gB_{u,v}]$. This choice isolates the target term in squared loss. The full squared loss would also depend on $\mathbb E[B_{u,v}^2]$. Three inner products describe the calculation.

| Quantity | Meaning |
|---|---|
| $\alpha=u^\top w_*$ | Alignment already supplied by the parent |
| $z=v^\top w_*$ | Alignment the gate needs to acquire |
| $h=u^\top v$ | Overlap between parent and gate |

For $G\sim\mathcal N(0,1)$, put $c_2=\mathbb E[\sigma''(G)]\approx0.35084544$ and $D_\sigma=\mathbb E[\sigma^{(4)}(G)]\approx-0.18520596$. Here $c_2$ denotes a derivative average. Divide it by $\sqrt{2!}$ for the coefficient in Chapter 11's orthonormal convention. Then

$$\mathcal C(u,v)=\mathbb E[gB_{u,v}]=3c_2\alpha z^2+D_\sigma h z^3.$$

<!-- PROOF_START: Where do the two powers of z come from? -->
Let $\partial_*$ denote differentiation along $w_*$. Integrate by parts three times in the Gaussian coordinate $w_*^\top X$. The derivatives of the Gaussian density supply $H_3$ with the required sign, giving $\mathbb E[gB_{u,v}]=\mathbb E[\partial_*^3 B_{u,v}]$. The Gaussian density makes the boundary terms vanish.

The linear multiplier can be differentiated at most once. Choosing which of the three derivatives hits it gives the factor of three. The integration rule is the Gaussian case of [Janzamin, Sedghi and Anandkumar’s Theorem 6](https://arxiv.org/pdf/1412.2863#page=23).

$$\partial_*^3 B_{u,v}=3\alpha z^2\sigma''(v^\top X)+(u^\top X)z^3\sigma'''(v^\top X).$$

For the second term, integrate by parts once in the direction $u$. Differentiating $\sigma'''(v^\top X)$ contributes $h\sigma^{(4)}(v^\top X)$. Taking expectations gives the formula.
<!-- PROOF_END -->

> **Badges:** `[PROVED]`

Start at a gate $v_0$ perpendicular to $w_*$. Turn it through a small angle $\theta$ along the unit sphere by taking $v(\theta)=v_0\cos\theta+w_*\sin\theta$. Then $z=\sin\theta$ and $h=h_0\cos\theta+\alpha\sin\theta$, where $h_0=u^\top v_0$. Substitution gives

$$\mathcal J(v(\theta))=-3c_2\alpha\theta^2-D_\sigma h_0\theta^3+O(\theta^4).$$

With $\alpha=0$ the leading term is cubic if $h_0\ne0$. Along this circle, a small initial tilt on the side $D_\sigma h_0 z_0>0$ grows at a rate proportional to $z^2$. Reaching a fixed small threshold in magnitude takes time of order $1/|z_0|$. The opposite tilt shrinks. For $\alpha=h_0=0$ the correlation vanishes along the entire circle.

For $\alpha>0$ the curvature at zero is $-6c_2\alpha$. Either small tilt lowers the loss. The gate stays put at **exactly** zero alignment in noiseless gradient flow. With a small positive seed the leading equation is $\dot z=6c_2\alpha z+O(z^2)$. The change from cubic to quadratic loss near zero is the effect called the *SwiGLU binding leap*.

<!-- PROOF_START: Check the speed on the full sphere -->
The angular calculation lets $v$ move in one plane. To let it turn freely, differentiate the correlation as a function of $z$ and $h$, then project its gradient onto the tangent plane with $I-vv^\top$.

$$\dot v=(I-vv^\top)\big[(6c_2\alpha z+3D_\sigma h z^2)w_*+D_\sigma z^3u\big].$$

Taking the inner product with $w_*$ gives

$$\dot z=(1-z^2)(6c_2\alpha z+3D_\sigma h z^2)+D_\sigma z^3(\alpha-hz).$$

Since $|h|\le1$, the leading term is $6c_2\alpha z$ for any nonzero $\alpha$. Reversing the parent reverses the sign of this rate. A small tilt then shrinks if the reversed parent has negative alignment.
<!-- PROOF_END -->

#### How long until the gate reaches 0.1?

Take $\alpha=0.7$. The curvature is about $-1.473551$. The linearized flow from $z_0=0.001$ to $z_1=0.1$ takes

$$T_{\mathrm{lin}}=\frac{\log(z_1/z_0)}{6c_2\alpha}\approx3.125.$$

For fixed positive $\alpha$ and a sufficiently small fixed $z_1$, the true time differs by $O(1)$ as $z_0\downarrow0$. Indeed, the reciprocal speed differs from $1/(6c_2\alpha z)$ by a bounded function over that interval.

> **Badges:** `[NUMERICALLY CHECKED]`

In `PARITY-DYN-02` we took 600 projected gradient steps of size 0.01 in dimension 64, renormalizing after each step. Every gate started at $z_0=0.001$. The experiment used the population formula above, so randomness came from the starting vectors. A separate finite difference check gave curvature $-1.47355086$, within $7.6\times10^{-9}$ of the formula.

| Parent | Reached $z=0.1$ by time 6 | Median first crossing |
|---|---:|---:|
| Fixed, $\alpha=0.7$ | 128 of 128 | 3.16 |
| Fixed, $\alpha=0$ | 0 of 128 | None |
| Random, trained with the gate | 0 of 128 | None |

The last row changes what we train. The short run tells us how often a positive crossing occurred within this budget. It leaves open what a longer run or another loss would do.

#### A chain of gates

Suppose each stage can pass along only a fraction $\alpha_j$ of the incoming signal. Then $k-1$ transitions retain $\alpha_{\mathrm{eff}}=\prod_{j=1}^{k-1}\alpha_j$. This accumulated loss is called *fidelity debt*. Nine transitions at $1/2$ leave one part in 512.

For example, try to recover $xy$ from two noisy signs $xN_1,yN_2$. Suppose $N_1,N_2$ are independent signs, independent of the inputs, and each flips its input with probability $1/4$. Each has mean $1/2$. The product agrees with $xy$ when neither sign flips or when both flip, with probability $(3/4)^2+(1/4)^2=5/8$. Its correlation with $xy$ is $2(5/8)-1=1/4$, the product of the two mean signs. Shared noise would change this calculation. If the same sign flips both inputs, their product is always right.

For a mean estimated from $n$ independent samples of fixed variance $s^2$, the standard error is $s/\sqrt n$. To compensate for a signal 512 times smaller requires $512^2=262{,}144$ times as many samples. A second route carrying the original feature would invalidate the scalar model. A change in noise variance would change the sample calculation.

A different question is how many noisy statistical queries it takes to find an unknown Boolean parity. Lower bounds for the family of **all** parities need not apply at fixed degree $k$, where there are only $\binom{d}{k}$ candidate supports, polynomial in $d$.

In the sign example, learning $x$ quickly did nothing to slow down $y$. Their updates were independent. How could we tell if early success on one feature actually suppressed another?

#### Sources and contributions for Chapter 12

**What we contribute.** The chapter computes the Gaussian H₃ correlation of one SwiGLU unit, including the cross-overlap term. It uses the resulting curvature to predict a local escape time and compares it with the reported PARITY-DYN-02 runs.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Fixed features | [Jacot, Gabriel and Hongler, §5](https://arxiv.org/pdf/1806.07572#page=6) | Compare a slow mode with an absent one |
| One gate | [Higher-order score identity](https://arxiv.org/pdf/1412.2863#page=23) and [SwiGLU](https://arxiv.org/pdf/2002.05202#page=2) | Keep the term involving the overlap of parent and gate |
| A chain of gates | [Leap complexity](https://proceedings.mlr.press/v195/abbe23a/abbe23a.pdf#page=3) and [statistical queries](https://homepages.math.uic.edu/~lreyzin/papers/kearns98.pdf#page=17) | Separate a small signal in one statistic from a lower bound for learning a class |

[Derivations and checks for Chapter 12](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/12.md)

##### Earlier and related work

- [Xu, Zhao, Song, Stewart and Ermon (2020), A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689). Predictive $\mathcal V$-information measures the improvement in expected log loss available to a chosen family of predictors. Here we fix a training rule and ask how quickly it can reduce the error in one direction.
- [Jacot, Gabriel & Hongler (2018), Neural Tangent Kernel: Convergence and Generalization in Neural Networks](https://arxiv.org/abs/1806.07572). Section 5 gives least-squares kernel flow and spectral decay. ACT.3b uses its fixed-feature case. A moving tangent kernel requires the time-dependent equation.
- [Shazeer (2020), GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). Defines the SwiGLU and GEGLU feed-forward variants. The Gaussian cubic target and curvature calculation are separate.
- [Janzamin, Sedghi & Anandkumar (2014), Score Function Features for Discriminative Learning: Matrix and Tensor Framework](https://arxiv.org/abs/1412.2863). Theorem 6 gives higher-order integration by parts. For a standard Gaussian the third score in a unit direction is the probabilists’ Hermite polynomial H₃.
- [Ben Arous, Gheissari & Jagannath (2021), Online stochastic gradient descent on non-convex losses from high-dimensional inference](https://jmlr.org/papers/v22/20-1288.html). The information exponent relates the first nonzero local term to learning times in online high-dimensional inference. The chapter instead times a specified population flow with one parent held fixed.
- [Abbe, Boix Adserà & Misiakiewicz (2023), SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics](https://proceedings.mlr.press/v195/abbe23a.html). Prior work on leap complexity, successive feature acquisition and saddle escape. Its learning guarantees depend on the target class and algorithm.
- [Kearns (1998), Efficient Noise-Tolerant Learning from Statistical Queries](https://homepages.math.uic.edu/~lreyzin/papers/kearns98.pdf). Theorem 5 concerns learning the class of all Boolean parities through statistical queries. It does not give exponential hardness in dimension for a fixed parity degree.

##### Project records

- [LocalSymmetry / Gnomon (2026), PARITY-DYN-02 outcomes](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L483-L510). The recorded finite difference is −1.47355086. Hit fractions are 1 and 0 for a partial anchor and a frozen orthogonal parent. The median time for the first condition is 3.16.
- [LocalSymmetry / Gnomon (2026), Neural discovery lab](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/neural_discovery_lab.py#L349-L418). The code uses dimension 64 and 128 starts and records the first crossing of 0.1. The protocol hash in the result file cannot date the protocol independently.

---

## Chapter 13 · When Learning One Pattern Prevents Learning Another
### *Delayed growth, regularization and shortcuts across environments*

[Sources and contributions](#sources-and-contributions-for-chapter-13)

#### Did the first feature hold the second one back?

At time $2.30$ a network has learned half of one pattern and only about $12\%$ of another. Remove the stronger pattern from the task and start over. When will the weaker one reach the same point?

In our first model it gets there at precisely the same time. In the second, an easy predictor can slow the other feature down. To tell the two cases apart, we need to see where the gradient comes from.

#### Two quadratic features that learn independently

Let $X_1,X_2$ be independent standard normal variables. The features $U_j=(X_j^2-1)/\sqrt2$ have mean zero and variance one. A teacher gives the answer $U_1+0.2U_2$. Our student predicts $c_1U_1+c_2U_2$, where $c_j=w_j^2$. Here $w_j$ is what we train. We will write $\alpha_j$ for the target coefficient, so $\alpha_1=1$ and $\alpha_2=0.2$.

Measure loss by one quarter of the mean squared error. This choice fixes the unit of time. Independence removes the cross term, giving

$$\mathcal L=\tfrac14\left[(w_1^2-\alpha_1)^2+(w_2^2-\alpha_2)^2\right].$$

> **Badges:** `[PROVED]`

Differentiating with respect to $w_j$ gives $\dot w_j=w_j(\alpha_j-w_j^2)$ under gradient flow. Applying the chain rule once more gives a scalar **Riccati equation** with a logistic solution. For $c_j(0)=c_0>0$ and $\alpha_j>0$,

$$\dot c_j=2c_j(\alpha_j-c_j),\qquad c_j(t)=\frac{\alpha_j c_0}{c_0+(\alpha_j-c_0)e^{-2\alpha_j t}}.$$

One way to solve it is to set $p=1/c_j$. Then $\dot p=2-2\alpha_jp$, the same linear decay as in Chapter 12 after subtracting $1/\alpha_j$. The other mode never enters the equation. Even a student trained on $0.2U_2$ alone follows exactly this curve for $c_2$.

It will help to write the weights as a matrix $W$. In this example $W=\operatorname{diag}(w_1,w_2)$, its Gram matrix is $C=W^\top W=\operatorname{diag}(c_1,c_2)$ and the teacher matrix is $D=\operatorname{diag}(1,0.2)$. A wider student with $C(0)=c_0I$ follows the same two curves.

<!-- PROOF_START: Why the same curves describe a wide quadratic network -->
For $X\sim\mathcal N(0,I_d)$ and symmetric $M$, put $Y_M=(X^\top M X-\operatorname{tr}M)/\sqrt2$. Rotate into an eigenbasis of $M$. The coordinates are again independent standard normals. Each squared coordinate has variance $3-1=2$, so $\mathbb E[Y_M^2]=\sum_j\lambda_j(M)^2=\|M\|_F^2$.

Take a positive semidefinite teacher $D$ and a student $C=W^\top W$, where each row of $W$ is a hidden unit's weight vector. Then $\mathcal L=\tfrac14\mathbb E[(Y_C-Y_D)^2]=\tfrac14\|C-D\|_F^2$. Since $dC=(dW)^\top W+W^\top(dW)$, the gradient is $W(C-D)$. Differentiating $W^\top W$ gives the matrix Riccati equation

$$\dot W=W(D-C),\qquad \dot C=DC+CD-2C^2.$$

[Min and Vidal](https://arxiv.org/pdf/2508.20344#page=2) give the matrix flow and a more general solution. Here one initialization makes the timing easy to compute.

If $C(0)=c_0I$, the flow stays diagonal in a fixed eigenbasis of $D$. Each diagonal entry satisfies the equation above with the corresponding teacher eigenvalue. This initialization requires at least $d$ rows in $W$ and exactly orthogonal columns of equal length. Random columns with this Gram matrix only **in expectation** need not give the same independent curves.
<!-- PROOF_END -->

#### Two halfway times

Start both modes at $c_0=0.01$. For $c_0<\alpha_j/2$, setting $c_j=\alpha_j/2$ gives

$$T_j=\frac{1}{2\alpha_j}\log\frac{\alpha_j-c_0}{c_0}.$$

> **Badges:** `[COUNTEREXAMPLE]`

The first mode gets halfway at $T_1=\log(99)/2\approx2.30$. At that time $c_2=0.02331$, only $11.66\%$ of $0.2$. The second mode reaches its own halfway point at $T_2=\log(19)/0.4\approx7.36$. A checkpoint between these times can make the learner look selective.

The gap grows as we reduce $c_0$. At $T_1$, the exponential in the second curve is $(c_0/(\alpha_1-c_0))^{\alpha_2/\alpha_1}$. For fixed $0<\alpha_2<\alpha_1$ this term tends to zero more slowly than $c_0$. Keeping the leading term in the denominator gives

$$c_2(T_1)\sim\alpha_1^{\alpha_2/\alpha_1}c_0^{1-\alpha_2/\alpha_1}\quad(c_0\downarrow0).$$

As we reduce the starting scale, the second mode is smaller at this checkpoint. Yet in every run with $0<c_0<0.1$ it eventually reaches half its own target.

#### The final answer

Ordinary weight decay with $\lambda\ge0$ adds $\tfrac\lambda2\|W\|_F^2$ to the loss. It subtracts $\lambda W$ from $\dot W$. A coverage penalty with $\gamma\ge0$ adds $\tfrac\gamma4\|C-\tau I\|_F^2$ instead, pulling the squared strengths toward $\tau>0$. Its contribution to $\dot W$ is $\gamma W(\tau I-C)$. Each mode now follows $\dot c=2c(a-bc)$ with the following constants.

| Penalty | $a$ | $b$ | Limit from $c_0>0$ |
|---|---|---|---|
| None | $\alpha$ | $1$ | $\alpha$ |
| Weight decay | $\alpha-\lambda$ | $1$ | $\max(\alpha-\lambda,0)$ |
| Coverage | $\alpha+\gamma\tau$ | $1+\gamma$ | $(\alpha+\gamma\tau)/(1+\gamma)$ |

For the two features above, predict the limiting coefficients with decay $\lambda=0.3$ and with coverage $\gamma=1$, $\tau=0.2$. Does either choice recover the original teacher?

<!-- FIG:slow_modes -->

<!-- PROOF_START: Check the two limits and the boundary case -->
Decay gives $(0.7,0)$ and coverage gives $(0.6,0.2)$. Both bias the stronger mode. Coverage preserves the weaker coefficient here because its target happens to equal $\tau$.

To check the limit, note the sign of $a-bc$. For $a>0$, a positive coefficient approaches $a/b$. For $a\le0$ it approaches zero. At $a=0$ the curve is $c_0/(1+2bc_0t)$, which decays more slowly than any exponential with positive rate.
<!-- PROOF_END -->

In the aligned full-rank model, coverage with $\gamma,\tau>0$ yields $C_\infty=(D+\gamma\tau I)/(1+\gamma)$. Its smallest eigenvalue is at least $\gamma\tau/(1+\gamma)$. Even a direction absent from the teacher gets positive weight. This buys the ability to measure that direction at the cost of bias on the present task. A mode initialized at exactly zero in this diagonal model stays there under **all three** rules.

#### A shortcut that shrinks the gradient

Suppose a scanner leaves a mark $S$ on an image. The actual target $G$ can be learned from the tissue, but the mark already predicts much of it. In each hospital $e$ take $S,G$ to have mean zero, variance one and correlation $\rho_e$. Average hospitals with nonnegative weights $\omega_e$ summing to one, and write $\bar\rho=\sum_e\omega_e\rho_e$.

Consider a learner that predicts $aS+(1-b)G$. The coefficient $b$ measures how much of the target remains to be learned. This simple model lets us ask what would happen if the scanner coefficient were easy to fit. For each fixed $b$ the residual is $r=aS-bG$. Complete the square to get

$$\sum_e\omega_e\mathbb E_e[r^2]=(a-b\bar\rho)^2+b^2(1-\bar\rho^2).$$

At the best scanner coefficient $a=b\bar\rho$, the gradient of half the mean square with respect to $b$ is $b(1-\bar\rho^2)$. Without the scanner term it would be $b$. When $\bar\rho=0.99$, only $1.99\%$ of this gradient remains. If we refit $a$ continuously to its optimum, reducing $b$ by a given factor takes about 50 times as long. At $\bar\rho=1$ the observed data cannot distinguish the two routes. This time the competing predictor changes the learning signal itself.

#### Can the hospitals disagree usefully?

For two equally weighted hospitals with correlations $+0.995$ and $+0.85$, even changing the weights cannot make the average zero. But look at the slope of the loss in each hospital separately. Set

$$g_e=\frac{\mathbb E_e[Sr]}{\mathbb E_e[S^2]}=a-b\rho_e.$$

When $b$ is large, those slopes disagree. This form of [gradient alignment](https://arxiv.org/pdf/2008.01883#page=2) compares a single mean slope from each hospital. Penalizing the variance of those slopes gives

$$\mathcal J=\tfrac12\sum_e\omega_e\mathbb E_e[r^2]+\tfrac\lambda2\operatorname{Var}_\omega(g_e).$$

> **Badges:** `[PROVED]`

The common $a$ drops out of the variance, so the best $a$ is unchanged. The minimum over $a$ becomes $b^2 C_{\mathrm{env}}/2$, with

$$C_{\mathrm{env}}=1-\bar\rho^2+\lambda\operatorname{Var}_\omega(\rho_e).$$

Here $\bar\rho=0.9225$ and the variance is $0.0725^2$. Choosing $\lambda=0.8/0.0725^2$ raises the coefficient from about $0.149$ to $0.949$. If all hospitals have the same correlation, the penalty adds nothing. With nearly equal correlations a large $\lambda$ can amplify estimation noise and require a smaller step size.

For samples, divide $S_i$ by the positive sample second moment of $S$ in its own environment to obtain $P_i$. Then $g_e=n_e^{-1}\sum_{i\in e}P_i r_i$ has derivative one with respect to $a$ in every environment. The penalty cannot favor one value of $a$ merely because sample scales differ. The correlation formula holds exactly for samples centered and standardized within each environment.

> **Badges:** `[EMPIRICAL]`

**A synthetic test.** In `SHORTCUT-CAP-03B` the learner had to find an unknown unit vector $w_*$ in 24 dimensions, up to sign. Take $X\sim\mathcal N(0,I_{24})$. The clean target is $G=((w_*^\top X)^2-1)/\sqrt2$. We added an independent baseline term and noise to $G$. On each fold we subtracted a baseline prediction fitted on other folds. We fitted the following predictor to the resulting residuals.

$$aS+\frac{(w^\top X)^2-\|w\|^2}{\sqrt2}.$$

We used 3,072 observations at each training correlation above. All three fits started at $a=0$ with the same random $w$ of length $0.04$. The step sizes were $0.8$ for $a$ and $0.10$ for $w$. After 80 updates we compared predictions with the clean $G$ on 12,000 fresh examples where the shortcut correlation was $-0.999$.

| Training objective | Fitted shortcut coefficient $a$ | Mean squared error after the shift |
|---|---:|---:|
| Pooled least squares | 0.9184 | 3.7704 |
| Equal weight per environment | 0.9184 | 3.7704 |
| Equal weight plus agreement | 0.0050 | 0.000132 |

The first two objectives coincide because the samples are already balanced. The agreement fit reached an absolute cosine of $0.99999$ with the true direction. Its error was about 28,500 times smaller in this run. The calculation of $C_{\mathrm{env}}$ explains the incentive in a scalar model. Predicting that error ratio would also require modeling the search for $w_*$ and the training budget.

#### A test with the same shortcut

> **Badges:** `[EMPIRICAL]`

A register-tracking task asks a model to follow a sequence of assignments and report a final digit. In version 1 of our Qwen3-4B pilot the first printed digit predicted the answer on both the training examples and the reformatted test. We compared a looped model (`G3`) with a nonrecurrent model of equal parameter count (`B3`).

| Test | B3 accuracy | G3 accuracy |
|---|---:|---:|
| Original format, five hops (`confirm_id`) | 100% | 100% |
| New format (`shifted_format`) | 100% | 100% |
| Seven hops (`shifted_depth`, or `ShiftDepth`) | 0% | 0% |

The generator reused variable names cyclically via `vars_used[i % n_vars]`. With fewer hops than variables, the target inherited the first digit. At seven hops the chain reached the same variable again and overwrote it. Both scores fit the shortcut explanation. A different length-dependent error could also fit them.

**Design a test.** The first digit is 3 and a later assignment makes the correct answer 8. Which digit would you change to distinguish copying the first digit from following the assignments?

<!-- PROOF_START: Separate the two predictions -->
Change the first digit to 6 while holding the final assignment at 8. A copier changes its answer from 3 to 6. A correct tracker gives 8 both times. Now leave the first digit at 6 and change the final assignment to 2. This second comparison checks that the model follows the final value. Use the same hop count throughout so length cannot distinguish the two tests.
<!-- PROOF_END -->

In the pilot the original score alone could have hidden a shortcut. A failed test also leaves several explanations. Chapter 14 takes a model that has stopped naming digits and asks how much it still knows about them.

#### Sources and contributions for Chapter 13

**What we contribute.** The chapter evaluates a weak quadratic mode at the strong mode’s halfway point and compares the equilibria under decay and a scaled Gram penalty. It also derives a normalized shortcut coefficient for a two-feature model and reports how a changed hop count exposed a flaw in the register generator.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| Independent modes | [Min and Vidal, Proposition 1](https://arxiv.org/pdf/2508.20344#page=2) and [Ziyin and colleagues, Theorems 6–7](https://arxiv.org/pdf/2608.13335#page=10) | Evaluate the weak feature at the strong feature’s halfway time |
| Coverage | [Soft orthogonality](https://arxiv.org/pdf/1810.09102#page=3) | Compare the two limiting coefficients under three penalties |
| Hospital example | [Inter-environment gradient alignment](https://arxiv.org/pdf/2008.01883#page=2) and [Fishr](https://proceedings.mlr.press/v162/rame22a/rame22a.pdf#page=2) | Distinguish variance across mean gradients from variance within each hospital |

[Derivations and checks for Chapter 13](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/13.md)

##### Earlier and related work

- [Saxe, McClelland & Ganguli (2014), Exact solutions to the nonlinear dynamics of learning in deep linear neural networks](https://arxiv.org/abs/1312.6120). Earlier sigmoidal mode acquisition and separated learning times for aligned deep linear networks.
- [Min & Vidal (2025), Understanding Incremental Learning with Closed-form Solution to Gradient Flow on Overparamerterized Matrix Factorization](https://arxiv.org/abs/2508.20344). Section II, equations (2)–(3) and Proposition 1 give this precise symmetric factorization flow and a more general solution. Set their U equal to our transposed W and their Y equal to D.
- [Liu Ziyin, Xu, Poggio & Chuang (2026 preprint), Neural Quadratic Forms: A Unified Minimal Model for Sudden Learning and Scaling Laws](https://arxiv.org/abs/2608.13335). Theorems 6–7 give logistic learning for orthogonal features and Riccati dynamics in an isotropic quadratic model. Compare the normalization of time.
- [Pezeshki et al. (2021), Gradient Starvation: A Learning Proclivity in Neural Networks](https://proceedings.neurips.cc/paper/2021/hash/0987b8b338d6c90bbedd8631bc499221-Abstract.html). Analyzes suppression of features in cross-entropy training. The uncoupled quadratic modes here demonstrate delay without cross-mode inhibition.
- [Bansal, Chen & Wang (2018), Can We Gain More from Orthogonality Regularizations in Training Deep CNNs?](https://arxiv.org/abs/1810.09102). Section 3.1 reviews the soft orthogonality penalty. Coverage uses a scaled identity as its Gram target.
- [Koyama & Yamaguchi (2020), When is invariance useful in an Out-of-Distribution Generalization problem?](https://arxiv.org/abs/2008.01883). Inter Gradient Alignment penalizes dispersion of domain gradients. The chapter specializes this idea to a scalar residual moment normalized separately in each environment.
- [Ramé, Dancette & Cord (2022), Fishr: Invariant Gradient Variances for Out-of-Distribution Generalization](https://proceedings.mlr.press/v162/rame22a.html). Fishr aligns variances of per-example gradients across domains. This chapter takes the variance across domain means, a different statistic.
- [Qwen Team (2025), Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B). Source of the pilot backbone. The register generator, controls and reported split scores are the authors’ own.

##### Project records

- [LocalSymmetry / Gnomon (2026), SHORTCUT-CAP-03](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/results_neural_lab.json#L693-L825). The [experiment code](https://github.com/LocalSymmetry/gnomon-public/blob/fa26a770c4b25761c561d2c8bf87c1fa0592734d/preprints/stable-dilworth-target-distance/neural_discovery_lab.py#L442-L642) defines the shift, objective and clean target. Case 3B records 3.770439 shifted MSE for both least-squares fits and 0.000132305 for the fit with agreement. The register pilot is a separate project report. The book does not include its run-level records.

---

## Chapter 14 · How to Know Whether a Hidden Signal Is Real
### *Reading, changing and testing a model's answers*

[Sources and contributions](#sources-and-contributions-for-chapter-14)

#### The answer disappeared. Did the distinction?

A student writes a 7. Yesterday the network answered **seven**. Today it answers **odd**. If we ask whether the mark was a 1 or a 7, can the network still tell us?

Read the answer the model volunteers. Then keep its hidden state and fit a different reader. Finally, change the input while holding everything else fixed and follow the distinction through every route to the answer. The first experiment measures behavior, the second measures access, and the third can locate a loss.

Try the cheapest test first. Save the old predictions and the hidden states on examples held out from training. After the new training run, score the old reader, then fit a new reader on separate data. A successful refit tells you which distinctions are available. To find out whether the network actually uses one, change it and check which answers move.

#### Two features and a switch

Let $u,v$ be independent fair signs. The original log-odds are $1.2u+v$. Training now rewards $1.2u$. An encoder that sends $(u,v)$ to a reader with weights $(1.2,0)$ gives the same answer as an encoder that sends $(u,0)$ to a reader with weights $(1.2,1)$. Only the first can answer our old question about $v$.

**Why can training look like pruning?** For a positive target distribution $q$ and positive model probabilities $p$, the excess population log loss of supervised fine-tuning (SFT) is $D_{\mathrm{KL}}(q\Vert p)=\sum_iq_i\log(q_i/p_i)$. An idealized model of reinforcement learning from human feedback (RLHF) uses a positive reference policy $p_0$, reward $r$ and penalty $\beta>0$. Its objective and optimizer on the probability simplex are

$$J(p)=\sum_i p_i r_i-\beta D_{\mathrm{KL}}(p\Vert p_0),\qquad q_i=\frac{p_{0i}e^{r_i/\beta}}{\sum_j p_{0j}e^{r_j/\beta}}.$$

Substitute $\log q_i$ to obtain $J(q)-J(p)=\beta D_{\mathrm{KL}}(p\Vert q)$. Choosing $r_i=\beta\log(q_i/p_{0i})$ makes the unrestricted optima coincide. Notice the order of the arguments in the two divergences.

A relative penalty of $5\beta$ cuts one answer's odds against another by a factor of about 148. An answer can virtually vanish from ordinary samples without any requirement to delete a weight. A reward favoring a rare answer can increase diversity. The comparison holds for distributions over a specified outcome set. Real feedback pipelines add reward estimation, sampling and optimization effects. See [Rafailov et al., equations 4 and 5](https://arxiv.org/abs/2305.18290).

#### A prediction you can test before training

Make the encoder emit $av$ and the reader multiply by $b$. The new log-odds are $1.2u+abv$. Start two copies at $a=b=1$. In one, train the encoder four times more slowly than the reader. In the other, exchange the rates. **At which update will the predictions first differ?**

> **Badges:** `[PROVED]`

For simultaneous gradient descent in exact arithmetic, they never do. Write $g=ab$ and let $L$ be either excess loss above, with $\beta=1$. A step of size $h$ gives

$$a^+=a-h\eta_a bL'(g),\qquad b^+=b-h\eta_b aL'(g).$$

Swapping the factors and their rates swaps the next two factors. Induction preserves the product. This compares the two rate schedules within each objective.

The continuous-time limit explains where the signal goes. Both $a^2/\eta_a$ and $b^2/\eta_b$ have derivative $-2abL'(g)$. Their difference $D=a^2/\eta_a-b^2/\eta_b$ stays constant, even as the product changes.

$$\dot g=-(\eta_a b^2+\eta_b a^2)L'(g).$$

Write $\sigma$ for the logistic function. For the supervised loss, each example contributes $v[\sigma(1.2u+gv)-\sigma(1.2u)]$ to $L'(g)$. For the policy loss it contributes $g\sigma'(1.2u+gv)$. Both have the sign of $g$. Starting from 1, the product decreases to zero since a nonzero limit would keep the speed bounded away from zero.

With $(\eta_a,\eta_b)=(1/4,1)$, we have $4a^2-b^2=3$. This rules out $a\to0$. Thus $b\to0$ and the limiting encoder amplitude is $\sqrt{3}/2$. Reverse the rates and the encoder tends to zero. The prediction histories agree, yet the two hidden signals tolerate very different amounts of noise. The invariant describes gradient flow. Finite updates retain the swap symmetry but generally change $D$. This is a scalar application of [layer balance](https://papers.nips.cc/paper_files/paper/2018/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract.html).

<!-- EXPLORE:readers -->

**How much noise would hide the sign?** A new reader sees $av+\delta$ with $|\delta|\le0.1$. For what positive $a$ can it recover $v$ on every trial?

<!-- PROOF_START: Draw the two possible intervals -->
The intervals are $[-a-0.1,-a+0.1]$ and $[a-0.1,a+0.1]$. They are disjoint exactly when $a>0.1$. Then the sign of the observation works. At or below that threshold the observation zero can arise from either input. A noiseless reader still succeeds for every $a>0$.
<!-- PROOF_END -->

#### A handwriting experiment with a failed prediction

> **Badges:** `[EMPIRICAL]`

We trained a 64-input network with 32 tanh units and ten digit logits. Then we distributed 98% of each training target uniformly over the five digits of the correct parity and the rest over the other five. In the frozen condition we updated only the output layer. To ask what survived, we fitted a fresh linear reader with an intercept to reproduce the old training logits from the adapted hidden states. No test labels entered that fit.

| Method | Parity accuracy | Parity log loss in nats | Raw digit accuracy | Digit accuracy after refit |
|---|---:|---:|---:|---:|
| Original model, group probabilities by parity | 98.91% | 0.030 | 97.82% | No refit |
| Full SFT | 91.29% | 0.207 | 36.35% | 78.64% |
| SFT with frozen hidden layer (sanity check) | 92.46% | 0.199 | 27.05% | 97.82% |

> **Badges:** `[EMPIRICAL]` · `[FAILED GATE]`

**Did training damage the hidden states?** The full SFT row answers this. We predicted at least $80\%$ median digit recovery after full tuning. Only two of ten seeds reached it. The old head itself scored $17.76\%$ on the changed hidden states. Refitting recovered much of the gap, though not all of it. The drop from $97.82\%$ to $78.64\%$ measures what a linear reader can no longer find.

**The last row is a sanity check.** Its hidden layer never changed. The old logits were a linear function of that layer, so a refit had to return the original $97.82\%$. The match shows that the refitting code works. It is no evidence about hidden damage. The row does carry one warning. An intact hidden layer sat behind the *worst* visible digit score in the table, $27.05\%$. A low visible score alone does not show that a distinction is gone.

**What if we only need parity?** Add up the original probabilities of the odd digits. That costs no training. Even smoothing the grouped probabilities toward the prescribed target gave $98.91\%$ parity accuracy and $0.048$ nats. A requirement to hide within-parity preferences would call for a separate output rule, such as distributing each group mass uniformly.

These are medians over ten starts on one shared image split, 1,200 training and 597 test examples. No exact image occurred on both sides. Writer independence was not established. The experiment re-splits [scikit-learn's copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) of the [UCI handwritten digits](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak. It measures supervised adaptation in a small network. The RLHF discussion above is a mathematical comparison. [Run the experiment and inspect its controls](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs).

#### A limit of linear readers

> **Badges:** `[COUNTEREXAMPLE]`

For $x\in\{-2,-1,1,2\}$, the state $(1,x^3)$ is invertible in $x$. Fit an affine function of $x^3$ to predict $x$ by least squares. Symmetry gives intercept zero. The slope is $\sum x^4/\sum x^6=34/130$. The minimum **total** squared error is $10-34^2/130=72/65$. A cube-root reader has zero error. Moving the linear reader to an earlier layer that stores $x$ would also solve the task.

To establish erasure of a bit on a finite deterministic domain, we can check that both values produce identical states for every fixed context at a **complete cut**. That means including every route to later computation, even skip connections, cached states and any input the model can read again.

### A second explanation for a good score

On a multiple-choice test, even a correct answer may tell us little about what the model read. A model that likes the first position can look quite capable if we keep putting the correct answer there. Before opening the network, move the answers.

#### Does the model prefer the answer or its seat?

Ask for $2+3$. The options are 4, 5 and 6. The first set of scores is $(6,-4,-2)$, so **4 wins**. Move the first option to the end. Now the scores for 5, 6 and 4 are $(8,-8,0)$, so **5 wins**. The first position won both times.

Put the second scores back in the original **answer** order before comparing anything. We get $x=(6,-4,-2)$ and $y=(0,8,-8)$. Their average $(3,2,-5)$ still selects 4. We have a second measurement. What exactly did it reveal?

The identification step is a [connected block design](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4). Remove the mean from each presentation and join every answer to each position it occupies. A cyclic shift makes one connected cycle. The question we pursue is how much error reaches a specified pair of answers.

The two volumes share one set of theorem numbers. [Theorem 14.1](https://localsymmetry.github.io/hidden-information-book/study02.html#theorem-14-1) is in the research companion, so the next one here is 14.2.

> **Badges:** `[PROVED]`

> **Theorem 14.2 · Two orders and the price of noise.** Index $k\ge 2$ choices around a circle. Suppose the score is a content value $f_i$ plus a position effect $b_j$ plus a constant shared by that presentation. Score once in the original order and once with choice $i$ moved to position $i-1$ modulo $k$. Two such passes determine every difference $f_i-f_j$.
>
> If each of the $2k$ reported scores has an arbitrary error of magnitude at most $\varepsilon$, the reconstruction below has sharp worst-case error
>
> $$\left|\widehat{f_i-f_j}-(f_i-f_j)\right| \le \frac{4h(k-h)}{k}\,\varepsilon, \qquad h=(i-j)\bmod k.$$
>
> This is a bound for a specified pair. The errors attaining it may differ from pair to pair.

**Do it by hand.** Subtract the two score rows in answer order. Remove the mean of that difference. What remains is $d_i=b_i-b_{i-1}$. Choose an arbitrary starting value for $b_0$, add $d_1,d_2,\ldots$ in sequence and subtract the reconstructed effects from $x$. Center the result to remove the arbitrary constant.

Here $d=(6,-12,6)$. Starting at zero gives $(0,-12,-6)$ for the position effects. Subtracting those from $x$ gives $(6,8,4)$. Centering gives **$(0,2,-2)$**, so **5 wins**. No answer key was used to compute that ranking.

<!-- PROOF_START: Why a single cycle works and how large the error can be -->

**Proof of Theorem 14.2.** In original answer order, $x_i=f_i+b_i+c$ and $y_i=f_i+b_{i-1}+c'$. The cyclic differences of $b$ sum to zero. Hence the mean of $x-y$ is $c-c'$, and the centered differences recover $b$ up to one constant. A permutation with several cycles leaves one free constant per cycle. In that case cross-cycle comparisons require further information.

Walk from $j$ to $i$ in the positive direction. Let $I$ contain the $h$ indices visited after leaving $j$, including $i$. The estimate is

$$x_i-x_j-\sum_{r\in I}(x_r-y_r)+\frac{h}{k}\sum_r(x_r-y_r).$$

In the $x$ row, the coefficient is $-1+h/k$ on the $h$ indices obtained by replacing $i$ with $j$ in $I$, and $h/k$ elsewhere. In the $y$ row it is $1-h/k$ on $I$ and $-h/k$ elsewhere. Each row has absolute coefficient sum $2h(k-h)/k$. Multiply their sum by $\varepsilon$. Giving every error the sign of its coefficient and magnitude $\varepsilon$ attains equality.

<!-- PROOF_END -->

**How to use the bound.** With four options, the score difference between opposite seats can move by $4\varepsilon$. If a recovered winner leads each rival by more than its respective bound, that winner survives every allowed perturbation. If you lack a defensible error bound, collect another order. Any two observed rows admit an exact fit with this single cycle. Fitting them perfectly supplies no evidence for additivity. For $k\ge3$, predict the centered scores for an unused permutation and measure the discrepancy. With only two options every order is already used. A separate test is then essential. Related work on selection bias includes [Zheng and colleagues' PriDe](https://arxiv.org/abs/2309.03882).

**Try to break the explanation.** The fitted content scores are $(0,2,-2)$ for the answers 4, 5 and 6. The centered seat effects are $(6,-6,0)$. Print the answers in the order 6, 4, 5. The model predicts centered scores $(4,-6,2)$ in that order. A measured row of $(4,-2,-2)$ would have the same winner but would disagree with the model. Recording only the winning letter would hide the failure.

<!-- WORKED:seats -->

### One change with two consequences

Suppose a prompt says that two boxes both contain A. A donor prompt puts B in both. We want the first box to report B and the second to keep A. If both changes took effect as intended, the answer to “Are the letters the same?” should become *no*.

> **Badges:** `[EMPIRICAL]` · `[COUNTEREXAMPLE]`

We tried all 128 subsets of seven positions in this example. In 32 edits the model gave the desired individual letters. **In all 128 it still said the boxes matched.** Checking the two letters alone would have made a failed intervention look successful. [Try the edits](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) and compare the [full set of prompts](https://localsymmetry.github.io/hidden-information-book/study03.html#can-we-change-one-fact).

#### A test for actual loss

Return to the handwritten 7. A reader trained only to say *odd* can make a 1 and a 7 sound identical. With full fine-tuning, a new linear reader recovered only part of the old digit accuracy. With the hidden layer frozen it recovered all of it, as it had to.

Suppose one student says, “The missing digits are gone.” Another says, “A different reader might find them.” What observation would settle the argument for a particular pair of images?

<!-- PROOF_START: Compare the states at a complete cut -->
Hold the outside context fixed. If the two images produce exactly the same state at a complete cut, every deterministic reader downstream gives the same answer. If the states differ, some reader on that pair can distinguish them. For example, project both onto the line through the two states and threshold halfway between them. This argument says nothing about unseen handwriting. To test a reader on new writers, fit it without their data and evaluate on their examples.
<!-- PROOF_END -->

If the answers differ, check whether position or wording explains the difference. If the answers agree, check whether a new reader can still recover the old distinction. In Chapter 15 we will meet two networks that agree on every input, until we round the weights.

#### Sources and contributions for Chapter 14

The two-order calculation uses a connected design. We reconstruct each content contrast and give its largest possible error for bounded score errors. The digit refit and box edits address different questions about the same distinction.

| Result | Earlier mathematics | What we work out here |
|---|---|---|
| [14.2](#theorem-14-2) | [Connected designs](https://webspace.maths.qmul.ac.uk/p.j.cameron/design/encyc/topics/bd.pdf#page=4) and [PriDe](https://arxiv.org/pdf/2309.03882#page=1) | Compute the exact largest error for one pair and test a third order |

[Study 2](https://localsymmetry.github.io/hidden-information-book/study02.html) examines sampling and changes of rank. [Study 3](https://localsymmetry.github.io/hidden-information-book/study03.html) follows an intermediate letter through a decoder. [Study 4](https://localsymmetry.github.io/hidden-information-book/study04.html) tests whether the neurons that explain an answer can change it.

[Source notes for Studies 2–4](https://localsymmetry.github.io/hidden-information-book/study04.html#sources-and-contributions-for-chapter-14) · [Derivations and checks](https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/attribution/14.md)

---

## Part IV Practice Problems & Worked Solutions
### *Two learning curves, the effect of a gate, and tests of a discovery*

The problems use the methods and sources in [Chapter 12](https://localsymmetry.github.io/hidden-information-book/ch12.html#sources-and-contributions-for-chapter-12), [Chapter 13](https://localsymmetry.github.io/hidden-information-book/ch13.html#sources-and-contributions-for-chapter-13) and [Chapter 14](https://localsymmetry.github.io/hidden-information-book/ch14.html#sources-and-contributions-for-chapter-14). The numerical examples and worked solutions are Gnomon teaching materials.

<!-- PROBLEM_START: 4.1 | ★ Calculation | How far behind is the second mode? -->
Two orthogonal quadratic modes have teacher coefficients $\alpha_1=1$ and $\alpha_2=0.25$. Both start at $c_0=10^{-4}$. The Riccati equation $\dot c_j=2c_j(\alpha_j-c_j)$ has solution

$$c_j(t)=\frac{\alpha_jc_0}{c_0+(\alpha_j-c_0)e^{-2\alpha_jt}}.$$

**(a)** Find the time $T_1$ at which $c_1$ reaches $0.5$. What fraction of the target has mode 2 learned by then? Compare the exact $c_2(T_1)$ with the approximation $c_0^{1-\alpha_2/\alpha_1}$ for this unit-strength first mode.

**(b)** Find the two limiting coefficients with weight decay $\lambda=0.30$. Repeat with a coverage penalty $\frac{\gamma}{4}\|C-\tau I\|_F^2$, where $\gamma=0.20$ and $\tau=1$. What lower bound does coverage give for the limiting strength of a mode whose starting coefficient is positive and teacher coefficient is nonnegative?

<!-- SOLUTION_START: Worked solution to Problem 4.1 -->
**(a)** Set $c_1(T_1)=1/2$. Then $e^{-2T_1}=1/9999$, so $T_1=\tfrac12\log(9999)\approx4.60512$. Hence

$$c_2(T_1)=\frac{0.25\times10^{-4}}{10^{-4}+(0.25-10^{-4})9999^{-1/4}}\approx0.00099639.$$

Dividing by $0.25$ gives about $0.399\%$ of the target. The approximation $(10^{-4})^{3/4}=0.001$ is within $0.4\%$ of the exact coefficient.

**(b)** Decay shifts the growth parameters to $0.70$ and $-0.05$. The first coefficient approaches $0.70$, the second approaches zero. Coverage gives

$$c_{1,\infty}=\frac{1+0.20}{1.20}=1,\qquad c_{2,\infty}=\frac{0.25+0.20}{1.20}=0.375.$$

Every such mode has limiting strength at least $\gamma\tau/(1+\gamma)=1/6$. The second coefficient overshoots its target. The extra coverage has a cost.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 4.2 | ★★ Proof | A tilted gate and a noisy chain -->
**(a)** A SwiGLU unit learns the cubic target $H_3(w_*^\top X)$ with $X\sim\mathcal N(0,I_d)$. With the notation of Chapter 12, its negative correlation loss is

$$\mathcal J(v)=-3c_2\alpha z^2-D_\sigma h z^3,\quad z=v^\top w_*,\quad h=u^\top v,\quad \alpha=u^\top w_*.$$

Take $v_0\perp w_*$, all vectors of unit length, and $v(\theta)=v_0\cos\theta+w_*\sin\theta$. Find the first two derivatives of the loss with respect to $\theta$ at zero. Compute the curvature for $\alpha=0.7$ and $c_2\approx0.35084544$. Does a negative curvature move the gate if it starts exactly at $z=0$?

**(b)** Each of six successive stages passes on $70\%$ of its incoming signal. How much remains? How many times as many independent observations would restore the original signal-to-noise ratio of a sample mean with fixed per-observation variance?

**(c)** For samples in environment $e$, write $P_i=S_i/\widehat{\mathbb E}_e[S^2]$, assuming a positive denominator. Show that $n_e^{-1}\sum_{i\in e}P_i S_i=1$. In the standardized population model take equally weighted environments with $\rho_1=0.99$ and $\rho_2=0.80$. Compare $C_{\mathrm{env}}$ at $\lambda=0$ and $\lambda=100$.

<!-- SOLUTION_START: Worked solution to Problem 4.2 -->
**(a)** Along the circle $z=\sin\theta=\theta+O(\theta^3)$ and $h=(u^\top v_0)\cos\theta+\alpha\sin\theta$. The term $h z^3$ contributes nothing through second order. Thus

$$\mathcal J(v(\theta))=-3c_2\alpha\theta^2+O(\theta^3),\qquad \mathcal J'(0)=0,\qquad \mathcal J''(0)=-6c_2\alpha.$$

At $\alpha=0.7$ the curvature is about $-1.47355$. The slope is zero at the starting point. In fact every term in the gradient has a factor of $z$. A small seed or disturbance is needed for motion.

**(b)** The retained fraction is $0.7^6=0.117649$. Standard error falls as $1/\sqrt n$, so the sample multiplier is $0.7^{-12}\approx72.25$. Halving the signal at each stage would cost $4^6=4{,}096$ times as many observations.

**(c)** The denominator is constant within the environment, so

$$\frac{1}{n_e}\sum_{i\in e} P_i S_i=\frac{n_e^{-1}\sum_{i\in e}S_i^2}{\widehat{\mathbb E}_e[S^2]}=1.$$

The mean correlation is $0.895$ and the variance is $(0.99-0.80)^2/4=0.009025$. Thus $C_{\mathrm{env}}(0)=1-0.895^2=0.198975$ and $C_{\mathrm{env}}(100)=0.198975+100(0.009025)=1.101475$. The coefficient grows by a factor of $5.54$. This ratio concerns the minimized quadratic objective. A trained network's prediction error need not improve by the same factor.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 4.3 | ★★★ Data analysis | Which observations count? -->
**(a)** An evaluation reads eight windows of 512 tokens. It scores 255 next-token predictions in the second half of each window. The report says “99th percentile of KL over 4,096 tokens” and treats all tokens as independent. How many observations entered the percentile? How many lie above it under the nearest-rank rule without ties? When could you resample whole windows to estimate uncertainty?

**(b)** BF16 stores seven explicit fraction bits. For normal positive numbers in $[2^k,2^{k+1})$ the upward spacing is $2^{k-7}$. Compute it at 1 and 4. Add $0.004$ to each and round to nearest. Could a measurement of interaction be affected even if the underlying changes were additive?

**(c)** At three training hospitals the scanner mark has correlation $0.95$ with the target. At a fourth hospital it has correlation $-0.95$. What does the agreement penalty add to $C_{\mathrm{env}}$ in training? What can these training correlations tell you about the change?

<!-- SOLUTION_START: Worked solution to Problem 4.3 -->
**(a)** The scored denominator is $8\times255=2{,}040$. The nearest-rank percentile is observation $\lceil0.99\times2{,}040\rceil=2{,}020$ in ascending order, with 20 observations above it. For independent, identically sampled windows, resample whole windows. Eight clusters give little information about uncertainty in such a far tail. If the windows share documents, the independent units may be documents or a larger sampling unit.

**(b)** The spacings are $2^{-7}=0.0078125$ and $2^{-5}=0.03125$. A change of $0.004$ is $51.2\%$ of the first and $12.8\%$ of the second. Rounding gives $1.004\mapsto1.0078125$ but $4.004\mapsto4$.

As a concrete example, let either of two switches add $0.004$ to 1. Compute each setting in high precision and round the result once to BF16. Both single-switch values and the joint value $1.008$ round to $1.0078125$. The interaction contrast is then $1.0078125-2(1.0078125)+1=-0.0078125$ even though the true interaction is zero. Repeat the computation at higher precision and include an unchanged-input control.

**(c)** All the training correlations are equal. The variance term is zero, leaving $C_{\mathrm{env}}=1-0.95^2=0.0975$ at every penalty strength. Those training correlations give no warning of the sign reversal. A shifted test can expose it.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->

<!-- PROBLEM_START: 4.4 | ★★★★ Study design | Does a shorter formula deserve the only test? -->
**(a)** Let $Z\sim\mathcal N(0,I_d)$ with $d=30$. The target is $Y=(\|Z\|^2-d)/\sqrt{2d}$. A team will only test candidates that can be written as $\widehat Y=Z^\top BZ-\operatorname{tr}B$ for a symmetric matrix $B$ of rank at most 3. Use the Eckart–Young theorem to find the smallest population mean squared error and the largest $R^2$ for this class. Give a matrix attaining both.

**(b)** A fraud study has 250,000 transactions from 10,000 customers across four regional banks. It will test five frozen candidates, including a dense neural network and several simpler models. Design the discovery, confirmation and shifted splits. Each candidate gets one valid one-sided test of concordance. It asks whether the predicted and observed differences between two customers have the same sign more than half the time. Give the Bonferroni threshold for a familywise error rate of $0.05$. If all comparisons succeed, how many independent comparisons from the same population would suffice for the adjusted one-sided binomial check? Why include the dense model?

<!-- SOLUTION_START: Worked solution to Problem 4.4 -->
**(a)** Write $A=I_d/\sqrt{2d}$. For symmetric $M$, the Gaussian identity in Chapter 13 gives $\operatorname{Var}(Z^\top MZ)=2\|M\|_F^2$. Hence $\operatorname{Var}(Y)=1$. Every singular value of $A$ is $1/\sqrt{2d}$. For a rank bound $r\le d$, Eckart–Young gives

$$\mathbb E[(Y-\widehat Y)^2]=2\|A-B\|_F^2\ge2\sum_{j>r}\sigma_j(A)^2=1-\frac rd.$$

Choose any rank-$r$ orthogonal projector $P$ and take $B=P/\sqrt{2d}$. The error attains the lower bound. At $d=30$, $r=3$ the smallest mean squared error is $0.90$ and the largest $R^2$ is $0.10$.

**(b)** Reserve Bank 4 before fitting anything. Exclude its customers from the other splits, resolving customer identities across banks. Among the remaining customers at Banks 1 through 3, assign about $60\%$ to discovery and $40\%$ to confirmation by a fixed random split of customer IDs. Keep every transaction for a given customer on the same side. Fit and choose candidates entirely within discovery. Check direction and agreement across the three confirmation environments, then evaluate shifted utility at Bank 4. [Study 2](https://localsymmetry.github.io/hidden-information-book/study02.html#testing-a-feature-after-selecting-it) explains these checks.

Use $0.05/5=0.01$ per candidate. With independent, identically distributed Bernoulli comparisons, require a one-sided 99% Clopper–Pearson lower bound above $0.5$. Do not reuse customers across pairs in that binomial calculation. If tests or sampling units differ, revise the multiplicity and dependence analysis accordingly.

With $n$ wins in $n$ trials the one-sided lower limit $p_L$ solves $p_L^n=0.01$. For six wins it is about $0.464$. For seven it is about $0.518$, so seven successes in seven trials would suffice for that check at a fixed sample size. Repeatedly testing until the limit clears $0.5$ would require a different procedure.

The dense candidate gets one of the five tests. Part (a) shows why an unsuccessful short approximation could hide a useful predictor. The full model still has to pass the same checks as the others.
<!-- SOLUTION_END -->
<!-- PROBLEM_END -->
